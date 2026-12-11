// Real AIO on small temporary files; all buffers and copies stay on the CPU.
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include "detail/random.h"
#include "metrics_api.h"
#include "posix/cc/io_engine_aio.h"

namespace {
class OpenStageGate {
    struct State {
        std::mutex mutex;
        std::condition_variable cv;
        size_t calls{0}, secondStop{0};
        bool first{false}, all{false};
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();
public:
    explicit OpenStageGate(size_t secondStop = 0)
    {
        state_->secondStop = secondStop;
        UC::PosixStore::TestHooks::SetOpenHook([state = state_](const auto& path, int flags, mode_t mode) {
            std::unique_lock lock(state->mutex);
            const auto call = ++state->calls;
            state->cv.notify_all();
            state->cv.wait(lock, [&] {
                return state->all || (call == 1 ? state->first : call != state->secondStop);
            });
            lock.unlock();
            return ::open(path.c_str(), flags, mode);
        });
    }
    ~OpenStageGate() { ReleaseAll(); UC::PosixStore::TestHooks::ClearOpenHook(); }
    bool Wait(size_t call)
    {
        std::unique_lock lock(state_->mutex);
        return state_->cv.wait_for(lock, std::chrono::seconds(3), [&] { return state_->calls >= call; });
    }
    void ReleaseFirst()
    { std::lock_guard lock(state_->mutex); state_->first = true; state_->cv.notify_all(); }
    void ReleaseAll()
    { std::lock_guard lock(state_->mutex); state_->all = true; state_->cv.notify_all(); }
};
}

class UCQueuedLayerReadTest : public testing::Test {
protected:
    using Buffer = std::unique_ptr<void, decltype(&std::free)>;
    std::filesystem::path path;
    UC::PosixStore::Config config;
    UC::PosixStore::SpaceLayout layout;
    std::unique_ptr<UC::PosixStore::IoEngineAio> engine;
    std::vector<Buffer> buffers;
    std::array<UC::Detail::BlockId, 3> blocks{};
    static constexpr size_t blockBytes = 12288;

    void SetUp() override
    {
        path = std::filesystem::temp_directory_path() /
            ("ucm-layer-read-" + UC::Test::Detail::Random().RandomString(16));
        std::filesystem::create_directories(path);
        config.storageBackends = {path.string()};
        config.dataDirShardBytes = 0;
        config.shardSize = 8192;
        config.blockSize = 16384;
        config.layerBytes = {4096, 8192};
        config.layerOffsets = {0, 4096};
        config.diskBlockBytes = blockBytes;
        config.openConcurrency = config.commitConcurrency = 1;
        config.timeoutMs = 5000;
        ASSERT_TRUE(layout.Setup(config).Success());
        for (size_t block = 0; block < blocks.size(); ++block) {
            blocks[block][0] = static_cast<std::byte>(block + 1);
            const auto file = layout.DataFilePath(blocks[block], false);
            std::filesystem::create_directories(std::filesystem::path(file).parent_path());
            std::vector<char> bytes(blockBytes, static_cast<char>(0x30 + block));
            std::ofstream out(file, std::ios::binary);
            out.write(bytes.data(), bytes.size());
            ASSERT_TRUE(out.good());
            void* buffer = nullptr;
            ASSERT_EQ(posix_memalign(&buffer, 4096, blockBytes), 0);
            buffers.emplace_back(buffer, &std::free);
            std::memset(buffer, 0, blockBytes);
        }
    }
    void TearDown() override
    {
        engine.reset();
        buffers.clear();
        std::filesystem::remove_all(path);
    }
    auto Start(size_t timeoutMs = 5000)
    {
        config.timeoutMs = timeoutMs;
        engine = std::make_unique<UC::PosixStore::IoEngineAio>();
        return engine->Setup(config, &layout);
    }
    auto Submit(bool mixedCapable = false)
    {
        UC::Detail::TaskDesc task;
        task.fullBlockRead = true;
        task.readProgress = std::make_shared<UC::Detail::ReadProgress>();
        auto progress = task.readProgress;
        if (mixedCapable) {
            task.wholeReadProgress = std::make_shared<UC::Detail::WholeBlockReadProgress>(blocks.size());
        }
        for (size_t block = 0; block < blocks.size(); ++block) {
            task.push_back({blocks[block], 0, {buffers[block].get()}});
        }
        auto handle = engine->Submit({UC::PosixStore::TransTask::Type::LOAD, std::move(task)});
        return std::make_pair(std::move(handle), progress);
    }
    static bool WaitCount(const UC::Detail::LayerReadProgress& progress, size_t count)
    {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (progress.Completed() < count && std::chrono::steady_clock::now() < end) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return progress.Completed() >= count;
    }
};

TEST_F(UCQueuedLayerReadTest, LayersCompleteBeforeParentWithoutDuplicateBytes)
{
    UC::Metrics::SetUp();
    for (const auto* name : {"posix_load_read_ops_total", "posix_load_read_bytes_total",
                             "posix_load_full_block_ops_total"}) {
        UC::Metrics::CreateStats(name, "counter");
    }
    UC::Metrics::GetAllStatsAndClear();
    ASSERT_TRUE(Start().Success());
    OpenStageGate gate(4);
    auto [handle, bytes] = Submit();
    ASSERT_TRUE(handle);
    ASSERT_TRUE(gate.Wait(1));
    auto replanned = engine->ReplanQueuedReads({handle.Value()});
    ASSERT_TRUE(replanned);
    ASSERT_EQ(replanned.Value().size(), 1);
    auto progress = replanned.Value().front().progress;
    EXPECT_EQ(progress->claimed, (std::vector<bool>{false, true, true}));
    auto repeated = engine->ReplanQueuedReads({handle.Value()});
    ASSERT_TRUE(repeated);
    EXPECT_TRUE(repeated.Value().empty());
    gate.ReleaseFirst();
    ASSERT_TRUE(gate.Wait(4));
    ASSERT_TRUE(WaitCount(*progress, 2));
    EXPECT_TRUE(progress->Ready(1, 0));
    EXPECT_TRUE(progress->Ready(2, 0));
    EXPECT_FALSE(progress->Ready(1, 1));
    EXPECT_FALSE(progress->Ready(2, 1));
    ASSERT_TRUE(engine->Check(handle.Value()));
    EXPECT_FALSE(engine->Check(handle.Value()).Value());
    for (size_t block = 1; block < 3; ++block) {
        auto* data = static_cast<unsigned char*>(buffers[block].get());
        EXPECT_TRUE(std::all_of(data, data + 4096, [block](auto c) { return c == 0x30 + block; }));
        EXPECT_TRUE(std::all_of(data + 4096, data + blockBytes, [](auto c) { return c == 0; }));
    }
    gate.ReleaseAll();
    ASSERT_TRUE(engine->Wait(handle.Value()).Success());
    EXPECT_EQ(progress->Completed(), 4);
    EXPECT_EQ(bytes->retiredBytes.load(), 3 * blockBytes);
    for (size_t block = 0; block < 3; ++block) {
        auto* data = static_cast<unsigned char*>(buffers[block].get());
        EXPECT_TRUE(std::all_of(data, data + blockBytes, [block](auto c) { return c == 0x30 + block; }));
    }
    const auto metrics = UC::Metrics::GetAllStatsAndClear();
    const auto& counters = std::get<0>(metrics);
    EXPECT_EQ(counters.at("posix_load_read_ops_total"), 5);
    EXPECT_EQ(counters.at("posix_load_full_block_ops_total"), 1);
    EXPECT_EQ(counters.at("posix_load_read_bytes_total"), 3 * blockBytes);
}

TEST_F(UCQueuedLayerReadTest, TimeoutDrainsReplacementsAndOriginalBeforeReleasingParent)
{
    ASSERT_TRUE(Start(50).Success());
    OpenStageGate gate;
    auto [handle, bytes] = Submit();
    ASSERT_TRUE(handle);
    ASSERT_TRUE(gate.Wait(1));
    auto replanned = engine->ReplanQueuedReads({handle.Value()});
    ASSERT_TRUE(replanned);
    ASSERT_EQ(replanned.Value().size(), 1);
    auto progress = replanned.Value().front().progress;
    auto waited = std::async(std::launch::async, [&] { return engine->Wait(handle.Value()); });
    const auto premature = waited.wait_for(std::chrono::milliseconds(150));
    gate.ReleaseAll();
    EXPECT_EQ(premature, std::future_status::timeout);
    EXPECT_EQ(waited.get(), UC::Status::Timeout());
    EXPECT_EQ(progress->Completed(), 0);
    EXPECT_EQ(bytes->retiredBytes.load(), 3 * blockBytes);
}

TEST_F(UCQueuedLayerReadTest, ShortLayerReadNeverPublishesThatLayer)
{
    std::filesystem::resize_file(layout.DataFilePath(blocks[1], false), 4096);
    ASSERT_TRUE(Start().Success());
    OpenStageGate gate(4);
    auto [handle, bytes] = Submit();
    ASSERT_TRUE(handle);
    ASSERT_TRUE(gate.Wait(1));
    auto replanned = engine->ReplanQueuedReads({handle.Value()});
    ASSERT_TRUE(replanned);
    ASSERT_EQ(replanned.Value().size(), 1);
    auto progress = replanned.Value().front().progress;
    gate.ReleaseFirst();
    ASSERT_TRUE(gate.Wait(4));
    ASSERT_TRUE(WaitCount(*progress, 2));
    gate.ReleaseAll();
    EXPECT_EQ(engine->Wait(handle.Value()), UC::Status::NotFound());
    EXPECT_TRUE(progress->Ready(1, 0));
    EXPECT_FALSE(progress->Ready(1, 1));
    EXPECT_EQ(bytes->retiredBytes.load(), 3 * blockBytes);
}


TEST_F(UCQueuedLayerReadTest, SharedReadGroupPublishesFirstLayersAcrossIndependentParents)
{
    ASSERT_TRUE(Start().Success());
    OpenStageGate gate(4);
    std::vector<UC::Detail::TaskHandle> handles;
    std::vector<std::shared_ptr<UC::Detail::ReadProgress>> credits;
    for (size_t block = 0; block < blocks.size(); ++block) {
        UC::Detail::TaskDesc task;
        task.fullBlockRead = true;
        task.readProgress = std::make_shared<UC::Detail::ReadProgress>();
        task.wholeReadProgress = std::make_shared<UC::Detail::WholeBlockReadProgress>(1);
        credits.push_back(task.readProgress);
        task.push_back({blocks[block], 0, {buffers[block].get()}});
        auto handle = engine->Submit({UC::PosixStore::TransTask::Type::LOAD, std::move(task)});
        ASSERT_TRUE(handle);
        handles.push_back(handle.Value());
    }
    ASSERT_TRUE(gate.Wait(1));
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(blocks.size() - 1);
    std::vector<std::shared_ptr<UC::Detail::LayerReadProgress>> progress;
    for (size_t block = 1; block < blocks.size(); ++block) {
        auto replanned = engine->ReplanQueuedReads({handles[block]}, group);
        ASSERT_TRUE(replanned);
        ASSERT_EQ(replanned.Value().size(), 1);
        progress.push_back(replanned.Value().front().progress);
    }
    gate.ReleaseFirst();
    for (size_t block = 1; block < blocks.size(); ++block) {
        ASSERT_TRUE(WaitCount(*progress[block - 1], 1));
        EXPECT_TRUE(progress[block - 1]->Ready(0, 0));
        EXPECT_FALSE(progress[block - 1]->Ready(0, 1));
        EXPECT_FALSE(engine->Check(handles[block]).Value());
        EXPECT_EQ(credits[block]->retiredBytes.load(), 4096);
        EXPECT_EQ(group->GetState(), UC::Detail::LayerReadGroup::State::WAITING);
        group->FirstLayerReady();
    }
    ASSERT_TRUE(gate.Wait(4));
    gate.ReleaseAll();
    for (size_t block = 0; block < blocks.size(); ++block) {
        ASSERT_TRUE(engine->Wait(handles[block]).Success());
        EXPECT_EQ(credits[block]->retiredBytes.load(), blockBytes);
        auto* data = static_cast<unsigned char*>(buffers[block].get());
        EXPECT_TRUE(std::all_of(data, data + blockBytes, [block](auto c) { return c == 0x30 + block; }));
    }
}

TEST_F(UCQueuedLayerReadTest, InFlightWholeBlockCannotHoldTheFirstLayerGateClosed)
{
    ASSERT_TRUE(Start().Success());
    OpenStageGate gate;
    auto [handle, bytes] = Submit(true);
    ASSERT_TRUE(handle);
    ASSERT_TRUE(gate.Wait(1));
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto replanned = engine->ReplanQueuedReads({handle.Value()}, group);
    ASSERT_TRUE(replanned);
    ASSERT_EQ(replanned.Value().size(), 1);
    auto progress = replanned.Value().front().progress;
    EXPECT_EQ(progress->claimed, (std::vector<bool>{false, true, true}));
    gate.ReleaseFirst();
    const bool layersFinished = WaitCount(*progress, 4);
    EXPECT_TRUE(layersFinished);
    EXPECT_TRUE(progress->Ready(1, 0));
    EXPECT_TRUE(progress->Ready(2, 0));
    // This original whole-block read shares a parent with deferred layers.
    // Its successful completion must be visible before that parent can drain.
    EXPECT_TRUE(progress->Ready(0, 0));
    EXPECT_TRUE(progress->Ready(0, 1));
    EXPECT_FALSE(progress->Ready(1, 1));
    auto complete = engine->Check(handle.Value());
    EXPECT_TRUE(complete);
    if (complete) { EXPECT_FALSE(complete.Value()); }
    group->FirstLayerReady();
    gate.ReleaseAll();
    EXPECT_TRUE(engine->Wait(handle.Value()).Success());
    EXPECT_EQ(bytes->retiredBytes.load(), 3 * blockBytes);
}

TEST_F(UCQueuedLayerReadTest, GatedReplanRejectsUntrackedWholeReadsWithoutChangingTheirPlan)
{
    ASSERT_TRUE(Start().Success());
    OpenStageGate gate;
    auto [handle, bytes] = Submit();
    ASSERT_TRUE(handle);
    ASSERT_TRUE(gate.Wait(1));
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto replanned = engine->ReplanQueuedReads({handle.Value()}, group);
    EXPECT_FALSE(replanned);
    gate.ReleaseAll();
    EXPECT_TRUE(engine->Wait(handle.Value()).Success());
    EXPECT_EQ(bytes->retiredBytes.load(), 3 * blockBytes);
}

TEST_F(UCQueuedLayerReadTest, ShortWholeReadCannotPublishFirstLayerThroughTheSharedParent)
{
    std::filesystem::resize_file(layout.DataFilePath(blocks[0], false), 4096);
    ASSERT_TRUE(Start().Success());
    OpenStageGate gate;
    auto [handle, bytes] = Submit(true);
    ASSERT_TRUE(handle);
    ASSERT_TRUE(gate.Wait(1));
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto replanned = engine->ReplanQueuedReads({handle.Value()}, group);
    ASSERT_TRUE(replanned);
    ASSERT_EQ(replanned.Value().size(), 1);
    auto progress = replanned.Value().front().progress;
    gate.ReleaseFirst();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (bytes->retiredBytes.load() < blockBytes && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_GE(bytes->retiredBytes.load(), blockBytes);
    EXPECT_FALSE(progress->Ready(0, 0));
    EXPECT_FALSE(progress->WholeReady(0));
    EXPECT_EQ(group->GetState(), UC::Detail::LayerReadGroup::State::WAITING);
    group->Cancel();
    gate.ReleaseAll();
    EXPECT_TRUE(engine->Wait(handle.Value()).Failure());
    EXPECT_EQ(bytes->retiredBytes.load(), 3 * blockBytes);
}
