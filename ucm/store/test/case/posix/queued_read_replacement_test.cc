// Queue ownership races use real open workers, without storage or accelerator I/O.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <future>
#include <gtest/gtest.h>
#include "detail/random.h"
#include "posix/cc/block_operator.h"

class UCQueuedReadReplacementTest : public testing::TestWithParam<size_t> {
protected:
    using Operator = UC::PosixStore::BlockOperator;
    struct Results {
        std::mutex mutex;
        std::condition_variable cv;
        std::vector<int> labels;
        void Record(int label)
        {
            std::lock_guard<std::mutex> lock(mutex);
            labels.push_back(label);
            cv.notify_all();
        }
        bool Wait(size_t count)
        {
            std::unique_lock<std::mutex> lock(mutex);
            return cv.wait_for(lock, std::chrono::seconds(3), [&] { return labels.size() >= count; });
        }
        auto Snapshot()
        {
            std::lock_guard<std::mutex> lock(mutex);
            return labels;
        }
    };
    std::shared_ptr<Results> results = std::make_shared<Results>();
    UC::PosixStore::SpaceLayout layout;
    std::unique_ptr<Operator> queue;
    std::filesystem::path path;

    void SetUp() override
    {
        path = std::filesystem::temp_directory_path() /
            ("ucm-queued-read-" + UC::Test::Detail::Random().RandomString(16));
        std::filesystem::create_directories(path);
        UC::PosixStore::Config config;
        config.storageBackends = {path.string()};
        config.dataDirShardBytes = 0;
        ASSERT_TRUE(layout.Setup(config).Success());
        queue = std::make_unique<Operator>();
        queue->Setup(&layout, 0, 0, GetParam());
    }
    void TearDown() override
    {
        queue.reset();
        if (!path.empty()) { std::filesystem::remove_all(path); }
    }
    static UC::Detail::BlockId Block(size_t slot)
    {
        UC::Detail::BlockId block{};
        block[0] = static_cast<std::byte>(slot + 1);
        return block;
    }
    Operator::OpenTask Task(uint64_t tag, size_t slot, int label, bool writable = false)
    {
        Operator::OpenTask item;
        item.id = Block(slot);
        item.activated = writable;
        item.flags = writable ? O_WRONLY | O_CREAT : O_RDONLY;
        item.tag = tag;
        item.sourceIndex = slot;
        item.layerReplannable = true;
        item.callback = [sink = results, label](Operator::OpenResult result) {
            if (result.fd >= 0) { ::close(result.fd); }
            sink->Record(label);
        };
        return item;
    }
    Operator::ReadReplacement Plan(uint64_t tag, size_t slot, int firstLabel, size_t layers = 2)
    {
        Operator::ReadReplacement plan;
        plan.tag = tag;
        plan.sourceIndex = slot;
        plan.block = Block(slot);
        plan.layers.resize(layers);
        for (size_t layer = 0; layer < layers; ++layer) {
            auto item = Task(tag, slot, firstLabel + static_cast<int>(layer));
            item.layerReplannable = false;
            plan.layers[layer].push_back(std::move(item));
        }
        return plan;
    }
    void Start() { queue->Setup(&layout, 1, 0, GetParam()); }
};

TEST_P(UCQueuedReadReplacementTest, ReordersClaimedBlocksByLayerAndPreservesOtherReads)
{
    queue->Submit({Task(9, 9, 9), Task(1, 0, 100), Task(2, 2, 20),
                   Task(1, 1, 200), Task(3, 3, 30)});
    std::vector<Operator::ReadReplacement> plans;
    plans.push_back(Plan(1, 0, 10));
    plans.push_back(Plan(1, 1, 12));
    auto replaced = queue->ReplaceQueuedReads(plans);
    ASSERT_TRUE(replaced);
    EXPECT_EQ(replaced.Value(), 2);
    Start();
    ASSERT_TRUE(results->Wait(7));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{9, 10, 12, 11, 13, 20, 30}));
}

TEST_P(UCQueuedReadReplacementTest, AlreadyDequeuedReadRemainsTheOnlyProducer)
{
    struct Gate {
        std::promise<void> entered, release;
    };
    auto gate = std::make_shared<Gate>();
    auto release = gate->release.get_future().share();
    auto first = Task(1, 0, 100);
    auto callback = first.callback;
    first.callback = [gate, release, callback](Operator::OpenResult result) {
        gate->entered.set_value();
        release.wait_for(std::chrono::seconds(3));
        callback(result);
    };
    queue->Submit({std::move(first), Task(1, 1, 200)});
    Start();
    ASSERT_EQ(gate->entered.get_future().wait_for(std::chrono::seconds(3)), std::future_status::ready);
    std::vector<Operator::ReadReplacement> plans;
    plans.push_back(Plan(1, 0, 10));
    plans.push_back(Plan(1, 1, 12));
    auto replaced = queue->ReplaceQueuedReads(plans);
    EXPECT_TRUE(replaced);
    if (replaced) { EXPECT_EQ(replaced.Value(), 1); }
    gate->release.set_value();
    ASSERT_TRUE(results->Wait(3));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{100, 12, 13}));
}

TEST_P(UCQueuedReadReplacementTest, InvalidPlanLeavesEveryOriginalReadQueued)
{
    queue->Submit({Task(1, 0, 100), Task(1, 1, 200)});
    std::vector<Operator::ReadReplacement> plans;
    plans.push_back(Plan(1, 0, 10));
    plans.push_back(Plan(1, 1, 20));
    plans.back().layers.back().front().tag = 7;
    EXPECT_FALSE(queue->ReplaceQueuedReads(plans));
    EXPECT_FALSE(plans.front().replaced);
    Start();
    ASSERT_TRUE(results->Wait(2));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{100, 200}));
}

TEST_P(UCQueuedReadReplacementTest, ReplacementCannotBeClaimedTwice)
{
    queue->Submit({Task(1, 0, 100)});
    std::vector<Operator::ReadReplacement> first{Plan(1, 0, 10)};
    auto replaced = queue->ReplaceQueuedReads(first);
    ASSERT_TRUE(replaced);
    EXPECT_EQ(replaced.Value(), 1);
    std::vector<Operator::ReadReplacement> second{Plan(1, 0, 20)};
    replaced = queue->ReplaceQueuedReads(second);
    ASSERT_TRUE(replaced);
    EXPECT_EQ(replaced.Value(), 0);
    Start();
    ASSERT_TRUE(results->Wait(2));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 11}));
}

TEST_P(UCQueuedReadReplacementTest, WritesAndUnmarkedReadsAreNotClaimed)
{
    auto read = Task(1, 1, 200);
    read.layerReplannable = false;
    queue->Submit({Task(1, 0, 100, true), std::move(read)});
    std::vector<Operator::ReadReplacement> plans{Plan(1, 0, 10), Plan(1, 1, 20)};
    auto replaced = queue->ReplaceQueuedReads(plans);
    ASSERT_TRUE(replaced);
    EXPECT_EQ(replaced.Value(), 0);
    Start();
    ASSERT_TRUE(results->Wait(2));
    auto actual = results->Snapshot();
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, (std::vector<int>{100, 200}));
}

TEST_P(UCQueuedReadReplacementTest, CancellationAndReplacementHaveOneCompletionOwner)
{
    for (int iteration = 0; iteration < 20; ++iteration) {
        const uint64_t tag = iteration + 1;
        auto completed = std::make_shared<std::atomic<int>>(0);
        auto original = Task(tag, 0, 100);
        original.callback = [completed](Operator::OpenResult result) {
            EXPECT_EQ(result.error, ECANCELED);
            ++*completed;
        };
        queue->Submit({std::move(original)});
        std::vector<Operator::ReadReplacement> plans{Plan(tag, 0, 10, 3)};
        auto pending = std::make_shared<std::atomic<int>>(3);
        for (auto& layer : plans.front().layers) {
            layer.front().callback = [completed, pending](Operator::OpenResult result) {
                EXPECT_EQ(result.error, ECANCELED);
                if (--*pending == 0) { ++*completed; }
            };
        }
        std::promise<void> start;
        auto barrier = start.get_future().share();
        std::thread cancel([&] { barrier.wait(); queue->CancelQueued(tag); });
        std::thread replace([&] {
            barrier.wait();
            auto result = queue->ReplaceQueuedReads(plans);
            EXPECT_TRUE(result);
        });
        start.set_value();
        cancel.join();
        replace.join();
        EXPECT_EQ(completed->load(), 1);
    }
}

TEST_P(UCQueuedReadReplacementTest, EmptyAndDuplicatePlansLeaveTheOriginalOrder)
{
    queue->Submit({Task(1, 0, 100), Task(2, 1, 200)});
    std::vector<Operator::ReadReplacement> empty;
    auto result = queue->ReplaceQueuedReads(empty);
    ASSERT_TRUE(result);
    EXPECT_EQ(result.Value(), 0);
    std::vector<Operator::ReadReplacement> duplicate{Plan(1, 0, 10), Plan(1, 0, 20)};
    EXPECT_FALSE(queue->ReplaceQueuedReads(duplicate));
    Start();
    ASSERT_TRUE(results->Wait(2));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{100, 200}));
}

INSTANTIATE_TEST_SUITE_P(ReadQueueModes, UCQueuedReadReplacementTest, testing::Values(0, 2));
