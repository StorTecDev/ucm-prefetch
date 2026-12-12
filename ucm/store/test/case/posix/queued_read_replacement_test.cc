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
    Operator::ReadReplacement Plan(uint64_t tag, size_t slot, int firstLabel, size_t layers = 2,
                                   std::shared_ptr<UC::Detail::LayerReadGroup> group = {})
    {
        Operator::ReadReplacement plan;
        plan.tag = tag;
        plan.sourceIndex = slot;
        plan.block = Block(slot);
        plan.layers.resize(layers);
        for (size_t layer = 0; layer < layers; ++layer) {
            auto item = Task(tag, slot, firstLabel + static_cast<int>(layer));
            item.layerReplannable = false;
            item.layerReadGroup = group;
            item.readLayer = layer;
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


TEST_P(UCQueuedReadReplacementTest, OneAttemptMergesReservationsAndUnsubmittedTailByLayer)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>();
    constexpr size_t layers = 14;
    std::vector<Operator::ReadReplacement> first, second;
    for (size_t block = 0; block < 96; ++block) {
        queue->Submit({Task(block < 47 ? 1 : 2, block, -1)});
        auto plan = Plan(block < 47 ? 1 : 2, block, int(block * 100), layers, group);
        (block < 47 ? first : second).push_back(std::move(plan));
    }
    ASSERT_EQ(queue->ReplaceQueuedReads(first).Value(), 47);
    ASSERT_EQ(queue->ReplaceQueuedReads(second).Value(), 49);
    for (size_t layer = 0; layer < layers; ++layer) {
        std::list<Operator::OpenTask> tail;
        for (size_t block = 96; block < 104; ++block) {
            auto task = Task(3, block, int(block * 100 + layer));
            task.layerReplannable = false;
            task.layerReadGroup = group;
            task.readLayer = layer;
            tail.push_back(std::move(task));
        }
        queue->Submit(std::move(tail));
    }
    Start();
    ASSERT_TRUE(results->Wait(104 * layers));
    const auto actual = results->Snapshot();
    std::vector<int> expected;
    for (size_t layer = 0; layer < layers; ++layer) {
        for (size_t block = 0; block < 104; ++block) {
            expected.push_back(int(block * 100 + layer));
        }
    }
    EXPECT_EQ(actual, expected);
}

TEST_P(UCQueuedReadReplacementTest, DifferentAttemptsAndOrdinaryMessagesRetainTheirOrder)
{
    auto a = std::make_shared<UC::Detail::LayerReadGroup>();
    auto b = std::make_shared<UC::Detail::LayerReadGroup>();
    queue->Submit({Task(1, 0, 100), Task(9, 9, 900), Task(2, 2, 200), Task(3, 3, 300)});
    std::vector<Operator::ReadReplacement> first{Plan(1, 0, 10, 2, a)};
    std::vector<Operator::ReadReplacement> other{Plan(2, 2, 20, 2, b)};
    std::vector<Operator::ReadReplacement> second{Plan(3, 3, 30, 2, a)};
    ASSERT_EQ(queue->ReplaceQueuedReads(first).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(other).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(second).Value(), 1);
    Start();
    ASSERT_TRUE(results->Wait(7));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 30, 11, 900, 20, 21, 31}));
}

TEST_P(UCQueuedReadReplacementTest, EarlierQueueAnchorDoesNotBreakAnExistingGroupOrder)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>();
    queue->Submit({Task(1, 0, 100), Task(9, 9, 900), Task(2, 2, 200)});
    std::vector<Operator::ReadReplacement> later{Plan(2, 2, 20, 2, group)};
    std::vector<Operator::ReadReplacement> earlier{Plan(1, 0, 10, 2, group)};
    ASSERT_EQ(queue->ReplaceQueuedReads(later).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(earlier).Value(), 1);
    Start();
    ASSERT_TRUE(results->Wait(5));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{900, 20, 10, 21, 11}));
}

TEST_P(UCQueuedReadReplacementTest, CancellingOneParentDoesNotCancelItsReadGroup)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>();
    std::weak_ptr<UC::Detail::LayerReadGroup> lifetime = group;
    queue->Submit({Task(1, 0, 100), Task(2, 1, 200)});
    std::vector<Operator::ReadReplacement> first{Plan(1, 0, 10, 2, group)};
    std::vector<Operator::ReadReplacement> second{Plan(2, 1, 20, 2, group)};
    std::atomic<size_t> cancelled{0};
    for (auto& layer : first.front().layers) {
        layer.front().callback = [&](Operator::OpenResult result) {
            EXPECT_EQ(result.error, ECANCELED);
            ++cancelled;
        };
    }
    ASSERT_EQ(queue->ReplaceQueuedReads(first).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(second).Value(), 1);
    group.reset();
    EXPECT_FALSE(lifetime.expired());
    queue->CancelQueued(1);
    EXPECT_EQ(cancelled.load(), 2);
    EXPECT_FALSE(lifetime.expired());
    Start();
    ASSERT_TRUE(results->Wait(2));
    queue.reset();
    EXPECT_TRUE(lifetime.expired());
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{20, 21}));
}

TEST_P(UCQueuedReadReplacementTest, InconsistentReadGroupLeavesOriginalsUntouched)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>();
    queue->Submit({Task(1, 0, 100)});
    std::vector<Operator::ReadReplacement> plans{Plan(1, 0, 10, 2, group)};
    plans.front().layers.back().front().layerReadGroup =
        std::make_shared<UC::Detail::LayerReadGroup>();
    EXPECT_FALSE(queue->ReplaceQueuedReads(plans));
    EXPECT_FALSE(plans.front().replaced);
    Start();
    ASSERT_TRUE(results->Wait(1));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{100}));
}

TEST_P(UCQueuedReadReplacementTest, WrongLayerIdentityLeavesOriginalsUntouched)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>();
    queue->Submit({Task(1, 0, 100)});
    std::vector<Operator::ReadReplacement> plans{Plan(1, 0, 10, 2, group)};
    plans.front().layers.back().front().readLayer = 0;
    EXPECT_FALSE(queue->ReplaceQueuedReads(plans));
    Start();
    ASSERT_TRUE(results->Wait(1));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{100}));
}

INSTANTIATE_TEST_SUITE_P(ReadQueueModes, UCQueuedReadReplacementTest, testing::Values(0, 2));

TEST_P(UCQueuedReadReplacementTest, FirstLayerGateWaitsForEveryReservationWithoutBlockingOtherReads)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(2);
    auto a = Plan(1, 0, 10, 3, group);
    auto b = Plan(2, 1, 20, 3, group);
    std::list<Operator::OpenTask> tasks;
    for (auto& layer : a.layers) { tasks.splice(tasks.end(), layer); }
    for (auto& layer : b.layers) { tasks.splice(tasks.end(), layer); }
    queue->Submit(std::move(tasks));
    queue->Submit({Task(3, 2, 30)});
    Start();
    ASSERT_TRUE(results->Wait(3));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 20, 30}));
    group->FirstLayerReady();
    queue->Submit({Task(4, 3, 40)});
    ASSERT_TRUE(results->Wait(4));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 20, 30, 40}));
    group->FirstLayerReady();
    ASSERT_TRUE(results->Wait(8));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 20, 30, 40, 11, 21, 12, 22}));
}

TEST_P(UCQueuedReadReplacementTest, CancelDeferredTagCompletesEachDescriptorOnce)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto a = Plan(1, 0, 10, 3, group);
    auto b = Plan(2, 1, 20, 3, group);
    std::list<Operator::OpenTask> tasks;
    for (auto& layer : a.layers) { tasks.splice(tasks.end(), layer); }
    for (auto& layer : b.layers) { tasks.splice(tasks.end(), layer); }
    queue->Submit(std::move(tasks));
    queue->CancelQueued(1);
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 11, 12}));
    group->Cancel();
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 11, 12, 21, 22}));
    group->Cancel();
    group->FirstLayerReady();
    Start();
    ASSERT_TRUE(results->Wait(6));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 11, 12, 21, 22, 20}));
}

TEST_P(UCQueuedReadReplacementTest, ReplannedFutureLayersStayDeferredAfterFirstLayerDequeues)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    queue->Submit({Task(1, 0, 100), Task(2, 1, 200), Task(3, 2, 30)});
    std::vector<Operator::ReadReplacement> plans;
    plans.push_back(Plan(1, 0, 10, 2, group));
    plans.push_back(Plan(2, 1, 20, 2, group));
    ASSERT_EQ(queue->ReplaceQueuedReads(plans).Value(), 2);
    Start();
    ASSERT_TRUE(results->Wait(3));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 20, 30}));
    group->FirstLayerReady();
    ASSERT_TRUE(results->Wait(5));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 20, 30, 11, 21}));
}

TEST_P(UCQueuedReadReplacementTest, CancelledGateRejectsLateReadsOutsideQueueLock)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    group->Cancel();
    auto plan = Plan(1, 0, 10, 2, group);
    std::list<Operator::OpenTask> tasks;
    for (auto& layer : plan.layers) { tasks.splice(tasks.end(), layer); }
    for (auto& task : tasks) {
        auto callback = task.callback;
        task.callback = [&, callback](auto opened) {
            EXPECT_EQ(opened.error, ECANCELED);
            queue->CancelQueued(999);
            callback(opened);
        };
    }
    queue->Submit(std::move(tasks));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 11}));
}

TEST_P(UCQueuedReadReplacementTest, GateNotificationAfterQueueShutdownDoesNotAccessDeadOwner)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto plan = Plan(1, 0, 10, 2, group);
    std::list<Operator::OpenTask> tasks;
    for (auto& layer : plan.layers) { tasks.splice(tasks.end(), layer); }
    queue->Submit(std::move(tasks));
    queue->CancelQueued(1);
    queue.reset();
    group->FirstLayerReady();
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 11}));
}

TEST_P(UCQueuedReadReplacementTest, ReplannedGateRetainsItsPlaceAheadOfLaterReads)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    queue->Submit({Task(9, 9, 9), Task(1, 0, 100)});
    auto plan = Plan(1, 0, 10, 3, group);
    auto callback = plan.layers.front().front().callback;
    plan.layers.front().front().callback = [&, callback, group](auto opened) {
        queue->Submit({Task(2, 1, 20), Task(3, 2, 30)});
        callback(opened);
        group->FirstLayerReady();
    };
    std::vector<Operator::ReadReplacement> plans{std::move(plan)};
    ASSERT_EQ(queue->ReplaceQueuedReads(plans).Value(), 1);
    Start();
    ASSERT_TRUE(results->Wait(6));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{9, 10, 11, 12, 20, 30}));
}

TEST_P(UCQueuedReadReplacementTest, DirectGatedLayersKeepTheirOriginalQueuePosition)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto plan = Plan(1, 0, 10, 3, group);
    auto callback = plan.layers.front().front().callback;
    plan.layers.front().front().callback = [&, callback, group](auto opened) {
        queue->Submit({Task(2, 1, 20)});
        callback(opened);
        group->FirstLayerReady();
    };
    std::list<Operator::OpenTask> tasks;
    for (auto& layer : plan.layers) { tasks.splice(tasks.end(), layer); }
    queue->Submit(std::move(tasks));
    Start();
    ASSERT_TRUE(results->Wait(4));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 11, 12, 20}));
}

TEST_P(UCQueuedReadReplacementTest, ReleasingGatesInReverseOrderPreservesEarlierQueueWork)
{
    auto first = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto second = std::make_shared<UC::Detail::LayerReadGroup>(1);
    queue->Submit({Task(9, 9, 9), Task(1, 0, 100), Task(2, 1, 200), Task(3, 2, 30)});
    std::vector<Operator::ReadReplacement> a{Plan(1, 0, 10, 3, first)};
    std::vector<Operator::ReadReplacement> b{Plan(2, 1, 20, 3, second)};
    ASSERT_EQ(queue->ReplaceQueuedReads(a).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(b).Value(), 1);
    second->FirstLayerReady();
    first->FirstLayerReady();
    Start();
    ASSERT_TRUE(results->Wait(8));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{9, 10, 11, 12, 20, 21, 22, 30}));
}

TEST_P(UCQueuedReadReplacementTest, CancelledHeldReadsDoNotReappearAtTheirOldPosition)
{
    auto group = std::make_shared<UC::Detail::LayerReadGroup>(1);
    queue->Submit({Task(1, 0, 100), Task(2, 1, 20)});
    auto plan = Plan(1, 0, 10, 3, group);
    for (auto& layer : plan.layers) {
        auto callback = layer.front().callback;
        layer.front().callback = [callback](auto opened) {
            EXPECT_EQ(opened.error, ECANCELED);
            callback(opened);
        };
    }
    std::vector<Operator::ReadReplacement> plans{std::move(plan)};
    ASSERT_EQ(queue->ReplaceQueuedReads(plans).Value(), 1);
    queue->CancelQueued(1);
    group->FirstLayerReady();
    queue->Submit({Task(3, 2, 30)});
    Start();
    ASSERT_TRUE(results->Wait(5));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 11, 12, 20, 30}));
}

TEST_P(UCQueuedReadReplacementTest, RestoredPositionRespectsOtherGroupsLayerMergedWork)
{
    auto other = std::make_shared<UC::Detail::LayerReadGroup>();
    auto gated = std::make_shared<UC::Detail::LayerReadGroup>(1);
    queue->Submit({Task(1, 0, 100), Task(9, 9, 9), Task(2, 1, 200), Task(3, 2, 300)});
    std::vector<Operator::ReadReplacement> first{Plan(1, 0, 10, 2, other)};
    std::vector<Operator::ReadReplacement> last{Plan(3, 2, 30, 2, other)};
    std::vector<Operator::ReadReplacement> middle{Plan(2, 1, 20, 2, gated)};
    ASSERT_EQ(queue->ReplaceQueuedReads(first).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(last).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(middle).Value(), 1);
    gated->FirstLayerReady();
    Start();
    ASSERT_TRUE(results->Wait(7));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 30, 11, 9, 20, 21, 31}));
}


TEST_P(UCQueuedReadReplacementTest, RestoredLayersStayBehindAnotherPendingFirstLayer)
{
    auto first = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto second = std::make_shared<UC::Detail::LayerReadGroup>(1);
    queue->Submit({Task(1, 0, 100), Task(2, 1, 200)});
    auto a = Plan(1, 0, 10, 3, first);
    auto b = Plan(2, 1, 20, 3, second);
    auto callbackA = a.layers.front().front().callback;
    a.layers.front().front().callback = [callbackA, first](auto opened) {
        callbackA(opened);
        first->FirstLayerReady();
    };
    auto callbackB = b.layers.front().front().callback;
    b.layers.front().front().callback = [callbackB, second](auto opened) {
        callbackB(opened);
        second->FirstLayerReady();
    };
    std::vector<Operator::ReadReplacement> plansA{std::move(a)};
    std::vector<Operator::ReadReplacement> plansB{std::move(b)};
    ASSERT_EQ(queue->ReplaceQueuedReads(plansA).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(plansB).Value(), 1);
    Start();
    ASSERT_TRUE(results->Wait(6));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 20, 11, 12, 21, 22}));
}

TEST_P(UCQueuedReadReplacementTest, PendingFirstLayerKeepsInterveningOrdinaryFifoOrder)
{
    auto first = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto second = std::make_shared<UC::Detail::LayerReadGroup>(1);
    queue->Submit({Task(1, 0, 100), Task(9, 9, 90), Task(2, 1, 200), Task(3, 2, 30)});
    auto a = Plan(1, 0, 10, 3, first);
    auto b = Plan(2, 1, 20, 1, second);
    auto callback = a.layers.front().front().callback;
    a.layers.front().front().callback = [callback, first](auto opened) {
        callback(opened);
        first->FirstLayerReady();
    };
    std::vector<Operator::ReadReplacement> plansA{std::move(a)};
    std::vector<Operator::ReadReplacement> plansB{std::move(b)};
    ASSERT_EQ(queue->ReplaceQueuedReads(plansA).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(plansB).Value(), 1);
    Start();
    ASSERT_TRUE(results->Wait(6));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 90, 20, 11, 12, 30}));
}

TEST_P(UCQueuedReadReplacementTest, OpenOtherGateDoesNotCreateAPendingFirstLayerBarrier)
{
    auto first = std::make_shared<UC::Detail::LayerReadGroup>(1);
    auto second = std::make_shared<UC::Detail::LayerReadGroup>();
    queue->Submit({Task(1, 0, 100), Task(2, 1, 200)});
    auto a = Plan(1, 0, 10, 3, first);
    auto callback = a.layers.front().front().callback;
    a.layers.front().front().callback = [callback, first](auto opened) {
        callback(opened);
        first->FirstLayerReady();
    };
    std::vector<Operator::ReadReplacement> plansA{std::move(a)};
    std::vector<Operator::ReadReplacement> plansB{Plan(2, 1, 20, 1, second)};
    ASSERT_EQ(queue->ReplaceQueuedReads(plansA).Value(), 1);
    ASSERT_EQ(queue->ReplaceQueuedReads(plansB).Value(), 1);
    Start();
    ASSERT_TRUE(results->Wait(4));
    EXPECT_EQ(results->Snapshot(), (std::vector<int>{10, 11, 12, 20}));
}
