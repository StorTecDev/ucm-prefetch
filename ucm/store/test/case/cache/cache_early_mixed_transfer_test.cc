// Real native queues with CPU copies; no model or accelerator is used.
#include <array>
#include <atomic>
#include <cstring>
#include <thread>
#include <gtest/gtest.h>
#include "cache/cc/early_buffer_pins.h"
#include "cache/cc/early_native_transfer.h"
#include "detail/mock_store.h"
#include "detail/random.h"

class UCEarlyMixedTransferTest : public testing::Test {
protected:
    testing::NiceMock<UC::Test::Detail::MockStore> backend;
    UC::CacheStore::Config config;
    UC::CacheStore::TransBuffer buffer;
    class ObservedTransManager : public UC::CacheStore::TransManager {
        const std::thread::id caller_ = std::this_thread::get_id();
    public:
        std::atomic<size_t> submissions{0}, callerSubmissions{0};
    protected:
        void Dispatch(TaskPtr task, WaiterPtr waiter) override
        {
            ++submissions;
            if (std::this_thread::get_id() == caller_) { ++callerSubmissions; }
            TransManager::Dispatch(std::move(task), std::move(waiter));
        }
    } native;
    std::unique_ptr<UC::CacheStore::EarlyNativeTransfer> queue;

    void SetUp() override
    {
        config.uniqueId = UC::Test::Detail::Random().RandomString(16);
        config.deviceId = 0;
        config.storeBackend = &backend;
        config.tensorSizes = {4096};
        config.shardSize = config.blockSize = 4096;
        config.bufferCapacity = 1 << 20;
        config.shareBufferEnable = false;
        config.loadExclusiveBufferNumber = 0;
        config.cacheFullBlockLoad = true;
        config.timeoutMs = 3000;
        ASSERT_TRUE(buffer.Setup(config).Success());
        ASSERT_TRUE(native.Setup(config, &buffer).Success());
        queue = std::make_unique<UC::CacheStore::EarlyNativeTransfer>(backend, native, config);
        EXPECT_CALL(backend, Load).Times(0);
    }

    static UC::Detail::BlockId Block(unsigned char id)
    {
        UC::Detail::BlockId result{};
        result[0] = static_cast<std::byte>(id);
        return result;
    }

    auto Producer(unsigned char id)
    {
        return UC::CacheStore::EarlyBufferPins::Acquire(buffer, Block(id), 0, true);
    }

    auto Submit(const std::vector<unsigned char>& ids, unsigned char* destination)
    {
        using namespace UC::CacheStore;
        UC::Detail::TaskDesc desc;
        desc.mixedLayerLoad = true;
        for (size_t i = 0; i < ids.size(); ++i) {
            desc.push_back({Block(ids[i]), 0, {destination + i * 4096}});
        }
        TransTask task{TransTask::Type::LOAD, std::move(desc)};
        for (auto id : ids) {
            task.loadHandles.push_back(EarlyBufferPins::Acquire(buffer, Block(id), 0, true));
        }
        return queue->Submit(EarlyNativeTask{std::move(task)});
    }
};

TEST_F(UCEarlyMixedTransferTest, ReadyRequestOvertakesUnreadyRequestWithoutDuplicateRead)
{
    auto blocked = Producer(1);
    auto ready = Producer(2);
    ASSERT_TRUE(blocked && ready);
    std::memset(blocked.Data(), 0x31, 4096);
    std::memset(ready.Data(), 0x62, 4096);
    ready.MarkReady();
    std::array<unsigned char, 4096> first{}, second{};
    auto b = Submit({1}, first.data());
    auto a = Submit({2}, second.data());
    ASSERT_TRUE(a && b);
    EXPECT_TRUE(queue->Wait(a.Value()).Success());
    for (auto byte : second) { EXPECT_EQ(byte, 0x62); }
    auto waiting = queue->Check(b.Value());
    ASSERT_TRUE(waiting);
    EXPECT_FALSE(waiting.Value());
    EXPECT_EQ(blocked.GetState(), UC::CacheStore::TransBuffer::State::LOADING);
    blocked.MarkReady();
    EXPECT_TRUE(queue->Wait(b.Value()).Success());
    for (auto byte : first) { EXPECT_EQ(byte, 0x31); }
}

TEST_F(UCEarlyMixedTransferTest, LastDescriptorReadyDoesNotCompleteParentEarly)
{
    auto first = Producer(1);
    auto last = Producer(2);
    ASSERT_TRUE(first && last);
    std::memset(first.Data(), 0x31, 4096);
    std::memset(last.Data(), 0x62, 4096);
    last.MarkReady();
    std::array<unsigned char, 8192> output{};
    auto result = Submit({1, 2}, output.data());
    ASSERT_TRUE(result);
    // Give the readiness loop an opportunity to observe the original last shard.
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto waiting = queue->Check(result.Value());
    ASSERT_TRUE(waiting);
    EXPECT_FALSE(waiting.Value());
    first.MarkReady();
    EXPECT_TRUE(queue->Wait(result.Value()).Success());
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(output[i], i < 4096 ? 0x31 : 0x62);
    }
}

TEST_F(UCEarlyMixedTransferTest, SourceFailureNeverPublishesSuccessOrPoisonsOtherProducer)
{
    auto failed = Producer(1);
    auto pending = Producer(2);
    ASSERT_TRUE(failed && pending);
    std::array<unsigned char, 8192> output{};
    auto result = Submit({1, 2}, output.data());
    ASSERT_TRUE(result);
    failed.MarkFailed(UC::Status::NotFound());
    EXPECT_EQ(queue->Wait(result.Value()), UC::Status::NotFound());
    EXPECT_EQ(pending.GetState(), UC::CacheStore::TransBuffer::State::LOADING);
    for (auto byte : output) { EXPECT_EQ(byte, 0); }
    pending.MarkFailed(UC::Status::NotFound());
}

TEST_F(UCEarlyMixedTransferTest, UnprotectedAllocationOwnerCannotBecomeMixedConsumer)
{
    std::array<unsigned char, 4096> output{};
    auto result = Submit({7}, output.data());
    ASSERT_TRUE(result);
    EXPECT_TRUE(queue->Wait(result.Value()).Failure());
    for (auto byte : output) { EXPECT_EQ(byte, 0); }
}


TEST_F(UCEarlyMixedTransferTest, TimeoutReleasesConsumerWithoutCancellingSharedProducer)
{
    queue.reset();
    config.timeoutMs = 20;
    queue = std::make_unique<UC::CacheStore::EarlyNativeTransfer>(backend, native, config);
    auto producer = Producer(1);
    ASSERT_TRUE(producer);
    std::array<unsigned char, 4096> output{};
    auto result = Submit({1}, output.data());
    ASSERT_TRUE(result);
    EXPECT_EQ(queue->Wait(result.Value()), UC::Status::Timeout());
    EXPECT_EQ(producer.GetState(), UC::CacheStore::TransBuffer::State::LOADING);
    for (auto byte : output) { EXPECT_EQ(byte, 0); }
    producer.MarkFailed(UC::Status::NotFound());
}

TEST_F(UCEarlyMixedTransferTest, MissingHandleCannotAuthorizeNativeSubmission)
{
    using namespace UC::CacheStore;
    std::array<unsigned char, 4096> output{};
    UC::Detail::TaskDesc desc{{Block(1), 0, {output.data()}}};
    desc.mixedLayerLoad = true;
    auto result = queue->Submit(EarlyNativeTask{TransTask{TransTask::Type::LOAD, desc}});
    ASSERT_TRUE(result);
    EXPECT_TRUE(queue->Wait(result.Value()).Failure());
    for (auto byte : output) { EXPECT_EQ(byte, 0); }
}

TEST_F(UCEarlyMixedTransferTest, FullyReadyLayerSubmitsWithoutPreparationThread)
{
    auto first = Producer(1);
    auto second = Producer(2);
    ASSERT_TRUE(first && second);
    std::memset(first.Data(), 0x31, 4096);
    std::memset(second.Data(), 0x62, 4096);
    first.MarkReady();
    second.MarkReady();
    std::array<unsigned char, 8192> output{};
    auto result = Submit({1, 2}, output.data());
    ASSERT_TRUE(result);
    // Checking the submitting thread avoids timing-dependent assertions about
    // whether an unrelated preparation task happened to finish first.
    EXPECT_EQ(native.callerSubmissions.load(), 1);
    EXPECT_TRUE(queue->Wait(result.Value()).Success());
    EXPECT_EQ(native.submissions.load(), 1);
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(output[i], i < 4096 ? 0x31 : 0x62);
    }
}

TEST_F(UCEarlyMixedTransferTest, EmptyMixedTaskCompletesWithoutNativeSubmission)
{
    auto result = Submit({}, nullptr);
    ASSERT_TRUE(result);
    EXPECT_TRUE(queue->Wait(result.Value()).Success());
    EXPECT_EQ(native.submissions.load(), 0);
}
