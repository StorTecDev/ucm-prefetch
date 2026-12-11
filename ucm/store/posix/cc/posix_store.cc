/**
 * MIT License
 *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#include <algorithm>
#include <array>
#include <limits.h>
#include <cstdint>
#include <unordered_set>
#include <fmt/ranges.h>
#include "logger/logger.h"
#include "metrics_api.h"
#include "posix_file.h"
#include "packed_layout.h"
#include "read_lease.h"
#include "space_manager.h"
#include "trans_manager.h"
#include "type/random_block_id.h"
#include "ucmstore_v1.h"

namespace UC::PosixStore {

class PosixStore : public StoreV1 {
    static constexpr size_t kHealthIoSize = 4096;

    SpaceManager spaceMgr_;
    TransManager transMgr_;
    bool transEnable_{false};
    bool ioDirect_{false};
    bool fullBlockReadSupported_{false};
    size_t shardsPerBlock_{0};
    size_t diskBlockBytes_{0};
    std::vector<size_t> packedLayerBytes_;
    const Detail::BlockId healthBlockId_{Detail::RandomBlockId()};

    Status CheckPathHealth(const std::string& path)
    {
        alignas(kHealthIoSize) std::array<uint8_t, kHealthIoSize> expected{};
        alignas(kHealthIoSize) std::array<uint8_t, kHealthIoSize> actual{};
        expected.fill(0x5a);

        PosixFile file{path};
        auto flags = PosixFile::OpenFlag::CREATE | PosixFile::OpenFlag::READ_WRITE;
        if (ioDirect_) { flags |= PosixFile::OpenFlag::DIRECT; }
        auto status = file.Open(flags);
        if (status.Failure()) { return status; }
        status = file.Write(expected.data(), expected.size(), 0);
        if (status.Success() && !ioDirect_) { status = file.Sync(); }
        if (status.Success()) { status = file.Read(actual.data(), actual.size(), 0); }
        file.Close();
        auto cleanup = file.Remove();
        if (status.Success() && actual != expected) {
            status = Status::Error("health data mismatch");
        }
        return status.Failure() ? status : cleanup;
    }

public:
    Status Setup(const Detail::Dictionary& inConfig) override
    {
        auto config = ParseConfig(inConfig);
        auto s = Configure(inConfig, config);
        if (s.Failure()) { return s; }
        s = CheckConfig(config);
        if (s.Failure()) [[unlikely]] {
            UC_ERROR("Failed to check config params: {}.", s);
            return s;
        }
        s = PrepareStorage(config);
        if (s.Failure()) { return s; }
        s = spaceMgr_.Setup(config);
        if (s.Failure()) [[unlikely]] { return s; }
        transEnable_ = config.deviceId >= 0;
        ioDirect_ = config.ioDirect;
        fullBlockReadSupported_ = EarlyLayoutEnabled() && config.ioEngine == "aio" && config.shardSize > 0 &&
            config.blockSize / config.shardSize <= IOV_MAX && config.blockSize <= UINT32_MAX;
        shardsPerBlock_ = config.shardSize ? config.blockSize / config.shardSize : 0;
        diskBlockBytes_ = config.DiskBlockBytes();
        packedLayerBytes_ = config.layerBytes;
        if (transEnable_) {
            s = transMgr_.Setup(config, spaceMgr_.GetLayout());
            if (s.Failure()) [[unlikely]] { return s; }
        }
        ShowConfig(config);
        return Status::OK();
    }
    std::string Readme() const override { return "PosixStore"; }
    bool SupportsFullBlockRead() const override { return fullBlockReadSupported_; }
    bool SupportsFullBlockWrite() const override { return fullBlockReadSupported_; }
    Expected<std::shared_ptr<void>> AcquireWriteLease(const Detail::BlockId& block) override
    {
        if (!SupportsFullBlockWrite()) { return Status::InvalidParam("write leases unsupported"); }
        return PosixReadLease::AcquireWriteGuard(*spaceMgr_.GetLayout(), block);
    }
    Status CommitDump(const Detail::BlockId& block) override
    {
        if (!SupportsFullBlockWrite()) { return Status::InvalidParam("explicit commit unsupported"); }
        const auto* layout = spaceMgr_.GetLayout();
        // A failed rename must retain the only persisted copy for a later retry.
        return PosixFile{layout->DataFilePath(block, true)}.Rename(
            layout->DataFilePath(block, false));
    }
    Expected<std::vector<Detail::QueuedLayerRead>> ReplanQueuedReads(
        const std::vector<Detail::TaskHandle>& handles,
        std::shared_ptr<Detail::LayerReadGroup> group = {}) override
    {
        if (!SupportsFullBlockRead()) { return std::vector<Detail::QueuedLayerRead>{}; }
        return transMgr_.ReplanQueuedReads(handles, std::move(group));
    }
    size_t FullBlockReadBytes() const override { return diskBlockBytes_; }
    size_t PackedLayerBytes(size_t index) const override
    { return index < packedLayerBytes_.size() ? packedLayerBytes_[index] : 0; }

    Expected<std::vector<uint8_t>> Lookup(const Detail::BlockId* blocks, size_t num) override
    {
        RecordLookupQueries(num);
        auto res = spaceMgr_.Lookup(blocks, num);
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to lookup blocks({}).", res.Error(), num);
            return res;
        }
        size_t hitCount = 0;
        for (const auto hit : res.Value()) { hitCount += static_cast<size_t>(hit != 0); }
        RecordLookupHits(hitCount);
        return res;
    }
    Expected<ssize_t> LookupOnPrefix(const Detail::BlockId* blocks, size_t num) override
    {
        RecordLookupQueries(num);
        auto res = spaceMgr_.LookupOnPrefix(blocks, num);
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to lookup blocks({}).", res.Error(), num);
            return res;
        }
        RecordLookupHits(static_cast<size_t>(res.Value() + 1));
        return res;
    }
    Expected<ssize_t> LookupOnReverse(const Detail::BlockId* blocks, size_t num) override
    {
        RecordLookupQueries(num);
        auto res = spaceMgr_.LookupOnReverse(blocks, num);
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to lookup blocks({}).", res.Error(), num);
            return res;
        }
        RecordLookupHits(res.Value() >= 0 ? 1 : 0);
        return res;
    }
    void Prefetch(const Detail::BlockId* blocks, size_t num) override
    {
        spaceMgr_.Prefetch(blocks, num);
    }
    Status CheckHealth() override
    {
        auto result = Status::OK();
        for (const auto& path : spaceMgr_.GetLayout()->HealthCheckPaths(healthBlockId_, true)) {
            auto status = CheckPathHealth(path);
            if (result.Success() && status.Failure()) { result = status; }
        }
        return result;
    }
    Expected<Detail::TaskHandle> Load(Detail::TaskDesc task) override
    {
        if (!transEnable_) { return Status::Error("transfer is not enable"); }
        if (task.fullBlockWrite || task.deferWriteCommit || task.finalizeBlockDump) {
            return Status::InvalidParam("write options used for load");
        }
        if (task.fullBlockRead) {
            if (!SupportsFullBlockRead()) {
                return Status::InvalidParam("full-block reads require Posix AIO and a valid iovec size");
            }
            for (const auto& block : task) {
                const bool contiguous = block.addrs.size() == 1 && block.addrs.front();
                if (block.index != 0 || (!contiguous && block.addrs.size() != shardsPerBlock_)) {
                    return Status::InvalidParam("invalid full-block read destinations");
                }
            }
        }
        auto res = transMgr_.GetIoEngine()->Submit({TransTask::Type::LOAD, std::move(task)});
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to submit load task({}).", res.Error(), task.brief);
        }
        return res;
    }
    Expected<Detail::TaskHandle> Dump(Detail::TaskDesc task) override
    {
        if (!transEnable_) { return Status::Error("transfer is not enable"); }
        if (task.fullBlockRead || task.finalizeBlockDump) {
            return Status::InvalidParam("invalid POSIX dump options");
        }
        if (task.deferWriteCommit && !SupportsFullBlockWrite()) {
            return Status::InvalidParam("deferred commit requires EarlyPosix AIO");
        }
        if (task.fullBlockWrite) {
            if (!SupportsFullBlockWrite()) {
                return Status::InvalidParam("full-block writes require EarlyPosix AIO");
            }
            std::unordered_set<Detail::BlockId, Detail::BlockIdHasher> blocks;
            for (const auto& block : task) {
                if (block.index != 0 || block.addrs.size() != 1 || !block.addrs.front() ||
                    !blocks.insert(block.owner).second) {
                    return Status::InvalidParam("invalid full-block write sources");
                }
            }
        }
        auto res = transMgr_.GetIoEngine()->Submit({TransTask::Type::DUMP, std::move(task)});
        if (!res) [[unlikely]] {
            UC_ERROR("Failed({}) to submit dump task({}).", res.Error(), task.brief);
        }
        return res;
    }
    Expected<bool> Check(Detail::TaskHandle taskId) override
    {
        auto res = transMgr_.GetIoEngine()->Check(taskId);
        if (!res) [[unlikely]] { UC_ERROR("Failed({}) to check task({}).", res.Error(), taskId); }
        return res;
    }
    Status Wait(Detail::TaskHandle taskId) override
    {
        auto s = transMgr_.GetIoEngine()->Wait(taskId);
        if (s.Failure()) [[unlikely]] { UC_ERROR("Failed({}) to wait task({}).", s, taskId); }
        return s;
    }

protected:
    virtual bool EarlyLayoutEnabled() const { return false; }
    virtual Status Configure(const Detail::Dictionary& input, Config&)
    {
        if (input.Contains("posix_packed_layer_bytes")) {
            return Status::InvalidParam("packed layout requires EarlyPosix");
        }
        return Status::OK();
    }
    virtual Status PrepareStorage(Config&) { return Status::OK(); }
    const SpaceLayout* GetLayout() const { return spaceMgr_.GetLayout(); }

    Status CheckPackedTask(const Detail::TaskDesc& task) const
    {
        if (packedLayerBytes_.empty() || task.fullBlockRead || task.fullBlockWrite) { return Status::OK(); }
        for (const auto& shard : task) {
            if (shard.index >= packedLayerBytes_.size() || shard.addrs.size() != 1 ||
                !shard.addrs.front()) {
                return Status::InvalidParam("invalid packed host slice");
            }
        }
        return Status::OK();
    }

private:
    static void RecordLookupQueries(size_t count)
    {
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("posix_lookup_query_blocks_total"),
                                 static_cast<double>(count));
    }

    static void RecordLookupHits(size_t hitCount)
    {
        UC::Metrics::UpdateStats(NAME_TO_METRIC_ID("posix_lookup_hit_blocks_total"),
                                 static_cast<double>(hitCount));
    }

    Config ParseConfig(const Detail::Dictionary& inConfig)
    {
        Config config;
        inConfig.Get("storage_backends", config.storageBackends);
        inConfig.GetNumber("device_id", config.deviceId);
        inConfig.GetNumber("tensor_size", config.tensorSize);
        inConfig.GetNumber("shard_size", config.shardSize);
        inConfig.GetNumber("block_size", config.blockSize);
        inConfig.Get("posix_io_engine", config.ioEngine);
        inConfig.Get("io_direct", config.ioDirect);
        inConfig.Get("cpu_affinity_cores", config.cpuAffinityCores);
        inConfig.GetNumber("posix_data_trans_concurrency", config.dataTransConcurrency);
        inConfig.GetNumber("posix_lookup_concurrency", config.lookupConcurrency);
        inConfig.GetNumber("posix_open_concurrency", config.openConcurrency);
        inConfig.GetNumber("posix_commit_concurrency", config.commitConcurrency);
        inConfig.GetNumber("posix_write_inflight_limit", config.writeInflightLimit);
        inConfig.GetNumber("timeout_ms", config.timeoutMs);
        inConfig.GetNumber("data_dir_shard_bytes", config.dataDirShardBytes);
        inConfig.Get("posix_gc_enable", config.posixGcEnable);
        inConfig.Get("posix_gc_recycle_percent", config.posixGcRecyclePercent);
        inConfig.Get("posix_gc_precise_mode", config.posixGcPreciseMode);
        inConfig.Get("posix_gc_candidate_extra_percent", config.posixGcCandidateExtraPercent);
        inConfig.GetNumber("posix_gc_concurrency", config.posixGcConcurrency);
        inConfig.GetNumber("posix_gc_check_interval_sec", config.posixGcCheckIntervalSec);
        inConfig.GetNumber("posix_capacity_gb", config.posixCapacityGb);
        inConfig.Get("posix_gc_trigger_threshold_ratio", config.posixGcTriggerThresholdRatio);
        inConfig.GetNumber("posix_gc_max_recycle_count_per_shard",
                           config.posixGcMaxRecycleCountPerShard);
        inConfig.Get("posix_gc_shard_sample_ratio", config.posixGcShardSampleRatio);
        inConfig.GetNumber("posix_gc_task_timeout_ms", config.posixGcTaskTimeoutMs);
        inConfig.Get("posix_gc_cross_instance_lock", config.posixGcCrossInstanceLock);
        inConfig.GetNumber("posix_gc_heartbeat_interval_sec", config.posixGcHeartbeatIntervalSec);
        inConfig.GetNumber("posix_gc_stale_threshold_sec", config.posixGcStaleThresholdSec);
        DeriveGcLeaseTimings(config);
        return config;
    }
    static void DeriveGcLeaseTimings(Config& config)
    {
        constexpr size_t kMinStaleSec = 60;
        const auto interval = config.posixGcCheckIntervalSec;
        if (config.posixGcHeartbeatIntervalSec == 0) {
            config.posixGcHeartbeatIntervalSec = std::max<size_t>(1, interval / 4);
        }
        if (config.posixGcStaleThresholdSec == 0) {
            config.posixGcStaleThresholdSec = std::max(interval * 2, kMinStaleSec);
        }
    }
    Status CheckConfig(const Config& config)
    {
        if (config.storageBackends.empty()) {
            return Status::InvalidParam("invalid storage backends");
        }
        if (config.deviceId < -1) {
            return Status::InvalidParam("invalid device({})", config.deviceId);
        }
        if (config.lookupConcurrency == 0) {
            return Status::InvalidParam("invalid lookup concurrency({})", config.lookupConcurrency);
        }
        if (config.dataDirShardBytes > 5) {
            return Status::InvalidParam("invalid shard bytes({})", config.dataDirShardBytes);
        }
        for (const auto core : config.cpuAffinityCores) {
            if (core < 0 || core >= CPU_SETSIZE) {
                return Status::InvalidParam("invalid cpu core({})", core);
            }
        }
        if (config.posixGcEnable && config.posixCapacityGb > 0) {
            if (config.posixGcRecyclePercent <= 0 || config.posixGcRecyclePercent > 1.0) {
                return Status::InvalidParam("invalid gc recycle percent({})",
                                            config.posixGcRecyclePercent);
            }
            if (config.posixGcPreciseMode) {
                if (config.posixGcCandidateExtraPercent <= 0 ||
                    config.posixGcCandidateExtraPercent >= 1.0) {
                    return Status::InvalidParam("invalid gc candidate extra percent({})",
                                                config.posixGcCandidateExtraPercent);
                }
                if (config.posixGcRecyclePercent + config.posixGcCandidateExtraPercent > 1.0) {
                    return Status::InvalidParam(
                        "gc recycle percent({}) plus candidate extra percent({}) must not exceed "
                        "1.0",
                        config.posixGcRecyclePercent, config.posixGcCandidateExtraPercent);
                }
            }
            if (config.posixGcConcurrency == 0) {
                return Status::InvalidParam("invalid gc concurrency({})",
                                            config.posixGcConcurrency);
            }
            if (config.posixGcCheckIntervalSec == 0) {
                return Status::InvalidParam("invalid gc check interval({})",
                                            config.posixGcCheckIntervalSec);
            }
            if (config.posixGcTriggerThresholdRatio <= 0 ||
                config.posixGcTriggerThresholdRatio > 1.0) {
                return Status::InvalidParam("invalid gc trigger threshold ratio({})",
                                            config.posixGcTriggerThresholdRatio);
            }
            if (config.posixGcMaxRecycleCountPerShard == 0) {
                return Status::InvalidParam("invalid gc max recycle count per shard({})",
                                            config.posixGcMaxRecycleCountPerShard);
            }
            if (config.posixGcShardSampleRatio <= 0 || config.posixGcShardSampleRatio > 1.0) {
                return Status::InvalidParam("invalid gc shard sample ratio({})",
                                            config.posixGcShardSampleRatio);
            }
            constexpr size_t kMinGcTaskTimeoutMs = 1000;
            if (config.posixGcTaskTimeoutMs != 0 &&
                config.posixGcTaskTimeoutMs < kMinGcTaskTimeoutMs) {
                return Status::InvalidParam(
                    "invalid gc task timeout({}ms), use 0 to disable or at least {}ms",
                    config.posixGcTaskTimeoutMs, kMinGcTaskTimeoutMs);
            }
            if (config.posixGcCrossInstanceLock) {
                if (config.posixGcStaleThresholdSec <= config.posixGcHeartbeatIntervalSec) {
                    return Status::InvalidParam(
                        "gc stale threshold({}s) must exceed heartbeat interval({}s)",
                        config.posixGcStaleThresholdSec, config.posixGcHeartbeatIntervalSec);
                }
            }
        }
        if (config.writeInflightLimit < 0 || config.writeInflightLimit > 4096 ||
            (config.writeInflightLimit != 0 && config.ioEngine != "aio")) {
            return Status::InvalidParam("posix_write_inflight_limit must be 0..4096 and requires aio when enabled");
        }
        if (config.deviceId == -1) { return Status::OK(); }
        if (config.tensorSize == 0 || config.shardSize < config.tensorSize ||
            config.blockSize < config.shardSize || config.shardSize % config.tensorSize != 0 ||
            config.blockSize % config.shardSize != 0) {
            return Status::InvalidParam("invalid size({},{},{})", config.tensorSize,
                                        config.shardSize, config.blockSize);
        }
        if (config.ioEngine == "aio") {
            if (config.openConcurrency == 0 || config.commitConcurrency == 0) {
                return Status::InvalidParam("invalid aio concurrency({},{})",
                                            config.openConcurrency, config.commitConcurrency);
            }
        } else if (config.ioEngine == "psync") {
            if (config.dataTransConcurrency == 0) {
                return Status::InvalidParam("invalid psync concurrency({})",
                                            config.dataTransConcurrency);
            }
        } else {
            return Status::InvalidParam("invalid io engine({})", config.ioEngine);
        }
        return Status::OK();
    }
    void ShowConfig(const Config& config)
    {
        constexpr const char* ns = "PosixStore";
        std::string buildType = UCM_BUILD_TYPE;
        if (buildType.empty()) { buildType = "Release"; }
        UC_INFO("{}-{}({}).", ns, UCM_COMMIT_ID, buildType);
        UC_INFO("Set {}::StorageBackends to {}.", ns, config.storageBackends);
        UC_INFO("Set {}::DeviceId to {}.", ns, config.deviceId);
        UC_INFO("Set {}::TensorSize to {}.", ns, config.tensorSize);
        UC_INFO("Set {}::ShardSize to {}.", ns, config.shardSize);
        UC_INFO("Set {}::BlockSize to {}.", ns, config.blockSize);
        UC_INFO("Set {}::DiskBlockBytes to {}.", ns, config.DiskBlockBytes());
        UC_INFO("Set {}::PackedLayerBytes to {}.", ns, config.layerBytes);
        UC_INFO("Set {}::IoEngine to {}.", ns, config.ioEngine);
        UC_INFO("Set {}::IoDirect to {}.", ns, config.ioDirect);
        UC_INFO("Set {}::CpuAffinityCores to {}.", ns, config.cpuAffinityCores);
        UC_INFO("Set {}::DataTransConcurrency to {}.", ns, config.dataTransConcurrency);
        UC_INFO("Set {}::LookupConcurrency to {}.", ns, config.lookupConcurrency);
        UC_INFO("Set {}::OpenConcurrency to {}.", ns, config.openConcurrency);
        UC_INFO("Set {}::WriteInflightLimit to {}.", ns, config.writeInflightLimit);
        UC_INFO("Set {}::CommitConcurrency to {}.", ns, config.commitConcurrency);
        UC_INFO("Set {}::TimeoutMs to {}.", ns, config.timeoutMs);
        UC_INFO("Set {}::DataDirShardBytes to {}.", ns, config.dataDirShardBytes);
        if (config.posixGcEnable) {
            UC_INFO("Set {}::PosixGcHeartbeatIntervalSec to {}.", ns,
                    config.posixGcHeartbeatIntervalSec);
            UC_INFO("Set {}::PosixGcStaleThresholdSec to {}.", ns, config.posixGcStaleThresholdSec);
        }
        if (config.posixGcEnable && config.posixCapacityGb > 0) {
            UC_INFO("Set {}::PosixGcEnable to {}.", ns, config.posixGcEnable);
            UC_INFO("Set {}::PosixCapacityGb to {}.", ns, config.posixCapacityGb);
            UC_INFO("Set {}::PosixGcRecyclePercent to {}.", ns, config.posixGcRecyclePercent);
            UC_INFO("Set {}::PosixGcPreciseMode to {}.", ns, config.posixGcPreciseMode);
            if (config.posixGcPreciseMode) {
                UC_INFO("Set {}::PosixGcCandidateExtraPercent to {}.", ns,
                        config.posixGcCandidateExtraPercent);
            }
            UC_INFO("Set {}::PosixGcConcurrency to {}.", ns, config.posixGcConcurrency);
            UC_INFO("Set {}::PosixGcCheckIntervalSec to {}.", ns, config.posixGcCheckIntervalSec);
            UC_INFO("Set {}::PosixGcTriggerThresholdRatio to {}.", ns,
                    config.posixGcTriggerThresholdRatio);
            UC_INFO("Set {}::PosixGcMaxRecycleCountPerShard to {}.", ns,
                    config.posixGcMaxRecycleCountPerShard);
            UC_INFO("Set {}::PosixGcShardSampleRatio to {}.", ns, config.posixGcShardSampleRatio);
            UC_INFO("Set {}::PosixGcTaskTimeoutMs to {}.", ns, config.posixGcTaskTimeoutMs);
            UC_INFO("Set {}::PosixGcCrossInstanceLock to {}.", ns, config.posixGcCrossInstanceLock);
        }
    }
};

class EarlyPosixStore final : public PosixStore {
protected:
    bool EarlyLayoutEnabled() const override { return true; }
    Status Configure(const Detail::Dictionary& input, Config& config) override
    {
        config.acquireRemoveGuard = PosixReadLease::AcquireRemoveGuard;
        return ParsePackedLayout(input, config);
    }
    Status PrepareStorage(Config& config) override
    {
        for (const auto& backend : config.storageBackends) {
            if (backend.empty()) { return Status::InvalidParam("empty Early storage backend"); }
        }
        return PreparePackedNamespace(config);
    }

public:
    Expected<Detail::TaskHandle> Load(Detail::TaskDesc task) override
    {
        auto status = CheckPackedTask(task);
        if (status.Failure()) { return status; }
        return PosixStore::Load(std::move(task));
    }
    Expected<Detail::TaskHandle> Dump(Detail::TaskDesc task) override
    {
        auto status = CheckPackedTask(task);
        if (status.Failure()) { return status; }
        return PosixStore::Dump(std::move(task));
    }
    Expected<std::shared_ptr<ReadLease>> AcquireReadLease(
        const Detail::BlockId* blocks, size_t num) override
    {
        return PosixReadLease::Acquire(*GetLayout(), blocks, num);
    }
};

}  // namespace UC::PosixStore

extern "C" UC::StoreV1* MakePosixStore() { return new UC::PosixStore::PosixStore(); }
extern "C" UC::StoreV1* MakeEarlyPosixStore() { return new UC::PosixStore::EarlyPosixStore(); }
