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
#ifndef UNIFIEDCACHE_POSIX_STORE_CC_IO_ENGINE_AIO_H
#define UNIFIEDCACHE_POSIX_STORE_CC_IO_ENGINE_AIO_H

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "aio_impl.h"
#include "block_operator.h"
#include "logger/logger.h"
#include "metrics_api.h"
#include "template/task_wrapper.h"
#include "trans_task.h"
#include "type/layer_read_progress.h"

namespace UC::PosixStore {

class IoEngineAio : public Detail::TaskWrapper<TransTask, Detail::TaskHandle> {
    static constexpr size_t kWatchdogGraceMs = 2000;
    struct Inflight {
        TaskPtr t;
        WaiterPtr w;
        double deadlineTp{0};
        size_t shardCount{0};
        bool aborted{false};
    };
    struct ReadSlice {
        std::shared_ptr<Detail::LayerReadProgress> progress;
        size_t block{0}, layer{0};
    };
    Config ioConfig_;
    size_t nShardPerBlock_;
    const SpaceLayout* layout_;
    std::mutex regMutex_;
    std::unordered_map<Detail::TaskHandle, Inflight> registry_;
    BlockOperator blockOperator_;
    AioImpl aio_;
    std::mutex replanMutex_;

public:
    ~IoEngineAio()
    {
        // Open workers and the completion engine must outlive every callback.
        // Cancellation failure is not permission to release an I/O buffer.
        for (;;) {
            std::vector<std::pair<Detail::TaskHandle, WaiterPtr>> pending;
            {
                std::lock_guard<std::mutex> lock(regMutex_);
                for (auto& [id, task] : registry_) { pending.emplace_back(id, task.w); }
            }
            if (pending.empty()) { break; }
            for (auto& [id, waiter] : pending) {
                ForceComplete(id, waiter);
                while (!waiter->WaitForDuration(2000)) {
                    UC_ERROR("AIO shutdown awaiting physical completion of task({}).", id);
                }
            }
            // Done publishes zero before invoking the registry epilog.
            std::this_thread::yield();
        }
    }
    Status Setup(const Config& config, const SpaceLayout* layout)
    {
        timeoutMs_ = config.timeoutMs;
        ioConfig_ = config;
        nShardPerBlock_ = config.blockSize / config.shardSize;
        layout_ = layout;
        blockOperator_.Setup(layout, config.openConcurrency, config.commitConcurrency,
                             static_cast<size_t>(config.writeInflightLimit));
        aio_.SetSweepFn([this] { SweepDeadlines(); });
        UC_INFO(
            "AIO engine setup: timeoutMs={}, watchdogGraceMs={}, "
            "openConcurrency={}, commitConcurrency={}.",
            timeoutMs_, kWatchdogGraceMs, config.openConcurrency, config.commitConcurrency);
        return aio_.Setup(timeoutMs_);
    }

    Expected<std::vector<Detail::QueuedLayerRead>> ReplanQueuedReads(
        const std::vector<Detail::TaskHandle>& handles,
        std::shared_ptr<Detail::LayerReadGroup> group = {})
    {
        std::lock_guard replanLock(replanMutex_);
        const auto layers = ioConfig_.layerBytes.empty() ? nShardPerBlock_ : ioConfig_.layerBytes.size();
        std::vector<Detail::QueuedLayerRead> result;
        if (layers <= 1 || handles.empty()) { return result; }
        std::vector<BlockOperator::ReadReplacement> plans;
        struct Mapping { size_t result, block; };
        std::vector<Mapping> mappings;
        std::unordered_set<Detail::TaskHandle> unique;
        for (auto handle : handles) {
            if (!unique.insert(handle).second) { continue; }
            TaskPtr task;
            WaiterPtr parent;
            {
                std::lock_guard lock(regMutex_);
                auto it = registry_.find(handle);
                if (it == registry_.end() || it->second.aborted) { continue; }
                task = it->second.t;
                parent = it->second.w;
            }
            if (task->type != TransTask::Type::LOAD || !task->desc.fullBlockRead) { continue; }
            const auto& whole = task->desc.wholeReadProgress;
            if (group && group->Enabled() && (!whole || whole->Blocks() != task->desc.size())) {
                return Status::InvalidParam("gated replan lacks whole-block completion proof");
            }
            auto progress = std::make_shared<Detail::LayerReadProgress>(task->desc.size(), layers, whole);
            const auto resultIndex = result.size();
            result.push_back({handle, progress});
            for (size_t block = 0; block < task->desc.size(); ++block) {
                const auto& source = task->desc[block];
                if (source.index || source.addrs.size() != 1 || !source.addrs.front()) { continue; }
                BlockOperator::ReadReplacement plan;
                plan.tag = handle;
                plan.sourceIndex = block;
                plan.block = source.owner;
                plan.layers.resize(layers);
                auto child = std::make_shared<Latch>();
                child->Set(layers);
                // The parent's one-block credit is returned only after every
                // replacement physically terminates, including cancellation.
                child->SetEpilog([parent] { parent->Done(); });
                for (size_t layer = 0; layer < layers; ++layer) {
                    Detail::Shard shard{source.owner, layer,
                        {static_cast<std::byte*>(source.addrs.front()) + ioConfig_.LayerOffset(layer)}};
                    BlockOperator::OpenTask item;
                    item.id = source.owner;
                    item.activated = false;
                    item.flags = O_RDONLY | O_DIRECT;
                    item.tag = handle;
                    item.sourceIndex = block;
                    item.layerReadGroup = group;
                    item.readLayer = layer;
                    item.callback = [this, task, child, shard = std::move(shard),
                                     slice = ReadSlice{progress, block, layer}](auto opened) {
                        OnOpenCallback<false>(task, child, shard, opened, slice);
                    };
                    plan.layers[layer].push_back(std::move(item));
                }
                plans.push_back(std::move(plan));
                mappings.push_back({resultIndex, block});
            }
        }
        // All allocations precede the ownership transfer. A worker which has
        // already dequeued its descriptor remains the sole producer of it.
        auto replaced = blockOperator_.ReplaceQueuedReads(plans);
        if (!replaced) { return replaced.Error(); }
        for (size_t i = 0; i < plans.size(); ++i) {
            result[mappings[i].result].progress->claimed[mappings[i].block] = plans[i].replaced;
        }
        result.erase(std::remove_if(result.begin(), result.end(), [](const auto& item) {
            return std::none_of(item.progress->claimed.begin(), item.progress->claimed.end(),
                                [](bool value) { return value; });
        }), result.end());
        return result;
    }

private:
    bool IsAio() const override { return true; }
    Status FailureStatus(const TaskPtr& task) const override { return task->FailureStatus(); }
    template <bool dump>
    static void UpdateWaitMetrics(double wait)
    {
        static UC::Metrics::CachedMetric dumpQueueDuration{"posix_dump_queue_wait_duration_ms"};
        static UC::Metrics::CachedMetric loadQueueDuration{"posix_load_queue_wait_duration_ms"};
        UC::Metrics::UpdateStats(dump ? dumpQueueDuration : loadQueueDuration, wait * 1e3);
    }
    static void IncrementAioTimeoutMetric()
    {
        static UC::Metrics::CachedMetric timeoutTotal{"posix_aio_timeout_total"};
        UC::Metrics::UpdateStats(timeoutTotal, 1.0);
    }
    static void IncrementOpenErrorMetric()
    {
        static UC::Metrics::CachedMetric openErrors{"posix_open_errors_total"};
        UC::Metrics::UpdateStats(openErrors, 1.0);
    }
    static void IncrementIoErrorMetric()
    {
        static UC::Metrics::CachedMetric ioErrors{"posix_io_errors_total"};
        UC::Metrics::UpdateStats(ioErrors, 1.0);
    }
    void CommitBlock(Detail::BlockId id, bool success)
    {
        blockOperator_.Submit(BlockOperator::CommitTask{std::move(id), success});
    }
    static void RetireRead(const TaskPtr& task, size_t bytes)
    {
        if (task->desc.readProgress) {
            task->desc.readProgress->retiredBytes.fetch_add(bytes, std::memory_order_relaxed);
        }
    }
    template <bool dump>
    void OnIoCallback(const TaskPtr& task, WaiterPtr w, int32_t fd, bool last,
                      const Detail::BlockId& id, size_t expectedBytes, const AioImpl::Result& result,
                      const ReadSlice& slice, bool fullBlockRead)
    {
        const auto tid = task->id;
        const auto shortIo = result.error == 0 && result.nBytes != static_cast<ssize_t>(expectedBytes);
        if (result.error != 0 || shortIo) {
            UC_ERROR("Failed(error={}, bytes={}/{}) to do io on block({}).", result.error,
                     result.nBytes, expectedBytes, id);
            if (result.error != ECANCELED) { IncrementIoErrorMetric(); }
            task->Fail(!dump && shortIo ? Status::NotFound() : Status::Error());
            failureSet_.Insert(tid);
        }
        if constexpr (!dump) {
            if (result.error == 0 && !shortIo) {
                static UC::Metrics::CachedMetric readOps{"posix_load_read_ops_total"};
                static UC::Metrics::CachedMetric readBytes{"posix_load_read_bytes_total"};
                static UC::Metrics::CachedMetric fullOps{"posix_load_full_block_ops_total"};
                UC::Metrics::UpdateStats(readOps, 1.0);
                UC::Metrics::UpdateStats(readBytes, static_cast<double>(expectedBytes));
                if (fullBlockRead) { UC::Metrics::UpdateStats(fullOps, 1.0); }
                if (slice.progress) { slice.progress->Complete(slice.block, slice.layer); }
                else if (fullBlockRead && task->desc.wholeReadProgress) {
                    task->desc.wholeReadProgress->Complete(slice.block);
                }
            }
        }
        if constexpr (dump) {
            if (result.error == 0 && !shortIo) {
                static UC::Metrics::CachedMetric writeOps{"posix_dump_write_ops_total"};
                static UC::Metrics::CachedMetric writeBytes{"posix_dump_write_bytes_total"};
                static UC::Metrics::CachedMetric fullOps{"posix_dump_full_block_ops_total"};
                UC::Metrics::UpdateStats(writeOps, 1.0);
                UC::Metrics::UpdateStats(writeBytes, static_cast<double>(expectedBytes));
                if (task->desc.fullBlockWrite) { UC::Metrics::UpdateStats(fullOps, 1.0); }
            }
        }
        ::close(fd);
        if constexpr (dump) {
            if (last) { CommitBlock(id, !failureSet_.Contains(tid)); }
        }
        if constexpr (!dump) { RetireRead(task, expectedBytes); }
        w->Done();
    }
    template <bool dump>
    void OnOpenCallback(const TaskPtr& task, WaiterPtr w, const Detail::Shard& shard,
                        const BlockOperator::OpenResult& result, const ReadSlice& slice)
    {
        const bool fullBlockRead = task->desc.fullBlockRead && !slice.progress;
        const auto tid = task->id;
        const auto last = !task->desc.deferWriteCommit &&
            (task->desc.fullBlockWrite || shard.index + 1 == nShardPerBlock_);
        const auto& id = shard.owner;
        const auto readBytes = fullBlockRead ? ioConfig_.DiskBlockBytes()
                                                       : ioConfig_.LayerBytes(shard.index);
        auto handleFailure = [this, task, tid, w, last, id, readBytes](int32_t fd, Status status) {
            task->Fail(status);
            failureSet_.Insert(tid);
            if (fd >= 0) { ::close(fd); }
            if constexpr (dump) {
                if (last) { CommitBlock(id, false); }
            }
            if constexpr (!dump) { RetireRead(task, readBytes); }
            w->Done();
        };
        if (result.error != 0) {
            UC_ERROR("Failed({}) to do open on block({}).", result.error, shard.owner);
            if (result.error != ECANCELED) { IncrementOpenErrorMetric(); }
            auto status = !dump && result.error == ENOENT ? Status::NotFound() : Status::Error();
            handleFailure(result.fd, status);
            return;
        }
        if (failureSet_.Contains(tid)) {
            if (result.fd >= 0) { ::close(result.fd); }
            if constexpr (dump) {
                if (last) { CommitBlock(id, false); }
            }
            if constexpr (!dump) { RetireRead(task, readBytes); }
            w->Done();
            return;
        }
        AioImpl::Io io;
        io.fd = result.fd;
        io.offset = ioConfig_.LayerOffset(shard.index);
        io.length = ioConfig_.LayerBytes(shard.index);
        io.buffer = shard.addrs.front();
        if constexpr (dump) {
            if (task->desc.fullBlockWrite) {
                io.offset = 0;
                io.length = ioConfig_.DiskBlockBytes();
            }
        }
        io.tag = tid;
        std::shared_ptr<void> discarded;
        if constexpr (!dump) {
            if (fullBlockRead) {
                io.length = ioConfig_.DiskBlockBytes();
                // A single destination is one physical L1 block: submit PREAD.
                // Multiple destinations retain the existing scattered PREADV path.
                if (shard.addrs.size() != 1 || !shard.addrs.front()) {
                    const auto missing = std::count(shard.addrs.begin(), shard.addrs.end(), nullptr);
                    if (missing) {
                        // Cached slices may be in use by H2D or a concurrent writer.
                        // Read their file ranges into private scratch, never live L1.
                        void* scratch = nullptr;
                        if (posix_memalign(&scratch, 4096, missing * ioConfig_.shardSize) != 0) {
                            handleFailure(result.fd, Status::OutOfMemory());
                            return;
                        }
                        discarded = std::shared_ptr<void>(scratch, std::free);
                    }
                    auto* scratch = static_cast<std::byte*>(discarded.get());
                    for (size_t index = 0; index < shard.addrs.size(); ++index) {
                        auto* address = shard.addrs[index];
                        const auto bytes = ioConfig_.LayerBytes(index);
                        io.vectors.push_back({address ? address : scratch, bytes});
                        if (!address) { scratch += bytes; }
                    }
                }
            }
        }
        const auto expectedBytes = io.length;
        io.callback = [this, task, w, fd = result.fd, last, id, expectedBytes,
                       discarded, writePermit = result.writePermit, slice, fullBlockRead](AioImpl::Result ioResult) {
            OnIoCallback<dump>(task, w, fd, last, id, expectedBytes, ioResult, slice, fullBlockRead);
        };
        auto status = dump ? aio_.WriteAsync(std::move(io)) : aio_.ReadAsync(std::move(io));
        if (status.Failure()) {
            if (status == Status::Timeout()) {
                IncrementAioTimeoutMetric();
            } else {
                IncrementIoErrorMetric();
            }
            handleFailure(result.fd, status);
        }
    }
    template <bool dump>
    void Dispatch(TaskPtr t, WaiterPtr w)
    {
        const auto flags = O_DIRECT | (dump ? (O_CREAT | O_WRONLY) : O_RDONLY);
        const auto number = t->desc.size();
        w->Set(number);
        std::list<BlockOperator::OpenTask> tasks;
        for (size_t i = 0; i < number; ++i) {
            BlockOperator::OpenTask task;
            const auto& shard = t->desc[i];
            task.id = shard.owner;
            task.activated = dump;
            task.flags = flags;
            task.tag = t->id;
            task.sourceIndex = i;
            if constexpr (!dump) {
                task.layerReadGroup = t->desc.layerReadGroup;
                task.readLayer = shard.index;
            }
            task.layerReplannable = !dump && t->desc.fullBlockRead && shard.index == 0 &&
                shard.addrs.size() == 1 && shard.addrs.front();
            task.callback = [this, t, w, i](BlockOperator::OpenResult result) {
                OnOpenCallback<dump>(t, w, t->desc[i], result, ReadSlice{nullptr, i, 0});
            };
            tasks.push_back(std::move(task));
        }
        blockOperator_.Submit(std::move(tasks));
    }
    void Dispatch(TaskPtr t, WaiterPtr w) override
    {
        const auto id = t->id;
        const auto& brief = t->desc.brief;
        const auto num = t->desc.size();
        size_t size = 0;
        for (const auto& shard : t->desc) {
            size += t->desc.fullBlockRead || t->desc.fullBlockWrite
                ? ioConfig_.DiskBlockBytes() : ioConfig_.LayerBytes(shard.index);
        }
        const auto tp = w->startTp;
        const auto isDump = (t->type == TransTask::Type::DUMP);
        UC_DEBUG("Posix task({},{},{},{}) dispatching.", id, brief, num, size);
        const auto wait = NowTime::Now() - tp;
        w->SetEpilog([this, id, brief = std::move(brief), num, size, tp, isDump] {
            auto cost = NowTime::Now() - tp;
            auto costMs = cost * 1e3;
            auto bwGbps = cost > 0 ? static_cast<double>(size) / cost / 1e9 : 0.0;
            UC_DEBUG("Posix task({},{},{},{}) finished, cost {:.3f}ms.", id, brief, num, size,
                     costMs);
            static UC::Metrics::CachedMetric loadDuration{"posix_load_task_duration_ms"};
            static UC::Metrics::CachedMetric dumpDuration{"posix_dump_task_duration_ms"};
            static UC::Metrics::CachedMetric loadBandwidth{"posix_s2h_bandwidth_gbps"};
            static UC::Metrics::CachedMetric dumpBandwidth{"posix_h2s_bandwidth_gbps"};
            static UC::Metrics::CachedMetric loadBytes{"posix_s2h_bytes_total"};
            static UC::Metrics::CachedMetric dumpBytes{"posix_h2s_bytes_total"};
            UC::Metrics::UpdateStats(isDump ? dumpDuration : loadDuration, costMs);
            UC::Metrics::UpdateStats(isDump ? dumpBandwidth : loadBandwidth, bwGbps);
            UC::Metrics::UpdateStats(isDump ? dumpBytes : loadBytes, static_cast<double>(size));
            std::lock_guard<std::mutex> lk(regMutex_);
            registry_.erase(id);
        });
        {
            std::lock_guard<std::mutex> lk(regMutex_);
            auto deadline = timeoutMs_ > 0
                                ? NowTime::Now() + (timeoutMs_ + kWatchdogGraceMs) / 1000.0
                                : std::numeric_limits<double>::max();
            registry_[id] = Inflight{t, w, deadline, num, false};
        }
        if (timeoutMs_ > 0) {
            UC_DEBUG("AIO task({}) registered: type={}, shardCount={}, deadlineMs={}.", id,
                     isDump ? "dump" : "load", num, timeoutMs_ + kWatchdogGraceMs);
        } else {
            UC_DEBUG("AIO task({}) registered: type={}, shardCount={}, deadline=disabled.", id,
                     isDump ? "dump" : "load", num);
        }
        if (isDump) {
            UpdateWaitMetrics<true>(wait);
            Dispatch<true>(t, w);
        } else {
            UpdateWaitMetrics<false>(wait);
            Dispatch<false>(t, w);
        }
    }
    void SweepDeadlines()
    {
        auto now = NowTime::Now();
        std::vector<std::tuple<Detail::TaskHandle, WaiterPtr, size_t>> due;
        {
            std::lock_guard<std::mutex> lk(regMutex_);
            for (auto& [id, inf] : registry_) {
                if (!inf.aborted && now >= inf.deadlineTp) {
                    inf.aborted = true;
                    due.emplace_back(id, inf.w, inf.shardCount);
                }
            }
        }
        for (auto& [id, w, shardCount] : due) {
            auto stuckMs = (now - w->startTp) * 1e3;
            auto pending = w->Pending();
            IncrementAioTimeoutMetric();
            UC_ERROR(
                "AIO task({}) timed out after {:.1f}ms; cancelling; awaiting physical completion ({} of {} "
                "shard(s) outstanding).",
                id, stuckMs, pending, shardCount);
            ForceComplete(id, w);
        }
    }
    void Cancel(TaskPtr t) override
    {
        WaiterPtr w;
        {
            std::lock_guard<std::mutex> lk(regMutex_);
            auto it = registry_.find(t->id);
            if (it == registry_.end()) { return; }
            if (it->second.aborted) { return; }
            it->second.aborted = true;
            w = it->second.w;
        }
        UC_ERROR("AIO task({}) cancelled on wait timeout; awaiting physical completion.", t->id);
        IncrementAioTimeoutMetric();
        ForceComplete(t->id, w);
    }
    void ForceComplete(Detail::TaskHandle id, const WaiterPtr& w)
    {
        auto pending = w ? w->Pending() : 0;
        UC_WARN("AIO task({}) requesting cancellation; outstanding callbacks={}.", id, pending);
        failureSet_.Insert(id);
        aio_.CancelTask(id);
        blockOperator_.CancelQueued(id);
        // Only an open failure, io_cancel success, or a kernel completion event
        // may decrement the waiter. An uncancellable operation still uses its
        // buffer, even when the request's deadline has expired.
    }
};

}  // namespace UC::PosixStore

#endif
