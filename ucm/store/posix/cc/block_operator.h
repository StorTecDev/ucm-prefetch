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
#ifndef UNIFIEDCACHE_POSIX_STORE_CC_BLOCK_OPERATOR_H
#define UNIFIEDCACHE_POSIX_STORE_CC_BLOCK_OPERATOR_H

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <fcntl.h>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>
#include "logger/logger.h"
#include "space_layout.h"
#include "thread/cpu_affinity.h"
#include "type/types.h"

namespace UC::PosixStore {

#ifdef UCM_ENABLE_TEST_HOOKS
namespace TestHooks {
using OpenHook = std::function<int32_t(const std::string&, int32_t, mode_t)>;
inline std::mutex& OpenHookMutex()
{
    static std::mutex mutex;
    return mutex;
}
inline OpenHook& OpenHookSlot()
{
    static OpenHook hook;
    return hook;
}
inline void SetOpenHook(OpenHook hook)
{
    std::lock_guard<std::mutex> lock{OpenHookMutex()};
    OpenHookSlot() = std::move(hook);
}
inline void ClearOpenHook()
{
    std::lock_guard<std::mutex> lock{OpenHookMutex()};
    OpenHookSlot() = nullptr;
}
inline OpenHook GetOpenHook()
{
    std::lock_guard<std::mutex> lock{OpenHookMutex()};
    return OpenHookSlot();
}
}  // namespace TestHooks
#endif

class BlockOperator {
public:
    struct OpenResult {
        int32_t fd;
        int32_t error;
        // Held through physical I/O completion, or terminal open/submit failure.
        std::shared_ptr<void> writePermit{};
    };
    using OpenCallback = std::function<void(OpenResult)>;
    struct OpenTask {
        Detail::BlockId id;
        bool activated;
        int32_t flags;
        OpenCallback callback;
        uint64_t tag{0};
        size_t sourceIndex{0};
        bool layerReplannable{false};
        std::shared_ptr<Detail::LayerReadGroup> layerReadGroup;
        size_t readLayer{0};
        uint64_t queueOrder{0};
    };
    struct ReadReplacement {
        uint64_t tag{0};
        size_t sourceIndex{0};
        Detail::BlockId block{};
        std::vector<std::list<OpenTask>> layers;
        bool replaced{false};
    };
    struct CommitTask {
        Detail::BlockId id;
        bool success;
    };

    ~BlockOperator()
    {
        {
            std::lock_guard lock(gateTarget_->mutex);
            gateTarget_->owner = nullptr;
        }
        stop_ = true;
        {
            std::lock_guard<std::mutex> lock{openQueue_.mutex};
            openQueue_.cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> lock{commitQueue_.mutex};
            commitQueue_.cv.notify_all();
        }
        for (auto& worker : workers_) {
            if (worker.joinable()) { worker.join(); }
        }
    }
    void Setup(const SpaceLayout* layout, const size_t nOpenWorker, const size_t nCommitWorker,
               size_t writeInflightLimit = 0)
    {
        layout_ = layout;
        writeInflightLimit_ = writeInflightLimit;
        for (size_t i = 0; i < nOpenWorker; ++i) {
            workers_.push_back(std::thread{[this] { OpenWorkerLoop(); }});
        }
        for (size_t i = 0; i < nCommitWorker; ++i) {
            workers_.push_back(std::thread{[this] { CommitWorkerLoop(); }});
        }
    }
    void Submit(std::list<OpenTask>&& tasks)
    {
        std::list<OpenTask> rejected;
        {
            auto& q = openQueue_;
            std::lock_guard<std::mutex> lock{q.mutex};
            for (auto& task : tasks) { task.queueOrder = ++nextQueueOrder_; }
            if (!tasks.empty() && tasks.front().layerReadGroup) {
                PrepareLayerGate(tasks.front().layerReadGroup);
                StageLayerReads(tasks, rejected);
            }
            if (!tasks.empty() && tasks.front().layerReadGroup) {
                auto& target = writeInflightLimit_ == 0 ? q.queue : readQueue_;
                InsertLayerReads(target, tasks, target.end());
            } else if (writeInflightLimit_ == 0) {
                q.queue.splice(q.queue.end(), tasks);
            } else {
                while (!tasks.empty()) {
                    auto& target = tasks.front().activated ? q.queue : readQueue_;
                    target.splice(target.end(), tasks, tasks.begin());
                }
            }
            q.cv.notify_all();
        }
        RejectLayerReads(rejected);
    }
    void Submit(CommitTask&& task)
    {
        auto& q = commitQueue_;
        std::lock_guard<std::mutex> lock{q.mutex};
        q.queue.push_back(std::move(task));
        q.cv.notify_one();
    }
    Expected<size_t> ReplaceQueuedReads(std::vector<ReadReplacement>& replacements)
    {
        if (replacements.empty()) { return size_t{0}; }
        using Key = std::pair<uint64_t, size_t>;
        std::map<Key, ReadReplacement*> plans;
        size_t layerCount = 0;
        std::shared_ptr<Detail::LayerReadGroup> group;
        bool groupSet = false;
        for (auto& plan : replacements) {
            if (!plan.tag || plan.replaced || plan.layers.empty() ||
                (layerCount && layerCount != plan.layers.size()) ||
                !plans.emplace(Key{plan.tag, plan.sourceIndex}, &plan).second) {
                return Status::InvalidParam("invalid queued read replacement identity");
            }
            layerCount = plan.layers.size();
            size_t layerIndex = 0;
            for (const auto& layer : plan.layers) {
                if (layer.empty()) { return Status::InvalidParam("empty read replacement layer"); }
                for (const auto& item : layer) {
                    if (item.activated || (item.flags & O_ACCMODE) != O_RDONLY ||
                        (item.flags & (O_CREAT | O_TRUNC | O_APPEND)) ||
                        item.tag != plan.tag || item.id != plan.block ||
                        item.sourceIndex != plan.sourceIndex || item.layerReplannable ||
                        !item.callback ||
                        (item.layerReadGroup && item.readLayer != layerIndex) ||
                        (groupSet && item.layerReadGroup != group)) {
                        return Status::InvalidParam("invalid queued read replacement item");
                    }
                    group = item.layerReadGroup;
                    groupSet = true;
                }
                ++layerIndex;
            }
        }
        // Allocate before touching the queue. Once a range is claimed, list
        // splices cannot fail and no callback can observe both read plans.
        std::vector<std::list<OpenTask>> layers(layerCount);
        std::list<OpenTask> retired, rejected;
        size_t count = 0;
        {
            std::lock_guard<std::mutex> lock{openQueue_.mutex};
            PrepareLayerGate(group);
            for (auto* queue : {&openQueue_.queue, &readQueue_}) {
                auto predecessor = queue->end();
                bool found = false, atFront = false;
                for (auto it = queue->begin(); it != queue->end();) {
                    auto match = plans.find(Key{it->tag, it->sourceIndex});
                    if (match == plans.end() || match->second->replaced ||
                        !it->layerReplannable || it->activated ||
                        (it->flags & O_ACCMODE) != O_RDONLY ||
                        it->id != match->second->block) {
                        ++it;
                        continue;
                    }
                    if (!found) {
                        found = true;
                        atFront = it == queue->begin();
                        if (!atFront) { predecessor = std::prev(it); }
                    }
                    auto& plan = *match->second;
                    for (size_t layer = 0; layer < layerCount; ++layer) {
                        for (auto& task : plan.layers[layer]) { task.queueOrder = it->queueOrder; }
                        layers[layer].splice(layers[layer].end(), plan.layers[layer]);
                    }
                    plan.replaced = true;
                    ++count;
                    retired.splice(retired.end(), *queue, it++);
                }
                if (!found) { continue; }
                // The predecessor was not selected, so it remains a valid
                // anchor even when every following selected item was removed.
                const auto position = atFront ? queue->begin() : std::next(predecessor);
                std::list<OpenTask> incoming;
                for (auto& layer : layers) { incoming.splice(incoming.end(), layer); }
                StageLayerReads(incoming, rejected);
                InsertLayerReads(*queue, incoming, position);
            }
            if (count) { openQueue_.cv.notify_all(); }
        }
        RejectLayerReads(rejected);
        // Replacement callbacks inherit the original completion obligation.
        // Invoking an old callback here would either fail or complete it twice.
        return count;
    }

private:
    struct GateTarget {
        std::mutex mutex;
        BlockOperator* owner;
        explicit GateTarget(BlockOperator* value) : owner(value) {}
    };

    struct DeferredLayers {
        std::shared_ptr<Detail::LayerReadGroup> group;
        std::list<OpenTask> tasks;
    };

    static void RejectLayerReads(std::list<OpenTask>& tasks)
    {
        for (auto& task : tasks) {
            if (task.callback) { task.callback(OpenResult{-1, ECANCELED}); }
        }
    }

    void PrepareLayerGate(const std::shared_ptr<Detail::LayerReadGroup>& group)
    {
        if (!group || group->GetState() != Detail::LayerReadGroup::State::WAITING ||
            deferredLayers_.count(group.get())) { return; }
        // Allocate and subscribe before replacing any original descriptor.
        auto inserted = deferredLayers_.emplace(group.get(), DeferredLayers{group, {}}).first;
        try {
            std::weak_ptr<GateTarget> target = gateTarget_;
            const auto key = group.get();
            if (!group->Subscribe([target, key](bool cancelled) {
                    std::list<OpenTask> rejected;
                    if (auto live = target.lock()) {
                        std::lock_guard lock(live->mutex);
                        if (live->owner) { rejected = live->owner->ReleaseLayerGate(key, cancelled); }
                    }
                    RejectLayerReads(rejected);
                })) {
                deferredLayers_.erase(inserted);
            }
        } catch (...) {
            deferredLayers_.erase(inserted);
            throw;
        }
    }

    void StageLayerReads(std::list<OpenTask>& incoming, std::list<OpenTask>& rejected)
    {
        for (auto it = incoming.begin(); it != incoming.end();) {
            const auto& group = it->layerReadGroup;
            if (!group) { ++it; continue; }
            if (group->GetState() == Detail::LayerReadGroup::State::CANCELLED) {
                rejected.splice(rejected.end(), incoming, it++);
                continue;
            }
            auto held = deferredLayers_.find(group.get());
            if (it->readLayer && held != deferredLayers_.end()) {
                held->second.tasks.splice(held->second.tasks.end(), incoming, it++);
            } else { ++it; }
        }
    }

    std::list<OpenTask> ReleaseLayerGate(Detail::LayerReadGroup* key, bool cancelled)
    {
        std::list<OpenTask> rejected;
        std::lock_guard lock(openQueue_.mutex);
        auto held = deferredLayers_.find(key);
        if (held == deferredLayers_.end()) { return rejected; }
        if (cancelled) { rejected.splice(rejected.end(), held->second.tasks); }
        else {
            // Waiting for the first layer must not forfeit already-admitted
            // work's place behind older reads and ahead of later arrivals.
            auto& target = writeInflightLimit_ == 0 ? openQueue_.queue : readQueue_;
            held->second.tasks.sort([](const auto& left, const auto& right) {
                return left.readLayer < right.readLayer;
            });
            auto position = target.end();
            if (!held->second.tasks.empty()) {
                const auto oldest = std::min_element(
                    held->second.tasks.begin(), held->second.tasks.end(),
                    [](const auto& left, const auto& right) { return left.queueOrder < right.queueOrder; });
                // Other groups may already be layer-merged, so queue order is
                // not globally sorted by admission. Respect the last older node.
                const auto predecessor = std::find_if(target.rbegin(), target.rend(), [&](const auto& task) {
                    // Another candidate's first layer may hold the same model
                    // batch. Restoring future layers must not move that wait back.
                    const bool pendingFirstLayer = task.readLayer == 0 && task.layerReadGroup &&
                        task.layerReadGroup.get() != key &&
                        task.layerReadGroup->GetState() == Detail::LayerReadGroup::State::WAITING;
                    return task.queueOrder <= oldest->queueOrder || pendingFirstLayer;
                });
                position = predecessor.base();
            }
            InsertLayerReads(target, held->second.tasks, position);
        }
        deferredLayers_.erase(held);
        openQueue_.cv.notify_all();
        return rejected;
    }

    static void InsertLayerReads(std::list<OpenTask>& queue, std::list<OpenTask>& incoming,
                                 std::list<OpenTask>::iterator fallback)
    {
        if (incoming.empty()) { return; }
        const auto group = incoming.front().layerReadGroup;
        if (!group) {
            queue.splice(fallback, incoming);
            return;
        }
        // The producer supplies one group's layer-ordered descriptors. Merge in
        // O(queued + incoming), retaining existing nodes and unrelated FIFO order.
        // Keeping this identity across reservations lets a newly submitted first
        // layer overtake this attempt's queued later layers without extra I/O.
        auto remainder = fallback;
        bool pastFallback = false;
        for (auto it = queue.begin(); it != queue.end() && !incoming.empty(); ++it) {
            if (it == fallback) { pastFallback = true; }
            if (it->layerReadGroup != group) { continue; }
            if (pastFallback) { remainder = std::next(it); }
            auto end = incoming.begin();
            while (end != incoming.end() && end->readLayer < it->readLayer) { ++end; }
            queue.splice(it, incoming, incoming.begin(), end);
        }
        queue.splice(remainder, incoming);
    }

public:
    void CancelQueued(uint64_t tag)
    {
        std::list<OpenTask> purged;
        {
            std::lock_guard<std::mutex> lock{openQueue_.mutex};
            for (auto* queue : {&openQueue_.queue, &readQueue_}) {
                for (auto it = queue->begin(); it != queue->end();) {
                    if (it->tag == tag) {
                        purged.splice(purged.end(), *queue, it++);
                    } else {
                        ++it;
                    }
                }
            }
            for (auto& [group, held] : deferredLayers_) {
                auto& tasks = held.tasks;
                for (auto it = tasks.begin(); it != tasks.end();) {
                    if (it->tag == tag) { purged.splice(purged.end(), tasks, it++); }
                    else { ++it; }
                }
            }
        }
        if (!purged.empty()) {
            UC_WARN("AIO task({}) cancelled {} queued open task(s).", tag, purged.size());
        }
        for (auto& task : purged) {
            if (task.callback) { task.callback(OpenResult{-1, ECANCELED}); }
        }
    }

private:
    void OpenWorkerLoop()
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_posix_open");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set UCM posix open worker name.", nameStatus);
        }
        constexpr const auto mode = S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH;
        for (;;) {
            OpenTask task;
            std::shared_ptr<void> writePermit;
            {
                std::unique_lock<std::mutex> lock{openQueue_.mutex};
                auto writeEligible = [this] {
                    return !openQueue_.queue.empty() &&
                        (writeInflightLimit_ == 0 || writesInFlight_ < writeInflightLimit_);
                };
                openQueue_.cv.wait(lock, [&] {
                    return stop_ || !readQueue_.empty() || writeEligible();
                });
                if (stop_) { break; }
                // Read preference with bounded service fairness: an eligible
                // write is selected after at most 16 read dequeues. Blocked
                // writes never occupy open workers needed to submit reads.
                const bool useRead = !readQueue_.empty() &&
                    (!writeEligible() || readsSinceWrite_ < 16);
                auto& queue = useRead ? readQueue_ : openQueue_.queue;
                task = std::move(queue.front());
                queue.pop_front();
                if (useRead) {
                    if (readsSinceWrite_ < 16) { ++readsSinceWrite_; }
                } else {
                    readsSinceWrite_ = 0;
                    if (writeInflightLimit_ != 0) {
                        ++writesInFlight_;
                        writePermit = std::shared_ptr<void>(this, [this](void*) {
                            std::lock_guard<std::mutex> guard{openQueue_.mutex};
                            --writesInFlight_;
                            openQueue_.cv.notify_all();
                        });
                    }
                }
            }
            const auto path = layout_->DataFilePath(task.id, task.activated);
#ifdef UCM_ENABLE_TEST_HOOKS
            auto hook = TestHooks::GetOpenHook();
            auto fd = hook ? hook(path, task.flags, mode) : ::open(path.c_str(), task.flags, mode);
#else
            auto fd = ::open(path.c_str(), task.flags, mode);
#endif
            auto err = (fd < 0) ? errno : 0;
            if (task.callback) { task.callback(OpenResult{fd, err, std::move(writePermit)}); }
        }
    }
    void CommitWorkerLoop()
    {
        auto nameStatus = CpuAffinity::SetCurrentThreadName("ucm_posix_cmit");
        if (nameStatus.Failure()) {
            UC_WARN("Failed({}) to set UCM posix commit worker name.", nameStatus);
        }
        for (;;) {
            CommitTask task;
            {
                std::unique_lock<std::mutex> lock{commitQueue_.mutex};
                commitQueue_.cv.wait(lock, [this] { return stop_ || !commitQueue_.queue.empty(); });
                if (stop_) { break; }
                if (commitQueue_.queue.empty()) { continue; }
                task = std::move(commitQueue_.queue.front());
                commitQueue_.queue.pop_front();
            }
            layout_->CommitFile(task.id, task.success);
        }
    }

    template <class T>
    struct TaskQueue {
        std::list<T> queue;
        std::mutex mutex;
        std::condition_variable cv;
    };

    std::atomic_bool stop_{false};
    const SpaceLayout* layout_;
    std::list<std::thread> workers_;
    TaskQueue<OpenTask> openQueue_;
    // Protected by openQueue_.mutex; legacy FIFO remains unchanged when disabled.
    std::list<OpenTask> readQueue_;
    std::shared_ptr<GateTarget> gateTarget_ = std::make_shared<GateTarget>(this);
    std::map<Detail::LayerReadGroup*, DeferredLayers> deferredLayers_;
    uint64_t nextQueueOrder_{0};  // Protected by openQueue_.mutex.
    size_t writeInflightLimit_{0};
    size_t writesInFlight_{0};
    size_t readsSinceWrite_{0};
    TaskQueue<CommitTask> commitQueue_;
};

}  // namespace UC::PosixStore

#endif
