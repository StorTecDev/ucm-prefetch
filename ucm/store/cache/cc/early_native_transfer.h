#ifndef UCM_EARLY_NATIVE_TRANSFER_H
#define UCM_EARLY_NATIVE_TRANSFER_H
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <unordered_set>
#include "early_read_completion.h"
#include "trans_manager.h"

namespace UC::CacheStore {
struct EarlyNativeTask {
    TransTask task;
    const Detail::TaskHandle id;
    // The task's original pins protect both queued I/O and uncertain completion.
    // Aliases share this lifetime without reacquiring each shared node lock.
    std::shared_ptr<std::vector<TransBuffer::Handle>> guards;
    std::vector<size_t> owners, followers;
    size_t cursor{0};
    std::vector<size_t> mixedPending;
    std::deque<Detail::TaskHandle> mixedCopies;
    struct Read { Detail::TaskHandle id; std::vector<size_t> indices; };
    std::deque<Read> reads;
    std::shared_ptr<ReadLease> lease;
    bool submitted{false}, quarantined{false};
    Status status{Status::OK()};
    explicit EarlyNativeTask(TransTask prepared)
        : task(std::move(prepared)), id(task.id),
          guards(std::make_shared<std::vector<TransBuffer::Handle>>(
              std::make_move_iterator(task.loadHandles.begin()),
              std::make_move_iterator(task.loadHandles.end())))
    {
        for (size_t i = 0; i < guards->size(); ++i) {
            task.loadHandles[i] = (*guards)[i].WithLifetime(guards);
        }
        if (task.desc.mixedLayerLoad) {
            if (task.type != TransTask::Type::LOAD || guards->size() != task.desc.size()) {
                Fail(Status::InvalidParam("mixed loads require complete protected handles"));
                return;
            }
            for (size_t i = 0; i < guards->size(); ++i) {
                const auto& pin = (*guards)[i];
                if (!pin || (pin.Owner() && !pin.Ready())) {
                    Fail(Status::InvalidParam("mixed consumers cannot own unfinished reads"));
                    return;
                }
                mixedPending.push_back(i);
            }
            return;
        }
        if (task.type == TransTask::Type::LOAD) {
            for (size_t i = 0; i < guards->size(); ++i) {
                if (!(*guards)[i].Ready()) {
                    ((*guards)[i].Owner() ? owners : followers).push_back(i);
                }
            }
        }
    }
    void Fail(Status error) { if (status.Success()) { status = std::move(error); } }
};

// Owns no buffer, queue, or shared identity. Prepares only the handles acquired
// by EarlyCacheStore, then delegates the original complete task to TransManager.
class EarlyNativeTransfer final : public Detail::TaskWrapper<EarlyNativeTask, Detail::TaskHandle> {
    StoreV1& backend_;
    TransManager& native_;
    const size_t shardBytes_;
    const bool fullBlockLoad_;
    std::mutex pendingMutex_;
    std::mutex nativeSubmitMutex_;
    std::condition_variable wake_;
    std::shared_ptr<NativeCompletionEvent> completion_ = std::make_shared<NativeCompletionEvent>();
    std::deque<TaskPair> pending_;
    std::vector<TaskPtr> quarantined_;
    bool stopping_{false};
    size_t inflight_{0};
    std::thread thread_;

    void Dispatch(TaskPtr task, WaiterPtr waiter) override
    {
        waiter->Set(1);
        if (!task->task.desc.mixedLayerLoad && fullBlockLoad_ && task->task.type == TransTask::Type::LOAD) {
            // LoadQueue expands cold layers into complete L1 blocks. Retain the
            // L2 lease until that queue and its per-layer H2D work have drained.
            if (!task->owners.empty()) {
                std::vector<Detail::BlockId> blocks;
                for (auto i : task->owners) { blocks.push_back(task->task.desc[i].owner); }
                auto lease = backend_.AcquireReadLease(blocks.data(), blocks.size());
                if (!lease) { task->Fail(lease.Error()); }
                else { task->lease = std::move(lease.Value()); }
            }
            task->owners.clear();
            task->followers.clear();
        }
        // A mixed generation can be fully READY by a later layer. Its retained
        // pins provide the same direct-submit protection as an ordinary load;
        // a preparation-thread hop and child receipt add no readiness guarantee.
        if (task->status.Success() && task->owners.empty() && task->followers.empty() &&
            (!task->task.desc.mixedLayerLoad ||
             (!task->guards->empty() && std::all_of(task->guards->begin(), task->guards->end(),
                 [](const auto& pin) { return pin.Ready(); })))) {
            SubmitNative(*task);
        }
        {
            std::lock_guard lock(pendingMutex_);
            pending_.emplace_back(std::move(task), std::move(waiter));
        }
        wake_.notify_one();
        completion_->Notify();
    }
    void Cancel(TaskPtr) override
    {
        wake_.notify_one();
        completion_->Notify(); // failureSet_ stops new reads
    }
    Status FailureStatus(const TaskPtr& task) const override { return task->status; }

    void SubmitNative(EarlyNativeTask& t)
    {
        // Native load/dump ingress is SPSC. The READY caller and preparation
        // thread share its producer; serialize only the nonblocking enqueue,
        // never SSD completion or H2D/D2H execution.
        std::lock_guard producer(nativeSubmitMutex_);
        if (t.task.type == TransTask::Type::LOAD) { t.task.completion = completion_; }
        auto submitted = native_.Submit(std::move(t.task));
        if (!submitted) { t.Fail(submitted.Error()); }
        else { t.submitted = true; }
    }

    bool AdvanceMixed(EarlyNativeTask& t, bool stopping)
    {
        if (stopping || failureSet_.Contains(t.id)) { t.Fail(Status::Timeout()); }
        for (auto it = t.mixedCopies.begin(); it != t.mixedCopies.end();) {
            auto check = native_.Check(*it);
            if (!check) {
                t.Fail(check.Error());
                t.quarantined = true;
                return true;
            }
            if (!check.Value()) { ++it; continue; }
            const auto status = native_.Wait(*it);
            if (status.Failure()) {
                t.Fail(status);
                t.quarantined = true;
            }
            it = t.mixedCopies.erase(it);
        }
        if (t.status.Failure()) { return t.mixedCopies.empty(); }
        Detail::TaskDesc ready;
        std::vector<size_t> indices;
        for (auto index : t.mixedPending) {
            const auto& pin = (*t.guards)[index];
            const auto state = pin.GetState();
            if (state == TransBuffer::State::FAILED) {
                t.Fail(pin.FailureStatus());
                break;
            }
            if (state != TransBuffer::State::READY) { continue; }
            ready.push_back(t.task.desc[index]);
            indices.push_back(index);
        }
        if (t.status.Failure()) { return t.mixedCopies.empty(); }
        if (!ready.empty()) {
            ready.brief = "EarlyMixedConsumer";
            TransTask child{TransTask::Type::LOAD, std::move(ready)};
            child.completion = completion_;
            child.loadHandles.reserve(indices.size());
            for (auto index : indices) {
                child.loadHandles.push_back(t.task.loadHandles[index]);
            }
            // Register the receipt before native submission can accept DMA.
            // The parent retains every endpoint until all children really drain.
            t.mixedCopies.push_back(child.id);
            Expected<Detail::TaskHandle> submitted = Status::Error();
            {
                std::lock_guard producer(nativeSubmitMutex_);
                submitted = native_.Submit(std::move(child));
            }
            if (!submitted) {
                t.mixedCopies.pop_back();
                t.Fail(submitted.Error());
                return t.mixedCopies.empty();
            }
            auto chosen = indices.begin();
            t.mixedPending.erase(std::remove_if(t.mixedPending.begin(), t.mixedPending.end(),
                [&](size_t index) {
                    if (chosen == indices.end() || index != *chosen) { return false; }
                    ++chosen;
                    return true;
                }), t.mixedPending.end());
        }
        // Original shard order no longer provides a valid last-shard sentinel.
        return t.mixedPending.empty() && t.mixedCopies.empty();
    }

    bool Advance(EarlyNativeTask& t, bool stopping)
    {
        if (t.task.desc.mixedLayerLoad && !t.submitted) { return AdvanceMixed(t, stopping); }
        if (stopping || failureSet_.Contains(t.id)) { t.Fail(Status::Timeout()); }
        // Inspect every accepted read: no FIFO dependency between owners.
        for (auto it = t.reads.begin(); it != t.reads.end();) {
            auto check = backend_.Check(it->id);
            if (!check) {
                if (t.status.Success()) {
                    UC_ERROR("UCM_EARLY completion_unknown task={} read={}; "
                             "retaining pins/lease until proven completion or domain recovery",
                             t.id, it->id);
                }
                t.Fail(check.Error()); ++it; continue;
            }
            if (!check.Value()) { ++it; continue; }
            auto status = CompleteEarlyRead(backend_, it->id, it->indices,
                [&](size_t i) -> TransBuffer::Handle& { return (*t.guards)[i]; });
            inflight_ -= it->indices.size();
            if (status.Failure()) { t.Fail(status); }
            it = t.reads.erase(it);
        }
        if (t.submitted) {
            auto check = native_.Check(t.id);
            if (!check) {
                t.Fail(check.Error());
                t.quarantined = true;
                return true;
            }
            if (!check.Value()) { return false; }
            auto status = native_.Wait(t.id);
            if (status.Failure()) {
                t.Fail(status);
                // A failed H2D/D2H task latch does not prove stream completion.
                t.quarantined = true;
            }
            return true;
        }
        if (t.status.Failure()) { return t.reads.empty(); }
        if (!t.lease && !t.owners.empty()) {
            std::unordered_set<Detail::BlockId, Detail::BlockIdHasher> unique;
            for (auto i : t.owners) { unique.insert(t.task.desc[i].owner); }
            std::vector<Detail::BlockId> blocks(unique.begin(), unique.end());
            auto lease = backend_.AcquireReadLease(blocks.data(), blocks.size());
            if (!lease) { t.Fail(lease.Error()); return true; }
            t.lease = std::move(lease.Value());
        }
        if (t.cursor < t.owners.size() && inflight_ < 128) {
            const auto count = std::min({size_t{64}, size_t{128} - inflight_,
                                         t.owners.size() - t.cursor});
            Detail::TaskDesc desc;
            desc.brief = "EarlyNativeRead";
            std::vector<size_t> indices;
            indices.reserve(count);
            desc.reserve(count);
            for (size_t n = 0; n < count; ++n) {
                auto i = t.owners[t.cursor + n];
                const auto& shard = t.task.desc[i];
                indices.push_back(i);
                desc.push_back({shard.owner, shard.index, {(*t.guards)[i].Data()}});
            }
            // Allocate bookkeeping before Load can accept any I/O.
            t.reads.push_back({0, std::move(indices)});
            auto read = backend_.Load(std::move(desc));
            if (!read) { t.reads.pop_back(); t.Fail(read.Error()); }
            else {
                t.reads.back().id = read.Value();
                t.cursor += count;
                inflight_ += count;
                UC_DEBUG("UCM_EARLY native_prepare task={} read={} shards={} inflight_bytes={}",
                         t.id, read.Value(), count, inflight_ * shardBytes_);
            }
        }
        // Followers never obstruct submission or completion of our own reads.
        for (size_t i = 0; i < t.followers.size();) {
            const auto index = t.followers[i];
            const auto state = (*t.guards)[index].GetState();
            if (state == TransBuffer::State::FAILED) {
                t.Fail((*t.guards)[index].FailureStatus()); break;
            }
            if (state == TransBuffer::State::READY) {
                // Observation order has no transfer/ownership semantics. Avoid
                // quadratic tail moves as a long shared prefix becomes READY.
                t.followers[i] = t.followers.back();
                t.followers.pop_back();
            } else { ++i; }
        }
        if (t.status.Failure()) { return t.reads.empty(); }
        if (t.cursor == t.owners.size() && t.reads.empty() && t.followers.empty()) {
            t.lease.reset(); // physical reads completed; L1 guards cover H2D
            SubmitNative(t);
            if (!t.submitted) { return true; }
        }
        return false;
    }

    void Run()
    {
        std::deque<TaskPair> active;
        for (;;) {
            const auto observed = completion_->Snapshot();
            bool stopping;
            {
                std::unique_lock lock(pendingMutex_);
                if (active.empty() && pending_.empty() && !stopping_) {
                    wake_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
                }
                while (!pending_.empty()) {
                    active.push_back(std::move(pending_.front())); pending_.pop_front();
                }
                stopping = stopping_;
            }
            if (stopping && active.empty()) { break; }
            bool progress = false;
            const auto count = active.size();
            for (size_t n = 0; n < count; ++n) {
                auto [task, waiter] = std::move(active.front()); active.pop_front();
                if (timeoutMs_ && waiter->IsTimeout(timeoutMs_)) { task->Fail(Status::Timeout()); }
                if (Advance(*task, stopping)) {
                    if (task->status.Failure()) { failureSet_.Insert(task->id); }
                    if (task->quarantined) {
                        UC_ERROR("UCM_EARLY native task={} drain unproven; retaining {} pins; "
                                 "shared domain restart required", task->id, task->guards->size());
                        quarantined_.push_back(task);
                    } else {
                        if (task->status.Failure() && !task->submitted) {
                            for (auto& pin : *task->guards) {
                                if (pin.Owner() && pin.GetState() == TransBuffer::State::LOADING) {
                                    pin.MarkFailed(task->status);
                                }
                            }
                        }
                        task->task.loadHandles.clear();
                        task->guards.reset();
                        task->lease.reset();
                    }
                    waiter->Done();
                    progress = true;
                } else { active.emplace_back(std::move(task), std::move(waiter)); }
            }
            if (!progress) {
                // Keep the existing retry bound for L2 reads and shared followers.
                // A completed native load can wake its receipt consumer immediately.
                completion_->Wait(observed, std::chrono::milliseconds(1));
            }
        }
    }

public:
    EarlyNativeTransfer(StoreV1& backend, TransManager& native, const Config& config)
        : backend_(backend), native_(native), shardBytes_(config.shardSize),
          fullBlockLoad_(config.cacheFullBlockLoad)
    {
        timeoutMs_ = config.timeoutMs;
        thread_ = std::thread([this] { Run(); });
    }
    ~EarlyNativeTransfer()
    {
        { std::lock_guard lock(pendingMutex_); stopping_ = true; }
        wake_.notify_one();
        completion_->Notify();
        thread_.join();
        if (!quarantined_.empty()) {
            UC_ERROR("UCM_EARLY shutdown blocked: native stream drain unknown; "
                     "stop all shared-domain workers before resetting this domain");
            // Do not destroy the native buffer beneath unproven DMA. Only an
            // external whole-domain/process recovery may cross this boundary.
            std::unique_lock lock(pendingMutex_);
            wake_.wait(lock, [] { return false; });
        }
    }
};
}
#endif
