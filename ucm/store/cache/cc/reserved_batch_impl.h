// Included after ReservedPrefetch; this is its Early-only task state.
#ifndef UCM_RESERVED_BATCH_IMPL_H
#define UCM_RESERVED_BATCH_IMPL_H
namespace UC::CacheStore {
class ReservedPrefetch::Batch final : public Early::Batch {
    ReservedPrefetch& owner_;
    std::weak_ptr<Reservation> reservation_;
    // Accepted I/O and prepared producers must survive cancellation until drained.
    std::shared_ptr<Reservation> active_;
    const uint64_t handle_;
    mutable std::mutex mutex_;
    std::unique_ptr<EarlyStats> stats_;
    Status status_{Status::OK()};
    Early::Progress progress_;
    bool started_{false};
    bool discard_{false};
    bool activated_{false};
    bool cutoff_{false};
    size_t cursor_{0};
    size_t prefixShards_{0};  // capacity cutoff, kept separate until accepted I/O drains
    std::deque<size_t> waiting_;
    bool mixedPrepared_{false};
    bool layerReads_{false};
    std::shared_ptr<Detail::LayerReadGroup> layerReadGroup_;
    size_t firstLayerCursor_{0};
    bool firstLayerReported_{false};
    std::vector<bool> preparedOwners_;
    std::vector<size_t> layerBlocks_;
    std::vector<size_t> layerBytes_;
    size_t readLayer_{0}, layerCursor_{0};
    bool LayerReadsPending() const
    { return !layerBlocks_.empty() && readLayer_ < layerBytes_.size(); }
    struct Transfer {
        Detail::TaskHandle handle{0};
        std::vector<size_t> owners;
        size_t bytes{0};
        std::shared_ptr<Detail::ReadProgress> progress;
        size_t creditedBytes{0};
        size_t layer{std::numeric_limits<size_t>::max()};
        std::shared_ptr<Detail::LayerReadProgress> queuedLayers;
        size_t observedLayers{0};
    };
    std::deque<Transfer> transfers_;

    void Fail(Status status)
    {
        if (status_.Success() && status.Failure()) {
            status_ = std::move(status);
            if (layerReadGroup_ && layerReadGroup_->Enabled()) { layerReadGroup_->Cancel(); }
        }
    }

    bool MaySubmitLayer() const
    {
        return readLayer_ == 0 || !layerReadGroup_ ||
            layerReadGroup_->GetState() == Detail::LayerReadGroup::State::OPEN;
    }

    void PublishFirstLayer(Reservation& r)
    {
        if (!layerReadGroup_ || !layerReadGroup_->Enabled() || firstLayerReported_ ||
            status_.Failure() || discard_ || r.cancelled.load()) { return; }
        // Pins protect a monotonic prefix. A blocked block is checked once per
        // completion turn; confirmed blocks are never rescanned across turns.
        while (firstLayerCursor_ < r.blocks.size()) {
            auto view = r.Pin(firstLayerCursor_, 1).LayerView(0);
            if (!view.Ready()) { return; }
            ++firstLayerCursor_;
        }
        firstLayerReported_ = true;
        layerReadGroup_->FirstLayerReady();
    }

    void ReclaimCredit(Transfer& transfer)
    {
        // Budget accounting only: Check + Wait still synchronize data and pins.
        const auto retired = std::min(transfer.bytes,
            transfer.progress->retiredBytes.load(std::memory_order_relaxed));
        if (retired > transfer.creditedBytes) {
            progress_.inflightBytes -= retired - transfer.creditedBytes;
            transfer.creditedBytes = retired;
            progress_.advanced = true;
        }
    }

    void PublishQueuedLayers(Reservation& r, Transfer& transfer)
    {
        if (!transfer.queuedLayers || status_.Failure() || discard_ || r.cancelled.load()) { return; }
        const auto& layers = *transfer.queuedLayers;
        const auto completed = layers.Completed();
        if (completed == transfer.observedLayers) { return; }
        for (size_t block = 0; block < layers.Blocks(); ++block) {
            if (layers.WholeReady(block)) {
                auto& pin = r.Pin(transfer.owners[block], 1);
                if (!pin.Ready()) { pin.MarkReady(); }
                continue;
            }
            if (!layers.claimed[block]) { continue; }
            for (size_t layer = 0; layer < layers.Layers(); ++layer) {
                if (!layers.Ready(block, layer)) { continue; }
                auto view = r.Pin(transfer.owners[block], 1).LayerView(layer);
                if (!view.Ready()) { view.MarkReady(); }
            }
        }
        // Parent Check/Wait still owns error collection and whole-block release.
        transfer.observedLayers = completed;
        progress_.advanced = true;
    }

    void Complete(Reservation& r, size_t index = 0)
    {
        auto& transfer = transfers_[index];
        EarlyStats::Phase phase{stats_->waitMs};
        // Check(true) is followed by native Wait to collect status and resources.
        // On abandonment/error Run/destruction also drains unfinished tasks here.
        auto status = transfer.layer == std::numeric_limits<size_t>::max()
            ? CompleteEarlyRead(*owner_.backend_, transfer.handle, transfer.owners,
                [&](size_t block) -> TransBuffer::Handle& {
                    return r.Pin(block, owner_.shardsPerBlock_); })
            : DrainEarlyRead(*owner_.backend_, transfer.handle);
        size_t completedBlocks = 0;
        if (transfer.layer != std::numeric_limits<size_t>::max()) {
            for (auto block : transfer.owners) {
                auto view = r.Pin(block, 1).LayerView(transfer.layer);
                if (status.Success()) {
                    view.MarkReady();
                    completedBlocks += r.Pin(block, 1).Ready();
                } else { view.MarkFailed(status); }
            }
        }
        if (status.Success()) { progress_.completedReadBytes += transfer.bytes; }
        progress_.inflightBytes -= transfer.bytes - transfer.creditedBytes;
        const auto completedWork = transfer.layer == std::numeric_limits<size_t>::max()
            ? transfer.owners.size() : completedBlocks;
        progress_.remainingL2Work -= std::min(progress_.remainingL2Work, completedWork);
        stats_->lastIoNs = EarlyStats::NowNs();
        transfers_.erase(transfers_.begin() + index);
        --progress_.pendingReadTasks;
        progress_.advanced = true;
        Fail(status);
    }

    bool PrepareFullBlock(Reservation& r, Detail::TaskDesc& task,
                          std::vector<size_t>& owners, size_t& availableBytes)
    {
        const auto shards = owner_.shardsPerBlock_;
        const auto& block = r.blocks[cursor_ / shards];
        std::vector<size_t> allocated;
        size_t newlyReady = 0;
        for (size_t j = 0; j < shards; ++j) {
            auto& pin = r.Pin(cursor_ + j, shards);
            if (pin) {
                const auto index = cursor_ + j;
                if (!preparedOwners_.empty() && preparedOwners_[index]) {
                    allocated.push_back(index);
                    preparedOwners_[index] = false;
                }
                continue;
            }
            ++stats_->shards;
            if (protectionLimitBytes) {
                const bool leasedCopy = r.lease && r.inL2[cursor_ / shards];
                pin = owner_.buffer_->TryGetForPrefetch(block, j, leasedCopy);
            }
            if (!pin) {
                // No part of this block has been submitted. Roll back its new
                // owners so capacity pressure cannot leave a pinned partial tail.
                for (auto index : allocated) {
                    auto& owned = r.Pin(index, shards);
                    owned.MarkFailed(Status::NotFound());
                    owned = {};
                }
                if (r.deferred && !cutoff_) {
                    progress_.waitingCapacity = true;
                    progress_.waitEpoch = EarlyBufferPins::ReleaseEpoch(*owner_.buffer_);
                } else {
                    prefixShards_ = cursor_;
                    progress_.result.capacityTruncated = true;
                    progress_.advanced = true;
                }
                return false;
            }
            if (pin.Owner() && !pin.Ready()) { allocated.push_back(cursor_ + j); }
            else if (pin.Ready()) { ++newlyReady; }
        }
        Detail::Shard read{block, 0, std::vector<void*>(shards, nullptr)};
        for (auto index : allocated) { read.addrs[index - cursor_] = r.Pin(index, shards).Data(); }
        for (size_t j = 0; j < shards; ++j) {
            auto& pin = r.Pin(cursor_ + j, shards);
            if (!pin.Ready() && !read.addrs[j]) {
                waiting_.push_back(cursor_ + j);
                ++progress_.result.coalescedShards;
            }
        }
        if (!allocated.empty()) {
            owners.insert(owners.end(), allocated.begin(), allocated.end());
            task.push_back(std::move(read));
            availableBytes -= owner_.readUnitBytes_;
        }
        progress_.remainingL2Work -= std::min(progress_.remainingL2Work, newlyReady);
        progress_.waitingCapacity = false;
        progress_.advanced = true;
        cursor_ += shards;
        return true;
    }

    Expected<Early::Progress> Advance(size_t availableBytes, bool blocking)
    {
        progress_.advanced = false;
        if (progress_.done) {
            if (status_.Failure()) { return status_; }
            return Early::Progress{progress_};
        }
        auto r = active_ ? active_ : reservation_.lock();
        if (!r) { return Status::Error("reserved prefetch cancelled"); }
        if (!started_) {
            std::lock_guard lock(r->mutex);
            if (r->started) { return Status::Error("reservation already prefetched"); }
            stats_ = std::make_unique<EarlyStats>("prefetch");
            stats_->handle = handle_;
            r->started = started_ = true;
        }
        if (r->deferred && !activated_) { return Status::Error("deferred batch not activated"); }
        if (cutoff_) {
            prefixShards_ = cursor_ / owner_.shardsPerBlock_ * owner_.shardsPerBlock_;
            progress_.result.capacityTruncated = true;
            progress_.waitingCapacity = false;
        }
        bool retryCapacity = progress_.waitingCapacity &&
            EarlyBufferPins::ReleaseEpoch(*owner_.buffer_) != progress_.waitEpoch;
        if (r->cancelled.load()) { Fail(Status::Error("reserved prefetch cancelled")); }
        if (!healthy_()) { Fail(Status::StoreUnhealthy()); }
        if (layerReadGroup_ && layerReadGroup_->GetState() == Detail::LayerReadGroup::State::CANCELLED) {
            Fail(Status::Error("mixed first-layer producer cancelled"));
        }
        // A slow task at the FIFO head must not hide completed read credit in
        // later tasks. Resource reaping and READY retain their original order.
        for (auto& transfer : transfers_) {
            ReclaimCredit(transfer);
            PublishQueuedLayers(*r, transfer);
        }
        if (layerReads_ && !blocking) {
            for (size_t index = 0; index < transfers_.size();) {
                auto check = owner_.backend_->Check(transfers_[index].handle);
                if (!check) {
                    Fail(check.Error());
                    progress_.canSubmit = false;
                    return Early::Progress{progress_};
                }
                if (check.Value()) { Complete(*r, index); }
                else { ++index; }
            }
        }
        while ((!layerReads_ || blocking) && !transfers_.empty()) {
            if (blocking && status_.Success() && !discard_ && progress_.inflightBytes < windowBytes &&
                cursor_ < prefixShards_) { break; }
            if (!blocking) {
                auto check = owner_.backend_->Check(transfers_.front().handle);
                if (check && !check.Value()) { break; }
                if (!check) {
                    // Unknown completion must not block the data executor or
                    // release destinations. Retain this batch for later drain.
                    if (status_.Success()) {
                        UC_ERROR("UCM_EARLY completion_unknown reservation={} read={}; "
                                 "retaining pins/lease until proven completion or domain recovery",
                                 handle_, transfers_.front().handle);
                    }
                    Fail(check.Error());
                    progress_.canSubmit = false;
                    return Early::Progress{progress_};
                }
            }
            Complete(*r);
            if (blocking) { break; }
        }
        PublishFirstLayer(*r);
        try {
            if (status_.Success() && !discard_) {
                Detail::TaskDesc task;
                task.brief = "EarlyL2ToL1";
                task.fullBlockRead = owner_.fullBlockLoad_ && !layerReads_;
                std::vector<size_t> owners;
                const size_t total = prefixShards_;
                const size_t step = owner_.fullBlockLoad_ ? owner_.shardsPerBlock_ : 1;
                const size_t end = std::min(total, cursor_ + size_t{64} * step);
                size_t submittedLayer = std::numeric_limits<size_t>::max();
                size_t partialBytes = 0;
                // Bound localization per turn as well as submitted bytes. A
                // previous negative result is never trusted for allocation.
                {
                EarlyStats::Phase positioning{stats_->pinMs};
                if (layerReads_ && LayerReadsPending() && MaySubmitLayer()) {
                    submittedLayer = readLayer_;
                    task.layerReadGroup = layerReadGroup_;
                    const auto bytes = layerBytes_[readLayer_];
                    const auto limit = std::min(layerBlocks_.size(), layerCursor_ + size_t{64});
                    while (layerCursor_ < limit && availableBytes >= bytes) {
                        const auto block = layerBlocks_[layerCursor_];
                        auto view = r->Pin(block, 1).LayerView(readLayer_);
                        owners.push_back(block);
                        task.push_back({r->blocks[block], readLayer_, {view.Data()}});
                        availableBytes -= bytes;
                        partialBytes += bytes;
                        ++layerCursor_;
                    }
                    if (layerCursor_ == layerBlocks_.size()) {
                        layerCursor_ = 0;
                        ++readLayer_;
                    }
                    if (!task.empty()) { progress_.advanced = true; }
                }
                while (!layerReads_ && (!progress_.waitingCapacity || retryCapacity) && cursor_ < end && availableBytes >= shardBytes) {
                    if (r->cancelled.load()) { Fail(Status::Error("reserved prefetch cancelled")); break; }
                    if (owner_.fullBlockLoad_) {
                        if (!PrepareFullBlock(*r, task, owners, availableBytes)) { break; }
                        retryCapacity = false;
                        continue;
                    }
                    auto& pin = r->Pin(cursor_, owner_.shardsPerBlock_);
                    const auto& block = r->blocks[cursor_ / owner_.shardsPerBlock_];
                    const auto shard = cursor_ % owner_.shardsPerBlock_;
                    bool allocated = false;
                    if (!pin) {
                        ++stats_->shards;
                        const auto epoch = EarlyBufferPins::ReleaseEpoch(*owner_.buffer_);
                        // Native zero reservable slots must not reach FetchNode's modulo.
                        if (protectionLimitBytes) {
                            const bool leasedCopy = r->lease &&
                                r->inL2[cursor_ / owner_.shardsPerBlock_];
                            pin = owner_.buffer_->TryGetForPrefetch(block, shard, leasedCopy);
                        }
                        if (!pin) {
                            if (r->deferred && !cutoff_) {
                                progress_.waitingCapacity = true;
                                progress_.waitEpoch = epoch;
                            } else {
                                prefixShards_ = cursor_ / owner_.shardsPerBlock_ * owner_.shardsPerBlock_;
                                progress_.result.capacityTruncated = true;
                                progress_.advanced = true;
                            }
                            break;
                        }
                        // An epoch change alone did not acquire anything.
                        // End the wait only after a native reference is real.
                        progress_.waitingCapacity = false;
                        retryCapacity = false;
                        allocated = pin.Owner() && !pin.Ready();
                        if (pin.Ready() && progress_.remainingL2Work) { --progress_.remainingL2Work; }
                    }
                    if (allocated) {
                        owners.push_back(cursor_);
                        task.push_back({block, shard, {pin.Data()}});
                        availableBytes -= shardBytes;
                    } else if (!pin.Ready()) {
                        waiting_.push_back(cursor_);
                        ++progress_.result.coalescedShards;
                    }
                    ++cursor_;
                    progress_.advanced = true;
                }
                }
                if (!task.empty() && status_.Success() && !r->cancelled.load()) {
                    // All allocating bookkeeping precedes Load. The reservation
                    // is retained before the backend can start writing to it.
                    const auto readBytes = task.fullBlockRead
                        ? task.size() * owner_.readUnitBytes_
                        : layerReads_ ? partialBytes : owners.size() * owner_.shardBytes_;
                    const auto readShards = task.fullBlockRead
                        ? task.size() * owner_.shardsPerBlock_ : owners.size();
                    task.readProgress = std::make_shared<Detail::ReadProgress>();
                    if (task.fullBlockRead && !preparedOwners_.empty()) {
                        task.wholeReadProgress =
                            std::make_shared<Detail::WholeBlockReadProgress>(task.size());
                    }
                    transfers_.push_back({0, std::move(owners), readBytes, task.readProgress, 0, submittedLayer});
                    active_ = r;
                    auto& transfer = transfers_.back();
                    if (stats_->firstIoMs < 0) { stats_->firstIoMs = EarlyStats::Milliseconds(stats_->elapsed); }
                    if (stats_->firstIoNs == 0) { stats_->firstIoNs = EarlyStats::NowNs(); }
                    const StopWatch submitting;
                    auto result = owner_.backend_->Load(std::move(task));
                    stats_->submitMs += EarlyStats::Milliseconds(submitting);
                    if (!result) { transfers_.pop_back(); Fail(result.Error()); }
                    else {
                        transfer.handle = result.Value();
                        ++progress_.pendingReadTasks;
                        const auto bytes = transfer.bytes;
                        progress_.result.l2ReadShards += readShards;
                        progress_.result.l2ReadBytes += bytes;
                        progress_.inflightBytes += bytes;
                        ++stats_->ioBatches;
                        stats_->inflightPeakBytes = std::max(stats_->inflightPeakBytes, progress_.inflightBytes);
                    }
                }
                // Only peer-owned LOADING handles need state observation. Owner
                // completions above set READY directly; no full-prefix rescans.
                const auto checks = std::min(waiting_.size(), size_t{64});
                for (size_t i = 0; i < checks; ++i) {
                    const auto index = waiting_.front();
                    waiting_.pop_front();
                    if (index >= prefixShards_) { continue; }
                    auto& pin = r->Pin(index, owner_.shardsPerBlock_);
                    const auto state = pin.GetState();
                    if (state == TransBuffer::State::FAILED) { Fail(pin.FailureStatus()); }
                    else if (state != TransBuffer::State::READY) { waiting_.push_back(index); }
                    else {
                        progress_.advanced = true;
                        if (progress_.remainingL2Work) { --progress_.remainingL2Work; }
                    }
                }
                if (!waiting_.empty() && EarlyStats::Milliseconds(stats_->elapsed) >= owner_.timeoutMs_) {
                    Fail(Status::Error("shared shard readiness timeout"));
                }
            }
        } catch (const std::exception& error) {
            if (!transfers_.empty() && transfers_.back().handle == 0) { transfers_.pop_back(); }
            Fail(Status::Error(fmt::format("prefetch exception: {}", error.what())));
        }
        if (r->cancelled.load()) { Fail(Status::Error("reserved prefetch cancelled")); }
        if (transfers_.empty() && (status_.Failure() || discard_ ||
            (cursor_ >= prefixShards_ && !LayerReadsPending() && waiting_.empty()))) {
            if (status_.Failure() || (discard_ && !preparedOwners_.empty())) {
                const auto failed = status_.Failure() ? status_ : Status::Error("mixed producer discarded");
                for (auto& group : r->groups) {
                    for (auto& pin : group->pins) {
                        if (pin && pin.Owner() && !pin.Ready()) { pin.MarkFailed(failed); }
                    }
                }
            } else if (!discard_) {
                std::lock_guard lock(r->mutex);
                if (r->cancelled.load()) { Fail(Status::Error("reserved prefetch cancelled")); }
                else {
                    // Every submitted tail destination has drained. Only whole
                    // blocks survive; partial tail nodes remain native evictable cache.
                    r->blocks.resize(prefixShards_ / owner_.shardsPerBlock_);
                    r->groups.resize(r->blocks.size());
                    progress_.result.totalHitBlocks = r->blocks.size();
                    for (auto& group : r->groups) {
                        if (!group->ready) { group->ready = true; }
                    }
                    r->ready = true;
                }
            }
            if (status_.Success() && !discard_) { stats_->hintEntries = owner_.PublishReady(r); }
            progress_.discarded = discard_;
            progress_.done = true;
            progress_.remainingL2Work = 0;
            stats_->protectedBytes = owner_.ProtectedBytes(*r);
            stats_->protectionLimitBytes = protectionLimitBytes;
            stats_->success = status_.Success();
            stats_.reset();
        }
        if (transfers_.empty() && (preparedOwners_.empty() || progress_.done)) { active_.reset(); }
        progress_.canSubmit = status_.Success() && !discard_ && !progress_.done &&
            (!progress_.waitingCapacity ||
             EarlyBufferPins::ReleaseEpoch(*owner_.buffer_) != progress_.waitEpoch) &&
            (cursor_ < prefixShards_ || (LayerReadsPending() && MaySubmitLayer()));
        if (progress_.done && status_.Failure()) { return status_; }
        return Early::Progress{progress_};
    }

public:
    Batch(ReservedPrefetch& owner, const std::shared_ptr<Reservation>& r, uint64_t handle)
        : Early::Batch(owner.readUnitBytes_,
                       128 * owner.readUnitBytes_,
                       EarlyBufferPins::ReservableSlots(*owner.buffer_) * owner.shardBytes_),
          owner_(owner), reservation_(r), handle_(handle)
    {
        prefixShards_ = r->blocks.size() * owner.shardsPerBlock_;
        progress_.remainingL2Work = r->initialMissing;
        if (r->ready) { progress_.result.totalHitBlocks = r->blocks.size(); }
    }

    Expected<Early::Progress> Activate() override
    {
        std::lock_guard lock(mutex_);
        auto r = reservation_.lock();
        if (!r || r->cancelled.load()) { return Status::Error("reservation cancelled"); }
        if (!r->deferred || activated_ || started_) { return Status::Error("invalid activation"); }
        if (!healthy_()) { return Status::StoreUnhealthy(); }
        EarlyStats stats{"activate"};
        auto located = owner_.Locate(r->blocks.data(), r->blocks.size(), stats);
        if (!located) { return located.Error(); }
        auto groups = std::move(located.Value());
        // A formerly L1-only block may have been evicted. L2-positive results
        // remain protected by the existing lease, negative locations do not.
        std::vector<Detail::BlockId> uncertain;
        std::vector<size_t> indices;
        for (size_t i = 0; i < groups.size(); ++i) {
            if (!groups[i]->ready && !r->inL2[i]) {
                uncertain.push_back(r->blocks[i]); indices.push_back(i);
            }
        }
        if (!uncertain.empty()) {
            auto hit = owner_.backend_->LookupOnPrefix(uncertain.data(), uncertain.size());
            if (!hit) { return hit.Error(); }
            const auto miss = static_cast<size_t>(hit.Value() + 1);
            // Deferred L1 hits can disappear before activation. Retain newly
            // verified positives under the lease so region recovery can reread.
            for (size_t i = 0; i < std::min(miss, indices.size()); ++i) {
                r->inL2[indices[i]] = true;
            }
            if (miss < indices.size()) {
                groups.resize(indices[miss]); r->blocks.resize(indices[miss]);
                r->inL2.resize(indices[miss]);
            }
        }
        if (r->cancelled.load()) { return Status::Error("reservation cancelled"); }
        r->groups = std::move(groups);
        r->initialMissing = 0;
        for (auto& group : r->groups) {
            for (auto& pin : group->pins) { if (!pin || !pin.Ready()) { ++r->initialMissing; } }
        }
        activated_ = true;
        prefixShards_ = r->blocks.size() * owner_.shardsPerBlock_;
        progress_.remainingL2Work = r->initialMissing;
        progress_.result.totalHitBlocks = r->blocks.size();
        r->ready = r->initialMissing == 0;
        if (r->ready) {
            progress_.done = true;
            progress_.canSubmit = false;
            owner_.PublishReady(r);
        }
        return Early::Progress{progress_};
    }
    void Defer() override
    {
        std::lock_guard lock(mutex_);
        auto r = reservation_.lock();
        if (!r) { return; }
        if (!r->deferred || started_ || mixedPrepared_ || !preparedOwners_.empty() || !transfers_.empty()) {
            throw std::runtime_error("cannot defer submitted I/O");
        }
        r->groups.clear();
        r->ready = false;
        activated_ = false;
        progress_.done = false;
        progress_.canSubmit = true;
    }
    void Limit(size_t count) override
    {
        std::lock_guard lock(mutex_);
        auto r = reservation_.lock();
        if (!r || !r->deferred || activated_ || started_ || mixedPrepared_ || count > r->blocks.size()) {
            throw std::runtime_error("invalid deferred prefix limit");
        }
        r->blocks.resize(count);
        r->inL2.resize(count);
        prefixShards_ = count * owner_.shardsPerBlock_;
    }
    void Cutoff() override
    {
        std::lock_guard lock(mutex_);
        cutoff_ = true;
    }

    Expected<bool> PrepareMixed() override
    {
        std::lock_guard lock(mutex_);
        auto r = active_ ? active_ : reservation_.lock();
        if (!owner_.buffer_->WholeBlock() || !owner_.fullBlockLoad_ ||
            owner_.shardsPerBlock_ != 1 || !protectionLimitBytes || !r || r->cancelled.load() ||
            status_.Failure() || discard_ || cutoff_ || !healthy_() ||
            (r->deferred && !activated_) || r->groups.size() != r->blocks.size() ||
            r->blocks.empty() || !r->lease) { return false; }
        if (mixedPrepared_ || r->ready) { return true; }
        if (preparedOwners_.empty()) { preparedOwners_.resize(r->blocks.size(), false); }
        // Keep newly acquired producers alive even if a later block cannot be
        // protected. Normal Step will submit them; cancellation must fail/drain
        // them rather than leave followers waiting on an abandoned producer.
        active_ = r;
        for (size_t block = cursor_; block < r->blocks.size(); ++block) {
            auto& pin = r->Pin(block, 1);
            if (!pin) {
                pin = owner_.buffer_->TryGetForPrefetch(r->blocks[block], 0, r->inL2[block]);
                if (!pin) { return false; }
                preparedOwners_[block] = pin.Owner() && !pin.Ready();
            }
            if (pin.GetState() == TransBuffer::State::FAILED) { return false; }
        }
        mixedPrepared_ = true;
        progress_.waitingCapacity = false;
        return true;
    }

    Status UseLayerReads(std::shared_ptr<Detail::LayerReadGroup> group = {}) override
    {
        std::lock_guard lock(mutex_);
        auto r = active_ ? active_ : reservation_.lock();
        if (!r || (!mixedPrepared_ && !r->ready) || r->cancelled.load() || status_.Failure() ||
            discard_ || cutoff_ || !healthy_()) {
            return Status::Error("mixed read plan lacks complete protection");
        }
        if (group && layerReadGroup_ && group != layerReadGroup_) {
            return Status::InvalidParam("mixed read group changed after selection");
        }
        if (layerReads_) { return Status::OK(); }
        if (!group) { group = std::make_shared<Detail::LayerReadGroup>(); }
        layerReadGroup_ = group;
        if (r->ready || progress_.done) {
            if (!firstLayerReported_ && group->Enabled()) {
                firstLayerReported_ = true;
                group->FirstLayerReady();
            }
            return Status::OK();
        }
        std::vector<size_t> blocks, bytes;
        const auto layers = owner_.buffer_->LayerCount();
        size_t totalBytes = 0;
        for (size_t layer = 0; layer < layers; ++layer) {
            auto size = owner_.backend_->PackedLayerBytes(layer);
            if (!size) { size = owner_.readUnitBytes_ / layers; }
            bytes.push_back(size);
            totalBytes += size;
        }
        if (!layers || totalBytes != owner_.readUnitBytes_) {
            return Status::InvalidParam("mixed layer layout does not cover the block");
        }
        for (size_t block = cursor_; block < r->blocks.size(); ++block) {
            if (preparedOwners_[block]) { blocks.push_back(block); }
        }
        auto waiting = waiting_;
        size_t newlyReady = 0, coalesced = 0;
        for (size_t block = cursor_; block < prefixShards_; ++block) {
            const auto& pin = r->Pin(block, 1);
            if (preparedOwners_[block]) { continue; }
            if (!pin.Ready()) { waiting.push_back(block); ++coalesced; }
            else { ++newlyReady; }
        }
        std::vector<Detail::TaskHandle> queued;
        for (const auto& transfer : transfers_) {
            if (transfer.layer == std::numeric_limits<size_t>::max()) {
                queued.push_back(transfer.handle);
            }
        }
        if (!queued.empty()) {
            // Only the backend can prove a descriptor has not been dequeued.
            // It retains the parent handle and never cancels an in-flight read.
            auto replanned = owner_.backend_->ReplanQueuedReads(queued, group);
            if (!replanned) { return replanned.Error(); }
            for (const auto& item : replanned.Value()) {
                auto found = std::find_if(transfers_.begin(), transfers_.end(),
                    [&](const auto& transfer) { return transfer.handle == item.handle; });
                if (found == transfers_.end() || !item.progress ||
                    item.progress->Blocks() != found->owners.size() ||
                    item.progress->Layers() != layers) {
                    return Status::Error("queued read completion layout mismatch");
                }
                found->queuedLayers = item.progress;
            }
        }
        layerReadGroup_ = std::move(group);
        layerBlocks_ = std::move(blocks);
        layerBytes_ = std::move(bytes);
        waiting_ = std::move(waiting);
        for (auto block : layerBlocks_) { preparedOwners_[block] = false; }
        progress_.result.coalescedShards += coalesced;
        progress_.remainingL2Work -= std::min(progress_.remainingL2Work, newlyReady);
        cursor_ = prefixShards_;
        layerReads_ = true;
        PublishFirstLayer(*r);
        return Status::OK();
    }

    size_t ReadUnitBytes() const override
    {
        std::lock_guard lock(mutex_);
        return LayerReadsPending() ? layerBytes_[readLayer_] : shardBytes;
    }

    bool CanConsumePartially() const override
    {
        std::lock_guard lock(mutex_);
        auto r = active_ ? active_ : reservation_.lock();
        if (!owner_.buffer_->WholeBlock() || !owner_.fullBlockLoad_ || !r ||
            r->cancelled.load() || status_.Failure() || discard_ || cutoff_ ||
            progress_.waitingCapacity || progress_.result.capacityTruncated ||
            !healthy_() || (r->deferred && !activated_) || r->blocks.empty() ||
            r->groups.size() != r->blocks.size() || !r->lease) {
            return false;
        }
        // Preparation can protect an unsubmitted suffix, but a logical grant
        // alone still cannot become a consumer dependency.
        if (!r->ready && !mixedPrepared_ && cursor_ != r->blocks.size() * owner_.shardsPerBlock_) {
            return false;
        }
        for (const auto& group : r->groups) {
            if (group->pins.size() != owner_.shardsPerBlock_) { return false; }
            for (const auto& pin : group->pins) {
                if (!pin || pin.GetState() == TransBuffer::State::FAILED) { return false; }
            }
        }
        return true;
    }

    size_t ProtectedBytes() const override
    {
        std::lock_guard lock(mutex_);
        auto r = active_ ? active_ : reservation_.lock();
        return r ? owner_.ProtectedBytes(*r) : 0;
    }

    ~Batch() override
    {
        if (!active_) { return; }
        // Abandoned capability: accepted I/O cannot outlive destination pins or
        // leases. Normal worker cancellation keeps stepping to avoid blocking it.
        Fail(Status::Error("prefetch batch abandoned"));
        while (!transfers_.empty()) { Complete(*active_); }
        (void)Advance(0, true);
    }

    Expected<Early::Progress> Step(size_t availableBytes) override
    {
        std::lock_guard lock(mutex_);
        return Advance(std::min(availableBytes, windowBytes - progress_.inflightBytes), false);
    }

    void Discard() override
    {
        std::lock_guard lock(mutex_);
        discard_ = true;
        if (layerReadGroup_ && layerReadGroup_->Enabled()) { layerReadGroup_->Cancel(); }
    }

    Early::Progress Snapshot() override
    {
        std::lock_guard lock(mutex_);
        return progress_;
    }

    Expected<PrefetchResult> Run() override
    {
        std::lock_guard lock(mutex_);
        if (started_) { return Status::Error("reservation already prefetched"); }
        for (;;) {
            auto next = Advance(windowBytes - progress_.inflightBytes, true);
            if (!next) { return next.Error(); }
            if (next.Value().done) { return PrefetchResult{next.Value().result}; }
            if (!next.Value().advanced) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        }
    }
};

inline std::shared_ptr<Early::Batch> ReservedPrefetch::MakeBatch(
    const std::shared_ptr<Reservation>& r, uint64_t handle)
{ return std::make_shared<Batch>(*this, r, handle); }
}  // namespace UC::CacheStore
#endif
