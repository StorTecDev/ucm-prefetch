#ifndef UCM_PIPELINE_EARLY_BINDINGS_H
#define UCM_PIPELINE_EARLY_BINDINGS_H

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include "ucmstore_v1.h"
#include "early_batch.h"
#include "early_domain.h"

namespace UC::PipelineStore::Early {

class CapacityRejected : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct BoundBatch {
    pybind11::object pipeline;  // keep the exact native store and health wrapper alive
    std::shared_ptr<UC::Early::Batch> batch;
    std::shared_ptr<Detail::LayerReadGroup> readGroup;
    ~BoundBatch()
    {
        pybind11::gil_scoped_release release;
        batch.reset();  // abandoned accepted I/O drains before pipeline destruction
    }
};

// Narrow access to the native argument conversion; it stays private and is
// shared with the native Load entry instead of duplicating buffer parsing.
struct LoadBinding {
    template <class UnhealthyError = std::runtime_error, class Pipeline>
    static UC::Early::DomainProvider& Provider(Pipeline& pipeline, bool requireHealthy = true)
    {
        if (requireHealthy) {
            for (const auto& health : pipeline.healthBreakerStores_) {
                if (!health->Enabled()) { throw UnhealthyError("Early store unhealthy"); }
            }
        }
        for (const auto& store : pipeline.stores_) {
            if (auto* provider = dynamic_cast<UC::Early::DomainProvider*>(store.get())) { return *provider; }
        }
        throw std::runtime_error("Early deferred capability unavailable");
    }
    template <class Pipeline>
    static UC::Early::Domain Domain(Pipeline& pipeline)
    {
        for (const auto& health : pipeline.healthBreakerStores_) {
            if (!health->Enabled()) { return {}; }
        }
        for (const auto& store : pipeline.stores_) {
            if (auto* provider = dynamic_cast<UC::Early::DomainProvider*>(store.get())) {
                return provider->DescribeDomain();
            }
        }
        return {};
    }
    template <class Pipeline>
    static Detail::TaskDesc Describe(const pybind11::buffer& ids,
                                     const pybind11::buffer& indexes,
                                     const pybind11::buffer& addrs)
    {
        return Pipeline::MakeTaskDesc(ids, indexes, addrs);
    }
};

// Reuse the exception types registered by the native pipeline module.
template <class NotFoundError, class UnhealthyError, class T>
T ValueOrThrow(Expected<T> result)
{
    if (result) { return result.Value(); }
    const auto& status = result.Error();
    if (status == Status::NotFound()) { throw NotFoundError{status.ToString()}; }
    if (status == Status::StoreUnhealthy()) { throw UnhealthyError{status.ToString()}; }
    throw std::runtime_error{status.ToString()};
}

template <class Pipeline, class NotFoundError, class UnhealthyError>
void BindOperations(pybind11::module_& module)
{
    namespace py = pybind11;
    module.attr("EARLY_BLOCK_DUMP_PROTOCOL_VERSION") = 2;
    module.attr("EARLY_MIXED_LOAD_PROTOCOL_VERSION") = 1;
    module.attr("EARLY_MIXED_READ_PROTOCOL_VERSION") = 1;
    py::register_exception<CapacityRejected>(module, "EarlyCapacityRejected",
                                             module.attr("StoreNotFoundError").ptr());
    module.def("EarlyLookupWithLease", [](Pipeline& pipeline, const py::buffer& ids) {
        const auto info = ids.request(false);
        if (info.ndim != 1 || info.itemsize <= 0 ||
            (info.size * info.itemsize) % sizeof(Detail::BlockId) != 0) {
            throw std::invalid_argument("invalid block identity buffer");
        }
        const auto* blocks = static_cast<const Detail::BlockId*>(info.ptr);
        const auto count = static_cast<size_t>(info.size * info.itemsize) / sizeof(Detail::BlockId);
        auto* store = reinterpret_cast<StoreV1*>(pipeline.Self());
        std::shared_ptr<ReadLease> lease;
        ssize_t hit = -1;
        {
            py::gil_scoped_release release;
            auto acquired = store->AcquireReadLease(blocks, count);
            // An active deletion wins this lookup. Recompute instead of claiming
            // a hit whose deletion exclusion was never established.
            const bool unavailable = !acquired && (acquired.Error() == Status::Retry() ||
                                                    acquired.Error() == Status::StoreUnhealthy());
            if (!unavailable) {
                lease = ValueOrThrow<NotFoundError, UnhealthyError>(std::move(acquired));
                if (!lease) { throw std::runtime_error("read lease unavailable"); }
                hit = ValueOrThrow<NotFoundError, UnhealthyError>(store->LookupOnPrefix(blocks, count));
            }
        }
        if (hit < 0) { return py::make_tuple(hit, py::none()); }
        // PosixReadLease owns its lock fd independently of the native Store.
        auto held = std::make_unique<std::shared_ptr<ReadLease>>(std::move(lease));
        py::capsule capsule(held.get(), [](void* ptr) {
            delete static_cast<std::shared_ptr<ReadLease>*>(ptr);
        });
        held.release();
        return py::make_tuple(hit, std::move(capsule));
    });
    module.def("EarlyDomainInfo", [](Pipeline& pipeline) {
        auto domain = LoadBinding::Domain(pipeline);
        py::dict out;
        out["backing"] = domain.backing;
        out["nodes"] = domain.nodes;
        out["reservable_nodes"] = domain.reservable;
        out["shard_bytes"] = domain.shardBytes;
        out["block_bytes"] = domain.blockBytes;
        out["disk_block_bytes"] = domain.diskBlockBytes;
        out["consumer_shard_bytes"] = domain.consumerShardBytes;
        out["consumer_block_bytes"] = domain.consumerBlockBytes;
        out["full_block_l1"] = domain.fullBlockL1;
        return out;
    });
    module.def("EarlyReleaseEpoch", [](Pipeline& pipeline) {
        // Backend health cannot invalidate the live L1 mapping or its release
        // notifications. These entry points submit no storage I/O.
        return LoadBinding::Provider(pipeline, false).ReleaseEpoch();
    });
    module.def("EarlyWaitRelease", [](Pipeline& pipeline, uint32_t epoch, unsigned milliseconds) {
        auto& provider = LoadBinding::Provider(pipeline, false);
        py::gil_scoped_release release;
        return provider.WaitRelease(epoch, std::min(milliseconds, 1000u));
    });
    py::class_<Detail::LayerReadGroup, std::shared_ptr<Detail::LayerReadGroup>>(
        module, "EarlyLayerReadGroup")
        .def("cancel", &Detail::LayerReadGroup::Cancel, py::call_guard<py::gil_scoped_release>());
    py::class_<BoundBatch>(module, "EarlyBatch")
        .def("activate", [](BoundBatch& b) {
            UC::Early::Progress progress;
            { py::gil_scoped_release release;
              progress = ValueOrThrow<NotFoundError, UnhealthyError>(b.batch->Activate()); }
            py::dict out;
            out["done"] = progress.done;
            out["total_hit_blocks"] = progress.result.totalHitBlocks;
            out["remaining_l2_work"] = progress.remainingL2Work;
            return out;
        })
        .def("defer", [](BoundBatch& b) {
            py::gil_scoped_release release;
            b.batch->Defer();
        })
        .def("limit", [](BoundBatch& b, size_t count) { b.batch->Limit(count); })
        .def("cutoff", [](BoundBatch& b) { b.batch->Cutoff(); })
        .def_property_readonly("window_bytes", [](const BoundBatch& b) { return b.batch->windowBytes; })
        .def_property_readonly("shard_bytes", [](const BoundBatch& b) { return b.batch->shardBytes; })
        .def_property_readonly("protection_limit_bytes", [](const BoundBatch& b) { return b.batch->protectionLimitBytes; })
        .def_property_readonly("protected_bytes", [](const BoundBatch& b) { return b.batch->ProtectedBytes(); })
        .def("prepare_mixed", [](BoundBatch& b) {
            py::gil_scoped_release release;
            return ValueOrThrow<NotFoundError, UnhealthyError>(b.batch->PrepareMixed());
        })
        .def("use_layer_reads", [](BoundBatch& b, std::shared_ptr<Detail::LayerReadGroup> group, size_t firstLayerMembers) {
            if (!group) { group = b.readGroup; }
            if (!group) { group = std::make_shared<Detail::LayerReadGroup>(firstLayerMembers); }
            if (b.readGroup && group != b.readGroup) {
                throw std::runtime_error("mixed read group changed after selection");
            }
            // Cache identity under the GIL; concurrent callers must not assign
            // different groups while the native call releases it. This carries
            // no authority: native protection is checked on every invocation.
            b.readGroup = group;
            {
                py::gil_scoped_release release;
                try {
                    auto status = b.batch->UseLayerReads(group);
                    if (status.Failure()) { throw std::runtime_error(status.ToString()); }
                } catch (...) {
                    // The first member can fail before Python receives the group.
                    // Retained backend descriptors still need a terminal wakeup.
                    group->Cancel();
                    throw;
                }
            }
            return group;
        }, py::arg("group") = nullptr, py::arg("first_layer_members") = 0)
        .def_property_readonly("read_unit_bytes", [](const BoundBatch& b) {
            py::gil_scoped_release release;
            return b.batch->ReadUnitBytes();
        })
        .def_property_readonly("can_consume_partially", [](const BoundBatch& b) {
            py::gil_scoped_release release;
            return b.batch->CanConsumePartially();
        })
        .def("discard", [](BoundBatch& b) {
            py::gil_scoped_release release;
            b.batch->Discard();
        })
        .def("snapshot", [](BoundBatch& b) {
            UC::Early::Progress progress;
            { py::gil_scoped_release release; progress = b.batch->Snapshot(); }
            py::dict out;
            out["total_hit_blocks"] = progress.result.totalHitBlocks;
            out["capacity_truncated"] = progress.result.capacityTruncated;
            out["l2_read_bytes"] = progress.result.l2ReadBytes;
            out["completed_read_bytes"] = progress.completedReadBytes;
            out["pending_read_tasks"] = progress.pendingReadTasks;
            return out;
        })
        .def("step", [](BoundBatch& b, size_t availableBytes) {
            UC::Early::Progress progress;
            {
                py::gil_scoped_release release;
                progress = ValueOrThrow<NotFoundError, UnhealthyError>(b.batch->Step(availableBytes));
            }
            py::dict out;
            out["waiting_capacity"] = progress.waitingCapacity;
            out["wait_epoch"] = progress.waitEpoch;
            out["done"] = progress.done;
            out["discarded"] = progress.discarded;
            out["advanced"] = progress.advanced;
            out["can_submit"] = progress.canSubmit;
            out["inflight_bytes"] = progress.inflightBytes;
            out["remaining_l2_work"] = progress.remainingL2Work;
            out["l2_read_shards"] = progress.result.l2ReadShards;
            out["total_hit_blocks"] = progress.result.totalHitBlocks;
            out["capacity_truncated"] = progress.result.capacityTruncated;
            out["l2_read_bytes"] = progress.result.l2ReadBytes;
            out["completed_read_bytes"] = progress.completedReadBytes;
            out["pending_read_tasks"] = progress.pendingReadTasks;
            out["coalesced_shards"] = progress.result.coalescedShards;
            return out;
        });
    module.def("EarlyLoad", [](Pipeline& pipeline, const py::buffer& ids,
                                const py::buffer& indexes, const py::buffer& addrs,
                                std::vector<uint64_t> reservations, bool mixedLayerLoad) {
        auto task = LoadBinding::Describe<Pipeline>(ids, indexes, addrs);
        task.loadReservations = std::move(reservations);
        task.brief = "EarlyConsumer";
        task.mixedLayerLoad = mixedLayerLoad;
        auto* store = reinterpret_cast<StoreV1*>(pipeline.Self());
        py::gil_scoped_release release;
        auto result = store->Load(std::move(task));
        if (!result && result.Error() == Status::NoSpace()) {
            throw CapacityRejected{"Early load rejected before I/O: NoSpace"};
        }
        return ValueOrThrow<NotFoundError, UnhealthyError>(std::move(result));
    }, py::arg("pipeline"), py::arg("ids").noconvert(),
       py::arg("indexes").noconvert(), py::arg("addrs").noconvert(),
       py::arg("reservations"), py::arg("mixed_layer_load") = false);

    module.def("EarlyDump", [](Pipeline& pipeline, const py::buffer& ids,
                                const py::buffer& indexes, const py::buffer& addrs,
                                uintptr_t prerequisite, bool finalize) {
        auto task = LoadBinding::Describe<Pipeline>(ids, indexes, addrs);
        task.brief = "EarlyDump";
        task.finalizeBlockDump = finalize;
        task.prerequisiteHandle = prerequisite;
        auto* store = reinterpret_cast<StoreV1*>(pipeline.Self());
        py::gil_scoped_release release;
        auto result = store->Dump(std::move(task));
        if (!result && result.Error() == Status::NoSpace()) {
            throw CapacityRejected{"Early dump rejected before I/O: NoSpace"};
        }
        if (!result && result.Error() == Status::StoreUnhealthy()) { return Detail::TaskHandle{0}; }
        return ValueOrThrow<NotFoundError, UnhealthyError>(std::move(result));
    }, py::arg("pipeline"), py::arg("ids").noconvert(),
       py::arg("indexes").noconvert(), py::arg("addrs").noconvert(),
       py::arg("prerequisite") = 0, py::arg("finalize") = false);

    module.def("EarlyWaitDumpSources", [](Pipeline& pipeline, Detail::TaskHandle task) {
        if (task == 0) { return; }  // unhealthy submit accepted no source addresses
        auto* store = reinterpret_cast<StoreV1*>(pipeline.Self());
        py::gil_scoped_release release;
        auto status = store->WaitDumpSources(task);
        if (status.Failure()) { throw std::runtime_error(status.ToString()); }
    });

    // The synchronous binding keeps the Python Pipeline argument alive. Self()
    // returns its existing entry, including the native health wrapper.
    module.def("EarlyReservePrefix", [](py::object keeper, const py::buffer& ids, bool deferred) {
        auto& pipeline = keeper.cast<Pipeline&>();
        const auto info = ids.request(false);
        const auto* blocks = static_cast<const Detail::BlockId*>(info.ptr);
        const auto scale = sizeof(Detail::BlockId) / info.itemsize;
        const auto count = static_cast<size_t>(info.shape[0]) / scale;
        auto* store = reinterpret_cast<StoreV1*>(pipeline.Self());
        PrefixReservation result;
        {
            py::gil_scoped_release release;
            result = ValueOrThrow<NotFoundError, UnhealthyError>(
                deferred ? LoadBinding::Provider<UnhealthyError>(pipeline).ReserveDeferred(blocks, count)
                         : store->ReservePrefix(blocks, count));
            if (deferred && result.batch) {
                result.batch->SetHealthGuard([&pipeline] {
                    try { (void)LoadBinding::Provider(pipeline); return true; }
                    catch (...) { return false; }
                });
            }
        }
        try {
            py::dict out;
            out["deferred"] = deferred;
            out["handle"] = result.handle;
            out["total_hit_blocks"] = result.totalHitBlocks;
            out["remaining_l2_work"] = result.remainingL2Work;
            if (result.batch) {
                auto owned = std::make_unique<BoundBatch>();
                owned->pipeline = keeper;
                owned->batch = std::move(result.batch);
                out["batch"] = std::move(owned);
            }
            return out;
        } catch (...) {
            // No Python caller received ownership. Keep the exact pipeline
            // alive while returning its registered reservation on conversion
            // or allocation failure.
            py::gil_scoped_release release;
            store->ReleaseReservation(result.handle);
            throw;
        }
    }, py::arg("pipeline"), py::arg("ids").noconvert(), py::arg("deferred") = false);

    module.def("EarlyPrefetchReserved", [](Pipeline& pipeline, uint64_t handle) {
        auto* store = reinterpret_cast<StoreV1*>(pipeline.Self());
        PrefetchResult result;
        {
            py::gil_scoped_release release;
            result = ValueOrThrow<NotFoundError, UnhealthyError>(
                store->PrefetchReserved(handle));
        }
        py::dict out;
        out["l2_read_shards"] = result.l2ReadShards;
        out["l2_read_bytes"] = result.l2ReadBytes;
        out["coalesced_shards"] = result.coalescedShards;
        out["total_hit_blocks"] = result.totalHitBlocks;
        out["capacity_truncated"] = result.capacityTruncated;
        return out;
    }, py::arg("pipeline"), py::arg("handle"));

    module.def("EarlyReleaseReservation", [](Pipeline& pipeline, uint64_t handle) {
        auto* store = reinterpret_cast<StoreV1*>(pipeline.Self());
        py::gil_scoped_release release;
        store->ReleaseReservation(handle);
    }, py::arg("pipeline"), py::arg("handle"));
}

}  // namespace UC::PipelineStore::Early
#endif
