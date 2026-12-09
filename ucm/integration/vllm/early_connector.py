"""Thin Early extensions of the native direct and layerwise connectors."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

from .early_config import normalize_early_config
from .early_lookup import LookupContext, current_lookup
from .early_mixed_match import MixedMatch
from .early_prefetch import EarlyScheduler, EarlyWorker
from .ucm_connector import (
    KVConnectorRole,
    UCMConnectorMetadata,
    UCMCPConnector,
    UCMDirectConnector,
    UCMLayerWiseConnector,
    _get_store_io_sizes,
    logger,
)


@dataclass
class EarlyConnectorMetadata(UCMConnectorMetadata):
    early_keys: dict[str, str] = field(default_factory=dict)
    early_owners: dict[str, dict] = field(default_factory=dict)


class _EarlyConnectorMixin:
    _defer_scheduler_store = True

    def _load_launch_config(self, kv_transfer_config):
        # Layerwise initialization consumes store options inside super().__init__.
        # Both roles must normalize before that code or any store/owner setup.
        return normalize_early_config(super()._load_launch_config(kv_transfer_config))

    def _create_store(self, kv_cache_layout, cpu_affinity_cores=None):
        """Validate Early disk lengths before any native resource is created.

        Args:
            kv_cache_layout: Materialized worker layout, or None for a scheduler.
            cpu_affinity_cores: Optional native worker CPU affinity.

        Returns:
            The native Early pipeline using the normalized Early store options.
        """
        from .early_storage_layout import validate_packed_config, validate_packed_layers

        config = self.connector_configs[0]["ucm_connector_config"]
        if config.get("cache_full_block_dump", False):
            if (
                not self.launch_config.get("use_layerwise", True)
                or self.blocks_per_chunk != 1
            ):
                raise ValueError(
                    "cache_full_block_dump requires layerwise mode and one block per chunk; "
                    "for Direct or multi-block chunks, set cache_full_block_dump=false "
                    "and cache_dump_capacity_policy='spill' together"
                )
            pp_size = (
                kv_cache_layout.pp_size
                if kv_cache_layout is not None
                else self._vllm_config.parallel_config.pipeline_parallel_size
            )
            if pp_size != 1:
                raise ValueError(
                    "cache_full_block_dump does not support pipeline parallelism; "
                    "set cache_full_block_dump=false and cache_dump_capacity_policy='spill' together"
                )
        lengths = validate_packed_config(config)
        self._early_disk_block_bytes = sum(lengths) if lengths is not None else None
        if lengths is not None and kv_cache_layout is not None:
            shard, _ = _get_store_io_sizes(
                kv_cache_layout.shard_size * self.blocks_per_chunk,
                kv_cache_layout.block_size * self.blocks_per_chunk,
            )
            validate_packed_layers(
                dict(
                    config,
                    shard_size=shard,
                    tensor_size_list=kv_cache_layout.tensor_size_list
                    * self.blocks_per_chunk,
                ),
                kv_cache_layout,
                layerwise=self.use_layerwise,
                blocks_per_chunk=self.blocks_per_chunk,
            )
        return super()._create_store(kv_cache_layout, cpu_affinity_cores)

    def _publish_block_size(self, block_size):
        """Publish actual disk bytes so scheduler GC uses the fixed data budget.

        Args:
            block_size: Original uniform block size when compact disk layout is off.
        """
        return super()._publish_block_size(
            getattr(self, "_early_disk_block_bytes", None) or block_size
        )

    def _lookup_context(self):
        context = current_lookup.get()
        return context if context is not None and context.connector is self else None

    @property
    def enable_record_traces(self):
        # Early records once per instance. Suppress the native inline trace
        # only while that same connector consumes the prepared result.
        return self._early_record_traces and self._lookup_context() is None

    @enable_record_traces.setter
    def enable_record_traces(self, enabled):
        # Retain the value assigned by native Config initialization.
        self._early_record_traces = enabled

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        connector = self.connector_configs[0]
        name = connector["ucm_connector_name"]
        module_path = connector.get("ucm_connector_module_path")
        if name != "UcmPipelineStore" or module_path not in (
            None,
            "ucm.store.pipeline.connector",
        ):
            raise ValueError("Early requires the native UcmPipelineStore")
        connector["ucm_connector_name"] = "EarlyPipelineStore"
        connector["ucm_connector_module_path"] = "ucm.store.pipeline.early_connector"
        if role == KVConnectorRole.SCHEDULER:
            self.store = self._create_store(None)
        self._early = (
            EarlyScheduler(self) if role == KVConnectorRole.SCHEDULER else None
        )
        logger.info(
            "UCM_EARLY enabled role=%s dp=%s tp=%s share_identity=%s "
            "policy=hrrn lookup_workers=4 data_workers=1 work_unit=shard "
            "connector=%s source=%s",
            role,
            vllm_config.parallel_config.data_parallel_index,
            self.tp_size,
            self.unique_id,
            type(self).__name__,
            __file__,
        )

    def on_new_request(self, request):
        super().on_new_request(request)
        self._early.submit(request)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        assert num_computed_tokens % self.block_size == 0
        job = self._early.probe(request)
        hbm_only = False
        if job is not None and job.state in ("PENDING", "CANCELLED"):
            # Native APC deliberately leaves the last token for logits and
            # rounds down to full blocks. Prefer its <= one-block recompute
            # over waiting for optional external KV when this maximum is met.
            # Aligned prompts can NEVER get their whole length from APC.
            max_hbm_tokens = (
                (request.num_tokens - 1) // self.block_size * self.block_size
            )
            # Saved IDs are needed by native dump metadata. Never synchronously
            # repeat a still-running background hash just to bypass PENDING.
            if num_computed_tokens >= max_hbm_tokens and job.blocks is not None:
                if job.state != "CANCELLED":
                    self._early.cancel_unused(job)
                    logger.info(
                        "UCM_EARLY hbm_sufficient key=%s request=%s hbm_tokens=%s "
                        "tokens=%s ns=%s",
                        job.key,
                        request.request_id,
                        num_computed_tokens,
                        request.num_tokens,
                        time.monotonic_ns(),
                    )
                hbm_only = True
        if job is not None and job.state == "PENDING":
            job.pending_probes += 1
            if job.first_pending_ns is None:
                job.first_pending_ns = time.monotonic_ns()
            return None, False
        return self._get_prepared_matched_tokens(
            request, num_computed_tokens, job, hbm_only=hbm_only
        )

    def has_protected_consumption(self, request):
        """Exclude fallback loads from a task requiring protected native handles."""
        with self._early.lock:
            job = self._early.jobs.get(request.request_id)
            meta = self.requests_meta.get(request.request_id)
            if (job is None or not self._early.valid(job, request)
                    or job.state != "READY" or not job.owner or job.grant <= 0
                    or job.expected is None or meta is None):
                return False
            expected = tuple(meta.ucm_block_ids[
                meta.hbm_hit_block_num * self.cp_world_size:
                meta.total_hit_block_num * self.cp_world_size
            ])
            return (expected == job.expected
                    and meta.total_hit_block_num * self.cp_world_size <= job.hit)

    def prepare_mixed_match(self, request):
        """Select a protected offer without waiting or publishing model metadata."""
        if (getattr(self, "launch_config", {}).get("enable_early_mixed_batch") is not True
                or not self.use_layerwise or self.use_request_async_load
                or self.cp_world_size != 1):
            return None
        with self._early.lock:
            job = self._early.probe(request)
            if (job is None or job.state not in ("PENDING", "READY") or job.dispatched
                    or job.mixed_offer is None or job.mixed_context is not None):
                return None
            return MixedMatch(self, request, job)

    def _get_prepared_matched_tokens(
        self, request, num_computed_tokens, job, *, hbm_only=False, protected_hit=None
    ):
        started_ns = time.monotonic_ns()
        context = LookupContext(
            self,
            request,
            job,
            num_computed_tokens // self.block_size * self.cp_world_size,
            hbm_only,
            protected_hit,
        )
        token = current_lookup.set(context)
        try:
            result = super().get_num_new_matched_tokens(request, num_computed_tokens)
            if job is not None:
                job.match_calls += 1
                job.hbm_tokens, job.external_tokens = num_computed_tokens, result[0]
            if (
                job is not None
                and job.owner
                and (job.state == "READY" or protected_hit is not None)
                and not job.dispatched
            ):
                meta = self.requests_meta.get(request.request_id)
                job.expected = (
                    ()
                    if meta is None
                    else tuple(
                        meta.ucm_block_ids[
                            meta.hbm_hit_block_num
                            * self.cp_world_size : meta.total_hit_block_num
                            * self.cp_world_size
                        ]
                    )
                )
            return result
        finally:
            current_lookup.reset(token)
            if job is not None:
                job.match_ns += time.monotonic_ns() - started_ns

    def _bind_request_block_hasher(self):
        super()._bind_request_block_hasher()
        if self._role == KVConnectorRole.SCHEDULER:
            self._native_request_block_hasher = self.request_block_hasher
            self.request_block_hasher = self._early_request_block_hasher

    def _early_request_block_hasher(self, request):
        context = self._lookup_context()
        if context is None or request is not context.request:
            return self._native_request_block_hasher(request)
        job = context.job
        blocks = job.blocks if job is not None else None
        if blocks is None:
            blocks = self._native_request_block_hasher(request)
            if job is not None:
                job.blocks = blocks
        self._early.trace_request(
            context.request, blocks, enabled=self._early_record_traces
        )
        return blocks

    def _prefetch_direct_hit_key_hotness(self, hbm_hit_block_ids, all_hit_block_ids):
        context = self._lookup_context()
        if context is not None and context.job is not None:
            if (context.hbm_only or context.job.state == "READY"
                    or context.protected_hit is not None):
                return
        return super()._prefetch_direct_hit_key_hotness(
            hbm_hit_block_ids, all_hit_block_ids
        )

    def build_connector_meta(self, scheduler_output):
        metadata = super().build_connector_meta(scheduler_output)
        for request_id in metadata.preempted_req_ids:
            self._early.finish(request_id, cancelled=True)
        keys = self._early.scheduled(
            metadata.request_meta, scheduler_output.num_scheduled_tokens
        )
        return EarlyConnectorMetadata(
            **vars(metadata),
            early_keys=keys,
            early_owners=self._early.owner_metadata(keys),
        )

    def request_finished(self, request, block_ids):
        status = str(request.status.name)
        cancelled = "ABORT" in status or "ERROR" in status
        self._early.finish(request, cancelled=cancelled)
        result = super().request_finished(request, block_ids)
        self.store.release_lookup_leases(request.request_id, cancelled=cancelled)
        return result

    def register_kv_caches(self, kv_caches):
        super().register_kv_caches(kv_caches)
        self._early = EarlyWorker(self)

    def bind_connector_metadata(self, connector_metadata):
        super().bind_connector_metadata(connector_metadata)
        self._early.bind(connector_metadata)

    def handle_preemptions(self, kv_connector_metadata):
        super().handle_preemptions(kv_connector_metadata)
        request_ids = (
            kv_connector_metadata
            if isinstance(kv_connector_metadata, set)
            else getattr(kv_connector_metadata, "preempted_req_ids", set())
        )
        if request_ids:
            self._early.finished(request_ids)

    def start_load_kv(self, forward_context, **kwargs):
        self._early.owner_protocol.check()
        super().start_load_kv(forward_context, **kwargs)
        if not self.use_layerwise:
            self._early_load_completed(
                {
                    request_id
                    for request_id, meta in self._get_connector_metadata().request_meta.items()
                    if not meta.load_async
                }
            )

    def _early_load_completed(self, request_ids):
        if self._early.owner_protocol.fatal:
            return
        # v0.8.0 records direct-load failures in worker metadata; the
        # layerwise-only _failure_req_ids field is not present on direct workers.
        completed = set(request_ids)
        failed = completed & self._connector_worker_meta.load_failed_reqs
        if failed:
            self._early.loaded(failed, reason="load_failure")
        if completed - failed:
            self._early.loaded(completed - failed)

    def wait_for_layer_load(self, layer_name):
        self._early.owner_protocol.check()
        super().wait_for_layer_load(layer_name)
        if self.use_layerwise and self.has_connector_metadata():
            if self._failure_req_ids:
                self._early.loaded(self._failure_req_ids, reason="load_failure")
            if self.layer_name_to_id[layer_name] == self.layer_ids[-1]:
                self._early.loaded(self._get_connector_metadata().request_meta)

    def get_finished(self, finished_req_ids):
        result = super().get_finished(finished_req_ids)
        completed = result[1] or set()
        if completed:
            # Failure completion can unblock the scheduler without proving drain.
            # The Store fences unknown I/O before this release is considered.
            self._early_load_completed(completed)
        self._early.finished(set(finished_req_ids) | completed)
        return result

    def shutdown(self):
        fenced = False
        try:
            if self._early is not None:
                early, self._early = self._early, None
                early.close()
                fenced = bool(
                    getattr(getattr(early, "owner_protocol", None), "fatal", None)
                )
        finally:
            if not fenced:
                super().shutdown()


class EarlyDirectConnector(_EarlyConnectorMixin, UCMDirectConnector):

    def shutdown(self):
        early = self._early
        if early is not None and self._role == KVConnectorRole.WORKER:
            for request_id, pending in list(self._pending_load_tasks.items()):
                if early.owner_protocol.fatal:
                    break
                try:
                    # Normal polling stops during shutdown; retain pins until Wait.
                    self._rank_consistency.wait_load(pending.task)
                except Exception as error:
                    early.owner_protocol.poison(
                        f"async load shutdown drain unproven: {type(error).__name__}: {error}"
                    )
                    break
                self._pending_load_tasks.pop(request_id)
                self._early_load_completed({request_id})
        super().shutdown()


class EarlyLayerWiseConnector(_EarlyConnectorMixin, UCMLayerWiseConnector):
    pass


class EarlyCPConnector(_EarlyConnectorMixin, UCMCPConnector):
    """Share one owner across all PCP consumers of the selected KV layout."""

    _defer_cp_scheduler_store = True
    _early_cp_owner_supported = True

    def __init__(self, vllm_config, role, kv_cache_config=None):
        parallel = vllm_config.parallel_config
        if (
            parallel.decode_context_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or not vllm_config.model_config.is_deepseek_mla
        ):
            raise ValueError(
                "Early PCP requires MLA, decode_context_parallel_size=1 "
                "and pipeline_parallel_size=1"
            )
        super().__init__(vllm_config, role, kv_cache_config)

    def _load_launch_config(self, kv_transfer_config):
        config = super()._load_launch_config(kv_transfer_config)
        if not config.get("use_layerwise", True):
            raise ValueError("Early PCP requires use_layerwise=true")
        return config

    def bind_connector_metadata(self, connector_metadata):
        if getattr(self, "pcp_kv_cache_layout", "sharded") == "replicated":
            # CP already owns an isolated copy, including its writer decision.
            # Bind consumer receipts to that same copy instead of cloning the
            # full request graph again just to preserve the unsliced prefix.
            UCMCPConnector.bind_connector_metadata(self, connector_metadata)
            metadata = self._get_connector_metadata()
            for ticket in metadata.early_owners.values():
                ticket["expected"] = tuple(ticket["expected"])
            self._early.bind(metadata)
            return
        # Owner pins cover the global prefix. Sharded consumers acknowledge
        # their native slice; replicated consumers must finish the full prefix.
        metadata = copy.deepcopy(connector_metadata)
        for ticket in metadata.early_owners.values():
            ticket["expected"] = tuple(ticket["expected"])[
                self.current_rank :: self.cp_world_size
            ]
        super().bind_connector_metadata(metadata)
