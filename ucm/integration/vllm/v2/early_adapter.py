"""Opt-in early and mixed entry point for the native vLLM V2 connector."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
)

from .connector_scheduler import UCMConnectorScheduler
from .connector_worker import UCMConnectorWorker
from .early_prefetch import EarlyConnectorScheduler
from .early_worker import EarlyConnectorWorker, EarlyPrefetchWorker, MixedConnectorWorker
from .kv_cache_spec import RestorePolicy
from .mixed import MixedConnectorScheduler
from .runtime import UCMRuntimeContext
from .ucm_connector import UCMConnector as BaseConnector

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


def _select_components(
    context: UCMRuntimeContext, scheduler_cls, failure_policy: str
) -> tuple[type[UCMConnectorScheduler], type[UCMConnectorWorker]]:
    config = context.launch_config
    store = config.get("store_config", {})
    enabled = config.get(
        "enable_early_prefetch", store.get("enable_early_prefetch", False)
    )
    if not isinstance(enabled, bool):
        raise TypeError("enable_early_prefetch must be a boolean")
    if not isinstance(config.get("use_prefetch", True), bool):
        raise TypeError("use_prefetch must be a boolean")

    if isinstance(scheduler_cls, type):
        scheduler_cls = f"{scheduler_cls.__module__}.{scheduler_cls.__qualname__}"
    mixed = scheduler_cls == "ucm.integration.vllm.v2.mixed_scheduler.MixedBatchScheduler"
    queued = scheduler_cls == "ucm.integration.vllm.v2.early_scheduler.EarlyScheduler"
    if not enabled or not context.use_prefetch:
        if queued:
            raise ValueError("READY scheduling requires early prefetch")
        if mixed:
            raise ValueError(
                "Mixed scheduling requires enable_early_prefetch and use_prefetch"
            )
        return UCMConnectorScheduler, UCMConnectorWorker

    layer_window = context.use_layerwise and all(
        group.restore_policy is RestorePolicy.FA for group in context.spec.groups
    )
    if queued:
        if not layer_window or failure_policy != "fail":
            raise ValueError("READY scheduling requires layerwise FA and fail policy")
        from .ready_connector import ReadyConnectorScheduler

        return ReadyConnectorScheduler, EarlyConnectorWorker
    if mixed:
        if not layer_window or failure_policy != "fail":
            raise ValueError("Mixed scheduling requires layerwise FA and fail policy")
        return MixedConnectorScheduler, MixedConnectorWorker
    return EarlyConnectorScheduler, (
        EarlyConnectorWorker if layer_window else EarlyPrefetchWorker
    )


class UCMConnector(BaseConnector):
    """Select the role implementation once and inherit V2's transfer lifecycle."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        # The official constructor eagerly creates a Store owner. Initializing
        # it and replacing it would leave two owners of the same resources.
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        policy = vllm_config.kv_transfer_config.kv_load_failure_policy
        if len(kv_cache_config.kv_cache_groups) > 1 and policy != "fail":
            raise ValueError(
                "UCM v2 multi-group KV cache requires kv_load_failure_policy='fail'"
            )
        self.context = UCMRuntimeContext.from_vllm_config(
            vllm_config, role, kv_cache_config
        )
        scheduler_cls, worker_cls = _select_components(
            self.context, vllm_config.scheduler_config.scheduler_cls, policy
        )
        self.connector_scheduler = None
        self.connector_worker = None
        if role == KVConnectorRole.SCHEDULER:
            # Keep the same recompute suffix as V2 for graph replay and drafts.
            graph = vllm_config.compilation_config.cudagraph_mode
            recompute = 1
            if (
                not vllm_config.model_config.enforce_eager
                and graph is not None
                and graph.has_full_cudagraphs()
            ):
                spec = vllm_config.speculative_config
                recompute = 2 + (spec.num_speculative_tokens if spec is not None else 0)
            self.connector_scheduler = scheduler_cls(
                self.context, recompute_tokens=recompute
            )
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = worker_cls(
                self.context,
                kv_cache_config,
                num_hidden_layers=vllm_config.model_config.hf_text_config.num_hidden_layers,
            )
