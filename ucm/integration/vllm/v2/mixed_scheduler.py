"""Opt-in vLLM scheduler extension for same-step V2 mixed admission."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler

from .mixed import MixedBudget, MixedConnectorScheduler

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.request_queue import RequestQueue


class _StepAllocations:
    """Observe successful token allocations without replaying model scheduling."""

    def __init__(self, manager, budget: MixedBudget):
        self._manager = manager
        self._budget = budget

    def __getattr__(self, name):
        return getattr(self._manager, name)

    def allocate_slots(self, request, num_new_tokens, **kwargs):
        blocks = self._manager.allocate_slots(request, num_new_tokens, **kwargs)
        if blocks is not None:
            self._budget.used += num_new_tokens
        return blocks


class MixedBatchScheduler(Scheduler):
    """Let vLLM try pending prefetches after exhausting the normal FCFS pass."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        scheduler = getattr(self.connector, "connector_scheduler", None)
        if not isinstance(scheduler, MixedConnectorScheduler):
            raise TypeError("MixedBatchScheduler requires V2 early prefetch")
        self._mixed = scheduler
        # Under these constraints allocated tokens equal scheduled tokens.
        # The native loop skips waiting admission on a preemption step.
        if (
            self.policy != SchedulingPolicy.FCFS
            or self.scheduler_config.async_scheduling
            or self.scheduler_config.long_prefill_token_threshold
            or self.vllm_config.speculative_config is not None
            or self.is_encoder_decoder
            or self.is_mm_encoder_only
            or self.need_mamba_block_aligned_split
            or self.prefix_replay_tokens
            or self.aux_output_connector is not None
            or self.cache_aware_window
            or self.kv_cache_manager.coordinator.enable_partial_hash_hits
            or self.use_pp
        ):
            raise ValueError(
                "Mixed scheduling requires synchronous FCFS with exact prefill accounting"
            )
        self._held = []
        self._normal_pass = True

    def _restore_held(self) -> None:
        for request in reversed(self._held):
            self.waiting.prepend_request(request)
        self._held.clear()

    def _next_waiting_queue(self, take_async_kv: bool) -> RequestQueue:
        queue = super()._next_waiting_queue(take_async_kv)
        if not self._normal_pass or queue is not self.waiting:
            return queue
        while queue:
            request = queue.peek_request()
            if not self._mixed.is_candidate(request) or request.has_encoder_inputs:
                return queue
            self._held.append(queue.pop_request())
        # Reinsert into the real queue so the original loop still owns
        # HBM matching, slot allocation, token limits and request lifecycle.
        self._normal_pass = False
        self._restore_held()
        self._mixed.budget.open_pass()
        return queue

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        budget = MixedBudget(
            min(
                self.max_num_scheduled_tokens,
                self.scheduler_config.max_num_batched_tokens,
            )
        )
        self._mixed.begin_step(budget)
        self._normal_pass = True
        manager = self.kv_cache_manager
        self.kv_cache_manager = _StepAllocations(manager, budget)
        try:
            return super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.kv_cache_manager = manager
            self._restore_held()
            self._mixed.end_step()
