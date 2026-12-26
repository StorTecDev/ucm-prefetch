"""Opt-in synchronous vLLM scheduling with a separate SSD preparation queue."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler

from .ready_batch import BatchBudget
from .ready_connector import ReadyConnectorScheduler

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


class EarlyScheduler(Scheduler):
    """Admit only ready requests and minimize estimated TTFT on insertion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        connector = getattr(self.connector, "connector_scheduler", None)
        if not isinstance(connector, ReadyConnectorScheduler):
            raise TypeError("EarlyScheduler requires the early_adapter V2 connector")
        if (
            self.policy != SchedulingPolicy.FCFS
            or not isinstance(self.waiting, FCFSRequestQueue)
            or self.scheduler_config.async_scheduling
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
            raise ValueError("READY admission requires synchronous FCFS and full prefix hits")
        self._early = connector
        self._model_advanced = False
        connector.bind_queues(self._local_prefix, self._enqueue_ready)

    def _enqueue_ready(self, request: Request) -> None:
        queue = self.waiting
        assert isinstance(queue, FCFSRequestQueue)
        # Only current running work is observable. The engine retains
        # responsibility for actual placement, preemption and future decode.
        budget = BatchBudget(
            self.max_num_scheduled_tokens,
            self.max_num_running_reqs,
            tuple(max(1, r.num_tokens - r.num_computed_tokens) for r in self.running),
            self.scheduler_config.enable_chunked_prefill,
        )
        self._early.insert_ready(request, queue, budget=budget)
        if not self._is_blocked_waiting_status(request.status):
            self.deferred_waiting.discard(request)

    def add_request(self, request: Request) -> None:
        if request.resumable or request.has_encoder_inputs:
            raise ValueError("READY admission requires a fixed decoder prompt")
        super().add_request(request)

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._holds_kv_blocks(request):
            super()._enqueue_waiting_request(request)
            return
        self._early.park(request)
        self.deferred_waiting.add(request)

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        super()._preempt_request(request, timestamp, drop_stale_output)
        # vLLM prepends directly on preemption, bypassing the enqueue hook.
        # Its old local match expired when it released the HBM blocks.
        if self.waiting.peek_request() is not request:
            raise RuntimeError("Unexpected preemption queue order")
        self.waiting.pop_request()
        self._early.park(request)
        self.deferred_waiting.add(request)

    def get_request_counts(self) -> tuple[int, int]:
        running, waiting = super().get_request_counts()
        return running, waiting + len(self._early.preparing)

    def _local_prefix(self, request: Request) -> int:
        _, tokens, _, _ = self._get_local_prefix_cache_hit(request)
        return tokens - tokens % self.block_size

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self._pause_state == PauseState.UNPAUSED:
            idle = not (self.running or self.waiting or self.kv_holding_waiting)
            self._early.advance(idle=idle, model_advanced=self._model_advanced)
        output = super().schedule(throttle_prefills=throttle_prefills)
        # Only now has vLLM restored the skipped requests to its FCFS queue.
        self._model_advanced = bool(output.num_scheduled_tokens)
        self._early.repark_expired(self.waiting.remove_request)
        return output
