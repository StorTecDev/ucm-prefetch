"""Same-step admission for partially prefetched full-attention prefixes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ucm.logger import init_logger

from .connector_scheduler import JobOperation
from .dispatch_planner import _build_shard_plans
from .early_prefetch import EarlyConnectorScheduler
from .kv_cache_spec import RestorePolicy
from .store_client import PreparedJob, StoreIOError, log_store_failure

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from .protocol import UCMConnectorMetadata, UCMDispatchPlan

logger = init_logger(__name__)


@dataclass
class MixedBudget:
    """Count actual allocations. The threshold opens the pass only once."""

    capacity: int
    used: int = 0
    supplementing: bool = False

    def open_pass(self) -> None:
        self.supplementing = 2 * self.used < self.capacity

    def fits(self, tokens: int) -> bool:
        return self.supplementing and 0 < tokens <= self.capacity - self.used


@dataclass(frozen=True)
class _Reservation:
    keys: tuple[bytes, ...]
    prefetch_id: int
    remaining: int


class MixedConnectorScheduler(EarlyConnectorScheduler):
    """Hold a native demand window from the tentative offer to dispatch."""

    budget: MixedBudget | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reservations: dict[str, _Reservation] = {}

    def begin_step(self, budget: MixedBudget) -> None:
        if self.budget is not None:
            raise RuntimeError("Nested mixed scheduling step")
        if not self.context.use_layerwise or set(self.groups_by_policy) != {
            RestorePolicy.FA
        }:
            raise ValueError(
                "Mixed scheduling requires layerwise full-attention groups"
            )
        self.prepare_waiting()
        self.budget = budget

    def end_step(self) -> None:
        self.budget = None
        for key in tuple(self._reservations):
            self._withdraw(key)

    def _withdraw(self, key: str) -> None:
        reservation = self._reservations.pop(key, None)
        if reservation is not None:
            self._store_scheduler.finish_load(reservation.keys, False)

    def request_finished(self, request_id: str) -> None:
        self._withdraw(str(request_id))
        super().request_finished(request_id)

    def is_candidate(self, request: Request) -> bool:
        state = self._request_states.get(str(request.request_id))
        if (
            state is None
            or state.request is not request
            or state.finished
            or state.num_preemptions != request.num_preemptions
            or state.num_tokens != request.num_tokens
            or state.prefetch_job_id is None
            or getattr(request, "resumable", False)
            or getattr(request, "prefix_cache_hit_limit", None) is not None
            or request.skip_reading_external_kv
            or request.has_encoder_inputs
            or request.num_computed_tokens
        ):
            return False
        job = self._pending_jobs.get(state.prefetch_job_id)
        return (
            job is not None
            and not job.failed
            and job.operation is JobOperation.PREFETCH
        )

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if (
            self.budget is None
            or not self.budget.supplementing
            or not self.is_candidate(request)
        ):
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        key = str(request.request_id)
        state = self._request_states[key]
        self._withdraw(key)
        hits, _ = self._match(state, num_computed_tokens)
        end = num_computed_tokens + hits
        remaining = request.num_tokens - end
        if not hits or not self.budget.fits(remaining):
            return None, False

        # Lookup keys are chunk-major, but Prepare/Finish must use exactly the
        # dispatcher's shard-major ordering, including partially local chunks.
        chunk = self.spec.chunk_size
        shards = _build_shard_plans(
            self.groups_by_policy[RestorePolicy.FA],
            state.chunk_hashes[num_computed_tokens // chunk : end // chunk],
            self.shards_by_group,
        )
        keys = tuple(k for shard in shards for k in shard.ucm_keys)
        pending = self._pending_jobs[state.prefetch_job_id]
        if not keys or set(pending.prepared_job.ucm_keys).isdisjoint(keys):
            return None, False
        try:
            self._store_scheduler.prepare_load(keys)
        except (StoreIOError, self._store_scheduler._proxy.UcmError) as exc:
            log_store_failure(
                logger,
                exc,
                "Mixed load reservation rejected for request %s",
                key,
                client=self._store_scheduler,
            )
            return None, False
        self._reservations[key] = _Reservation(keys, state.prefetch_job_id, remaining)
        return hits, False

    def _prepare_load_plan(
        self, request_id: str, plan: UCMDispatchPlan
    ) -> UCMDispatchPlan:
        reservation = self._reservations.get(request_id)
        if reservation is None:
            return super()._prepare_load_plan(request_id, plan)
        if plan.all_ucm_keys != reservation.keys:
            raise RuntimeError("Mixed demand keys changed after allocation")
        # Until metadata is complete no rank can own this job. Keeping the
        # tentative window here lets end_step undo a failed planner call.
        job = PreparedJob(self._allocate_job_id(), reservation.keys)
        return replace(plan, prepared_job=job)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMConnectorMetadata:
        for key, reservation in tuple(self._reservations.items()):
            tokens = scheduler_output.num_scheduled_tokens.get(key, 0)
            if not tokens:
                self._withdraw(key)
                continue
            state = self._request_states[key]
            if (
                tokens != reservation.remaining
                or scheduler_output.kv_connector_block_state is None
                or key not in scheduler_output.kv_connector_block_state.req_ids
                or not state.needs_load
                or state.prefetch_job_id != reservation.prefetch_id
                or state.num_preemptions != state.request.num_preemptions
            ):
                raise RuntimeError("Mixed candidate changed during scheduling")
        metadata = super().build_connector_meta(scheduler_output)
        for key in self._reservations:
            plans = metadata.requests[key].load_plans
            if len(plans) != 1 or plans[0].prepared_job is None:
                raise RuntimeError("Mixed candidate has no matching demand plan")
        for key in tuple(self._reservations):
            request = metadata.requests[key]
            job = request.load_plans[0].prepared_job
            self._track_prepared_job(job.job_id, JobOperation.LOAD, key, job.ucm_keys)
            del self._reservations[key]
            self._continuations.pop(key, None)
            metadata.requests[key] = replace(request, mixed=True)
        return metadata
