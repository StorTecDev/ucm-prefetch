"""Request-level early scheduling over the V2 store's prepare/finish windows."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .connector_scheduler import UCMConnectorScheduler

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from .protocol import UCMConnectorMetadata
    from .runtime import UCMRuntimeContext


@dataclass(frozen=True)
class _Offer:
    request_id: str
    entered: float
    tokens: int
    keys: tuple[bytes, ...]

    def priority(self, now: float) -> tuple[float, float, str]:
        # All shards use the same negotiated slot size. Dividing by bytes
        # would scale every waiting/work ratio by the same constant.
        ratio = 1 + (now - self.entered) / max(1, len(self.keys))
        return -ratio, self.entered, self.request_id


class EarlyConnectorScheduler(UCMConnectorScheduler):
    """Prepare waiting requests even when the engine's compute budget is full.

    Only the scheduler thread may negotiate windows. Worker IO, including
    prefetches spanning multiple model steps, stays on the V2 completion path.
    """

    def __init__(self, context: UCMRuntimeContext, *, recompute_tokens: int = 1):
        super().__init__(context, recompute_tokens=recompute_tokens)
        self._arrivals: dict[str, float] = {}
        self._continuations: dict[str, float] = {}

    def on_new_request(self, request: Request) -> None:
        key = str(request.request_id)
        if key in self._request_states:
            raise RuntimeError("Cannot reuse a request ID with outstanding V2 windows")
        super().on_new_request(request)
        if not request.skip_reading_external_kv:
            self._arrivals[key] = time.monotonic()

    def _offer(self, key: str, entered: float) -> _Offer | None:
        state = self._request_states[key]
        if state.finished or state.request.skip_reading_external_kv:
            return None
        self._refresh_attempt(state)
        tokens, keys = self._match(state, state.request.num_computed_tokens)
        if not keys:
            return None
        return _Offer(key, entered, tokens, keys)

    def prepare_waiting(self) -> None:
        """Freeze each HRRN round and backfill while older jobs are in flight."""
        if not self._arrivals and not self._continuations:
            return
        # A partial acceptance must not demote an existing request to the
        # newest HRRN round. Re-query after publication because resident keys
        # and the remaining external prefix can both change across steps.
        offers = []
        for key, entered in tuple(self._continuations.items()):
            if self._request_states[key].prefetch_job_id is not None:
                continue
            offer = self._offer(key, entered)
            if offer is None:
                del self._continuations[key]
            else:
                offers.append(offer)
        now = time.monotonic()
        new_offers = (self._offer(k, t) for k, t in self._arrivals.items())
        offers.extend(
            sorted((o for o in new_offers if o), key=lambda o: o.priority(now))
        )
        self._arrivals.clear()
        for offer in offers:
            key = offer.request_id
            if self._prepare_prefetch(key, offer.keys, offer.tokens):
                self._continuations[key] = offer.entered
            else:
                # Zero acceptance can also mean shared in-flight data.
                # Leave demand loading available instead of spinning for quota.
                self._continuations.pop(key, None)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if self._arrivals:
            self.prepare_waiting()
        key = str(request.request_id)
        state = self._request_states[key]
        if state.prefetch_job_id is not None:
            return None, False
        if key in self._continuations:
            self.prepare_waiting()
            if state.prefetch_job_id is not None:
                return None, False
        self._refresh_attempt(state)
        # The early lookup is speculative. Only this lookup has the engine's
        # actual local prefix and may contribute tokens to an allocation.
        hits, _ = self._match(state, num_computed_tokens)
        return hits, hits > 0 and not self.context.use_layerwise

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMConnectorMetadata:
        self.prepare_waiting()
        order = tuple(
            job.request_id for job in self._undispatched_prefetch_jobs.values()
        )
        metadata = super().build_connector_meta(scheduler_output)
        # vLLM's scheduled IDs are a set. A mixed request already present in
        # metadata must not accidentally acquire that set's dispatch order.
        if order:
            jobs = {key: metadata.requests.pop(key) for key in order}
            metadata.requests.update(jobs)
        return metadata

    def request_finished(self, request_id: str) -> None:
        self._arrivals.pop(str(request_id), None)
        self._continuations.pop(str(request_id), None)
        super().request_finished(request_id)
