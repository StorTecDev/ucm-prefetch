"""Event-driven SSD preparation for the opt-in READY scheduler."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from heapq import nsmallest
from itertools import chain, count, islice
from typing import TYPE_CHECKING

from .early_prefetch import _MAX_RETRIES_PER_STEP, EarlyConnectorScheduler
from .kv_cache_spec import RestorePolicy

if TYPE_CHECKING:
    from collections import deque
    from collections.abc import Callable, Iterable

    from vllm.v1.request import Request

    from .connector_scheduler import PendingJob, RequestState
    from .early_prefetch import _Offer
    from .protocol import UCMDispatchPlan

logger = logging.getLogger(__name__)


def _minimum_mean_ttft_position(waiting: Iterable[int | None], incoming: int) -> int:
    """Minimize estimated mean TTFT with one stable insertion.

    Args:
        waiting: Estimated service costs in READY order, with None marking
            a request whose bypass budget is exhausted.
        incoming: Estimated service cost of the newly eligible request.

    Returns:
        The minimum-cost insertion index closest to the tail.
    """
    # Elapsed waits and the common divisor cancel. With serial service,
    # crossing one request delays the newcomer by its cost and saves that
    # request the newcomer's cost. Prefix sums cover all gaps in one pass.
    delta = best_delta = position = 0
    for index, cost in enumerate(waiting, start=1):
        if cost is None:
            # All earlier gaps are illegal. The prefix contributes the same
            # cost to every remaining gap, so restart at this boundary.
            delta = best_delta = 0
            position = index
            continue
        delta += cost - incoming
        if delta <= best_delta:
            best_delta = delta
            position = index
    return position


@dataclass(frozen=True)
class _ReadyPrefix:
    """A snapshot of the local prefix followed by protected L1 chunks."""

    attempt: int
    local: int
    end: int
    remaining_tokens: int
    # Tickets never retain a request or its KV. A new attempt must not
    # refund a committed bypass from a previous use of the same request ID.
    ticket: object = field(default_factory=object, repr=False, compare=False)
    bypasses: set[object] = field(default_factory=set, repr=False, compare=False)


class ReadyConnectorScheduler(EarlyConnectorScheduler):
    """Keep storage admission on the scheduler thread and out of demand probes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_bypasses = self.context.launch_config.get("early_ready_max_bypasses", 8)
        if type(self.max_bypasses) is not int or self.max_bypasses < 1:
            raise ValueError("early_ready_max_bypasses must be a positive integer")
        self.preparing: dict[str, Request] = {}
        self._ready: dict[str, _ReadyPrefix] = {}
        self._expired: dict[str, Request] = {}
        self._refreshing: dict[str, _ReadyPrefix] = {}
        self._entered: dict[str, float] = {}
        self._enqueue: Callable[[Request], None] | None = None
        self._completed: set[str] = set()
        self._sequence = count()
        self._turn: dict[str, int] = {}
        self._local_prefix: Callable[[Request], int] | None = None

    def bind_queues(
        self, local_prefix: Callable[[Request], int], enqueue: Callable[[Request], None]
    ) -> None:
        """Bind the two native FCFS hooks on the scheduler thread."""
        self._local_prefix = local_prefix
        self._enqueue = enqueue

    def park(self, request: Request) -> None:
        """Register a new or preempted attempt without touching the Store."""
        key = str(request.request_id)
        if key in self.preparing or key in self._ready:
            raise RuntimeError("Duplicate waiting request")
        self.preparing[key] = request
        self._entered[key] = self._arrivals.setdefault(key, time.monotonic())

    def _preparation_prefix(self, state: RequestState) -> int:
        assert self._local_prefix is not None
        # Once an unpinned HBM prediction has expired, protect the prefix
        # from the start. Another eviction cannot force a second round.
        if str(state.request.request_id) in self._refreshing:
            return 0
        return self._local_prefix(state.request)

    def _prepare_for_dispatch(self) -> None:
        # Decisions must be visible before vLLM admits requests. Metadata
        # construction only dispatches the jobs already granted by advance().
        pass

    def _repin_prefetch(self, job: PendingJob) -> None:
        super()._repin_prefetch(job)
        key = job.request_id
        state = self._request_states.get(key)
        # The parent has closed the Store windows and retired all parts of
        # this callback. Multiple ranks/parts must cause just one recheck.
        if (
            state is None
            or state.finished
            or key not in self.preparing
            or state.prefetch_job_id is not None
        ):
            return
        end = self._prefetch_ends.get(key)
        if state.prefetch_failed:
            self._publish(key, state.hbm_hit_tokens, state.hbm_hit_tokens)
        elif (
            end is not None
            and state.num_preemptions == state.request.num_preemptions
            and self._covered(state, end)
        ):
            self._stop_waiting(key)
            self._publish(key, state.hbm_hit_tokens, end)
        else:
            self._completed.add(key)

    def _take_retries(self) -> set[str]:
        if not self._retry_available():
            return set()
        # Deferral moves a waiter to the back of the notification map, but
        # never changes its original turn. Apply the cap after selection.
        eligible = (
            key for key, waiter in self._capacity_waiters.items()
            if self._can_retry(key, waiter)
        )
        return set(nsmallest(_MAX_RETRIES_PER_STEP, eligible, key=self._turn.__getitem__))

    def _resume_turns(self, retries: set[str]) -> tuple[tuple[str, float], ...]:
        # Readiness changes are sparse. Revisit only the signalled turns in
        # frozen HRRN order, without walking every outstanding producer.
        changed = self._completed | retries
        self._completed.clear()
        return tuple(
            (key, self._continuations[key])
            for key in sorted(changed, key=self._turn.__getitem__)
            if key in self._continuations
        )

    def _publish(self, key: str, local: int, end: int) -> None:
        state = self._request_states[key]
        if state.prefetch_job_id is not None or state.finished:
            raise RuntimeError("Cannot publish an unfinished or retired prefetch")
        assert self._enqueue is not None
        request = self.preparing.pop(key)
        # A common per-token time scale cancels in the comparison. Freeze
        # the estimate here so insertion never reprobes HBM or the Store.
        self._ready[key] = _ReadyPrefix(
            request.num_preemptions, local, end, max(1, state.num_tokens - end)
        )
        previous = self._refreshing.pop(key, None)
        if previous is not None:
            self._ready[key].bypasses.update(previous.bypasses)
        self._enqueue(request)
        self._turn.pop(key, None)
        self._completed.discard(key)

    def ready_position(self, request: Request, waiting: Iterable[Request]) -> int:
        """Select a gap using only the current READY snapshots."""
        entries = (self._ready[str(queued.request_id)] for queued in waiting)
        costs = (
            entry.remaining_tokens if len(entry.bypasses) < self.max_bypasses else None
            for entry in entries
        )
        return _minimum_mean_ttft_position(
            costs, self._ready[str(request.request_id)].remaining_tokens
        )

    def insert_ready(self, request: Request, waiting: deque[Request]) -> None:
        """Insert at the best legal gap and reserve each actual crossing."""
        position = self.ready_position(request, waiting)
        crossed = len(waiting) - position
        ticket = self._ready[str(request.request_id)].ticket
        waiting.insert(position, request)
        # Several completions can arrive before the next allocation. Reserve
        # immediately so they cannot all spend the last bypass of one request.
        for queued in islice(reversed(waiting), crossed):
            self._ready[str(queued.request_id)].bypasses.add(ticket)

    def _covered(self, state: RequestState, end: int) -> bool:
        chunk = self.spec.chunk_size
        hashes = state.chunk_hashes[state.hbm_hit_tokens // chunk:end // chunk]
        required = self._lookup_keys(hashes, RestorePolicy.FA)
        held = self._resident_windows.get(str(state.request.request_id), ())
        return bool(required) and set(required).issubset(held)

    def _hold_resident(self, key: str, tokens: int) -> None:
        super()._hold_resident(key, tokens)
        state = self._request_states[key]
        local = state.hbm_hit_tokens
        if self._covered(state, local + tokens):
            self._publish(key, local, local + tokens)
        elif key not in self._capacity_waiters:
            self._defer(key, self._resident_since[key], refused=True)

    def _offer(self, key: str, entered: float, *, rank: bool = False) -> _Offer | None:
        state = self._request_states[key]
        if state.request.skip_reading_external_kv:
            self._refresh_attempt(state)
            self._publish(key, 0, 0)
            return None
        offer = super()._offer(key, entered, rank=rank)
        if offer is None and key not in self._ready:
            if key in self._capacity_waiters:
                self._turn.setdefault(key, next(self._sequence))
            else:
                # No external hit: computation needs no storage dependency.
                self._publish(key, state.hbm_hit_tokens, state.hbm_hit_tokens)
        return offer

    def _protect_mixed_hits(self, offer: _Offer) -> None:
        # On a refresh, pinning an old suffix outside the largest possible
        # prefix could take the last slot from the missing leading chunk.
        # Lookup keys are chunk-major. Only trim the speculative pin list,
        # keeping the original offer for HRRN, grants and completion.
        if offer.request_id in self._refreshing and len(offer.keys) > self._prefetch_budget:
            prefix = tuple(islice(dict.fromkeys(offer.keys), self._prefetch_budget))
            offer = replace(offer, keys=prefix)
        super()._protect_mixed_hits(offer)

    def _admit_offer(self, offer: _Offer, *, retry: bool = False) -> None:
        key = offer.request_id
        self._turn.setdefault(key, next(self._sequence))
        super()._admit_offer(offer, retry=retry)
        if (
            self._request_states[key].prefetch_job_id is None
            and key not in self._capacity_waiters
        ):
            # Prepare failed before any grant. Preserve V2's recompute path.
            self._release_resident(key)
            local = self._request_states[key].hbm_hit_tokens
            self._publish(key, local, local)

    def advance(self, *, idle: bool) -> None:
        """Publish only complete protected ranges or explicit recompute plans.

        Args:
            idle: No other request can release capacity through computation.
        """
        if not self.preparing:
            return
        if not self._cache_windows or not self._prefetch_budget:
            raise ValueError("READY scheduling requires Cache and Posix with a prefetch window")
        if self._arrivals or self._completed or self._retry_available():
            self.prepare_waiting(retry_capacity=True)

        if (
            idle
            and not self._ready
            and self._capacity_waiters
            and not self._pending_jobs
            and not self._arrivals
            and not self._retry_available()
        ):
            # An oversized prefix or mutually pinned partial grants can fill
            # the window with no producer left. Never demand-read missing SSD
            # slots on the compute path. Consume the longest pinned prefix.
            key = min(self._capacity_waiters, key=self._turn.__getitem__)
            state = self._request_states[key]
            local = self._preparation_prefix(state)
            chunk = self.spec.chunk_size
            limit = max(0, state.num_tokens - self._recompute_tokens) // chunk
            # A local hit may end inside the first external chunk.
            end = local // chunk * chunk
            held = set(self._resident_windows.get(key, ()))
            for block in state.chunk_hashes[local // chunk:limit]:
                if not held.issuperset(self._lookup_keys((block,), RestorePolicy.FA)):
                    break
                end += chunk
            end = max(local, end)
            self._stop_waiting(key)
            logger.warning("READY capacity stall: recompute beyond %d tokens", end)
            self._publish(key, local, end)

    def _withdraw(self, key: str) -> _ReadyPrefix:
        prefix = self._ready.pop(key)
        # A withdrawn insertion never reached allocation. Preserve crossings
        # already charged to this attempt, but refund its own unused ticket.
        for entry in chain(self._ready.values(), self._refreshing.values()):
            entry.bypasses.discard(prefix.ticket)
        return prefix

    def repark_expired(self, remove: Callable[[Request], None]) -> None:
        """Return deferred requests with stale HBM predictions to preparation.

        Args:
            remove: Remove one request from the restored FCFS waiting queue.
        """
        for key, request in self._expired.items():
            remove(request)
            self._refreshing[key] = self._withdraw(key)
            # There was no allocation or LOAD. Holding the unusable suffix
            # could exhaust the window before the gap can be filled.
            self._release_resident(key)
            self.preparing[key] = request
            self._arrivals[key] = self._entered[key]
        self._expired.clear()

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        key = str(request.request_id)
        prefix = self._ready[key]
        if prefix.attempt != request.num_preemptions:
            raise RuntimeError("Stale READY prefix")
        state = self._request_states[key]
        state.hbm_hit_tokens = num_computed_tokens
        if request.skip_reading_external_kv or state.prefetch_failed:
            return 0, False
        if num_computed_tokens < prefix.local:
            # A shorter local match leaves a hole before the protected
            # suffix. Defer without doing Store IO inside the demand probe.
            self._expired[key] = request
            logger.info(
                "READY request %s rechecking HBM prefix at allocation (%d -> %d)",
                key, prefix.local, num_computed_tokens,
            )
            return None, False
        tokens = prefix.end - num_computed_tokens
        return (tokens if tokens > self.load_threshold_tokens else 0), False

    def _prepare_load_plan(
        self, request_id: str, plan: UCMDispatchPlan
    ) -> UCMDispatchPlan:
        # A change in the HBM prefix can shorten but never extend the grant.
        held = self._resident_windows.get(request_id, ())
        if not set(plan.all_ucm_keys).issubset(held):
            raise RuntimeError("READY load exceeds its protected prefix")
        return super()._prepare_load_plan(request_id, plan)

    def update_state_after_alloc(self, request: Request, num_external_tokens: int) -> None:
        super().update_state_after_alloc(request, num_external_tokens)
        key = str(request.request_id)
        self._ready.pop(key, None)
        self._entered.pop(key, None)

    def request_finished(self, request_id: str) -> None:
        key = str(request_id)
        self.preparing.pop(key, None)
        self._expired.pop(key, None)
        self._refreshing.pop(key, None)
        self._entered.pop(key, None)
        if key in self._ready:
            self._withdraw(key)
        self._completed.discard(key)
        self._turn.pop(key, None)
        super().request_finished(key)

    def shutdown(self) -> None:
        self._local_prefix = None
        self._enqueue = None
        self._ready.clear()
        self._expired.clear()
        self._refreshing.clear()
        self._entered.clear()
        self.preparing.clear()
        self._turn.clear()
        self._completed.clear()
        super().shutdown()
