"""Request-level early scheduling over the V2 store's prepare/finish windows."""

from __future__ import annotations

import logging
import math
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ucm.logger import init_logger

from .connector_scheduler import JobOperation, RequestState, UCMConnectorScheduler
from .dispatch_planner import _build_shard_plans
from .early_lookup import PrefixObserver, PrefixReadLeases, scoring_keys
from .kv_cache_spec import RestorePolicy
from .store_client import StoreIOError, log_store_failure

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from .protocol import UCMConnectorMetadata, UCMDispatchPlan
    from .runtime import UCMRuntimeContext, UCMStorageHandshake


logger = init_logger(__name__)

_MAX_RETRIES_PER_STEP = 8


@dataclass(frozen=True)
class _Offer:
    request_id: str
    entered: float
    tokens: int
    keys: tuple[bytes, ...]
    lower_keys: tuple[bytes, ...] | None = None

    def priority(self, now: float) -> tuple[float, float, str]:
        # Lookup excludes published L1 hits. An open window prevents duplicate
        # reads but its producer may still be filling the block. Without a
        # reliable observation, charge the entire matched prefix.
        work = len(self.keys if self.lower_keys is None else self.lower_keys)
        ratio = 1 + (now - self.entered) / max(1, work)
        return -ratio, self.entered, self.request_id


@dataclass(frozen=True)
class _CapacityWaiter:
    entered: float
    generation: int
    preemptions: int
    continuation: bool


class EarlyConnectorScheduler(UCMConnectorScheduler):
    """Prepare waiting requests even when the engine's compute budget is full.

    Only the scheduler thread may negotiate windows. Worker IO, including
    prefetches spanning multiple model steps, stays on the V2 completion path.
    """

    def __init__(self, context: UCMRuntimeContext, *, recompute_tokens: int = 1):
        super().__init__(context, recompute_tokens=recompute_tokens)
        self._arrivals: dict[str, float] = {}
        self._continuations: dict[str, float] = {}
        self._capacity_waiters: OrderedDict[str, _CapacityWaiter] = OrderedDict()
        self._capacity_generation = 0
        self._retry_enabled = self.context.use_prefetch
        self._deferrals = 0
        self._retry_attempts = 0
        self._retry_grants = 0
        self._resident_since: dict[str, float] = {}
        # Empty values mark a resident lookup that could not take a window.
        # It still needs V2's lower-tier check at demand time.
        self._resident_windows: dict[str, tuple[bytes, ...]] = {}
        self._prefetch_ends: dict[str, int] = {}
        self._cache_windows = False
        self._resident_limit = 0
        self._resident_count = 0
        self._observer: PrefixObserver | None = None
        self._leases: PrefixReadLeases | None = None
        self._ranked_offers = 0
        self._partial_offers = 0
        self._observation_misses = 0

    def set_xfer_handshake_metadata(
        self, metadata: Mapping[int | tuple[int, ...], UCMStorageHandshake]
    ) -> None:
        if self._store_scheduler is not None:
            return
        super().set_xfer_handshake_metadata(metadata)
        config = self.context.launch_config
        cfg = config.get("store_config", config)
        pipeline = str(cfg.get("store_pipeline", ""))
        stores = [store.strip().lower() for store in pipeline.split("|")]
        observed = stores == ["cache", "lookupobserver", "posix"]
        self._retry_enabled = False
        if not observed and stores != ["cache", "posix"]:
            return
        if set(self.groups_by_policy) != {RestorePolicy.FA}:
            return
        if observed:
            self._observer = PrefixObserver(self._store_scheduler._proxy.__file__)
        roots = cfg.get("storage_backends")
        if roots and self.context.use_prefetch:
            self._leases = PrefixReadLeases(
                self._store_scheduler._proxy.__file__, tuple(roots)
            )
        self._cache_windows = True
        block_size = next(iter(metadata.values())).cache_block_size
        # V2 Pipeline::Create aligns slots even when the model's negotiated
        # transfer size is smaller. Raw payload bytes overstate L1 capacity.
        alignment = 4096
        slot_bytes = ((block_size + alignment - 1) // alignment) * alignment
        slots = (int(cfg.get("cache_buffer_capacity_gb", 128)) << 30) // slot_bytes
        # PrepareLoad pins existing slots outside V2's speculative quota.
        # Leave space for both the native prefetch budget and demand reserve.
        ratio = float(cfg.get("cache_prefetch_window_ratio", 0.25))
        budget = math.ceil(slots * ratio)
        self._retry_enabled = self.context.use_prefetch and budget > 0
        exclusive = int(cfg.get("cache_load_exclusive_buffer_number", 1024))
        reserve = min(exclusive, slots // 2)
        self._resident_limit = max(0, min(budget, slots - budget - reserve))

    def _hold_resident(self, key: str, tokens: int) -> None:
        state = self._request_states[key]
        chunk = self.spec.chunk_size
        start = state.hbm_hit_tokens // chunk
        end = (state.hbm_hit_tokens + tokens) // chunk
        width = len(self.shards_by_policy[RestorePolicy.FA])
        room = self._resident_limit - self._resident_count
        required = (end - start) * width
        if required > room + len(self._resident_windows.get(key, ())):
            # A temporarily full pin budget can recover on a later release.
            # A prefix larger than the entire budget must use demand instead.
            if required <= self._resident_limit:
                self._defer(key, self._resident_since[key])
            return
        # The same scheduler owns lookup and eviction. No intervening Store
        # allocation may invalidate the resident-only observation before pinning.
        shards = _build_shard_plans(
            self.groups_by_policy[RestorePolicy.FA],
            state.chunk_hashes[start:end],
            self.shards_by_group,
        )
        keys = tuple(k for shard in shards for k in shard.ucm_keys)
        self._pin_ready(key, keys)
        current = self._resident_windows.get(key, ())
        if current != keys and len(current) == len(keys) and set(current) == set(keys):
            # Partial grants arrive in IO order. V2 dispatch is shard-major.
            self._resident_windows[key] = keys

    def _pin_ready(self, key: str, keys: tuple[bytes, ...]) -> None:
        current = self._resident_windows.get(key, ())
        pinned = set(current)
        fresh = tuple(k for k in dict.fromkeys(keys) if k not in pinned)
        if not fresh or len(fresh) > self._resident_limit - self._resident_count:
            return
        try:
            self._store_scheduler.prepare_load(fresh)
        except (StoreIOError, self._store_scheduler._proxy.UcmError) as exc:
            log_store_failure(
                logger,
                exc,
                "Resident window unavailable for request %s; rechecking at demand",
                key,
                client=self._store_scheduler,
                level=logging.WARNING,
            )
            return
        self._resident_windows[key] = current + fresh
        self._resident_count += len(fresh)

    def _pin_confirmed(
        self, key: str, entered: float, keys: tuple[bytes, ...]
    ) -> None:
        # A joined mixed load may keep a successful prefetch unpublished.
        # Taking another PrepareLoad on a pending reservation would prevent its
        # last holder from publishing it. Only acquire published L1 slots.
        if not keys or self._resident_count >= self._resident_limit:
            return
        try:
            end, lower = self._store_scheduler.lookup_on_prefix(keys)
        except (StoreIOError, self._store_scheduler._proxy.UcmError) as exc:
            log_store_failure(
                logger, exc, "Cannot verify resident keys for %s", key,
                client=self._store_scheduler, level=logging.WARNING,
            )
            return
        if not lower and end + 1 == len(keys):
            self._pin_ready(key, keys)
            if self._resident_windows.get(key):
                self._resident_since[key] = entered

    def _protect_mixed_hits(self, offer: _Offer) -> None:
        if not self._cache_windows or self._resident_count >= self._resident_limit:
            return
        if offer.lower_keys is None:
            # Cache without the observer exposes one tier bit per lookup.
            # Never infer residency from a missing or ambiguous observation.
            for block in offer.keys:
                self._pin_confirmed(offer.request_id, offer.entered, (block,))
            return
        if offer.keys == offer.lower_keys:
            return
        lower = set(offer.lower_keys)
        resident = tuple(block for block in offer.keys if block not in lower)
        self._pin_confirmed(offer.request_id, offer.entered, resident)

    def _finish_unused_load(self, keys: tuple[bytes, ...]) -> None:
        self._store_scheduler.finish_load(keys, False)
        self._capacity_generation += 1

    def _release_resident(self, key: str) -> None:
        self._resident_since.pop(key, None)
        keys = self._resident_windows.pop(key, ())
        if keys:
            self._finish_unused_load(keys)
            self._resident_count -= len(keys)

    def _prepare_load_plan(
        self, request_id: str, plan: UCMDispatchPlan
    ) -> UCMDispatchPlan:
        keys = self._resident_windows.get(request_id)
        if keys and plan.all_ucm_keys == keys:
            # Transfer ownership to the normal job. Only its all-rank receipt
            # can now finish this window, even if the request gets cancelled.
            job = self._track_prepared_job(
                self._allocate_job_id(), JobOperation.LOAD, request_id, keys
            )
            del self._resident_windows[request_id]
            self._resident_since.pop(request_id, None)
            self._resident_count -= len(keys)
            return replace(plan, prepared_job=job)
        try:
            # HBM can cover more of the prefix at allocation. Open the smaller
            # demand window before dropping the original pin to avoid a gap.
            return super()._prepare_load_plan(request_id, plan)
        finally:
            self._release_resident(request_id)

    def on_new_request(self, request: Request) -> None:
        key = str(request.request_id)
        if key in self._request_states:
            raise RuntimeError("Cannot reuse a request ID with outstanding V2 windows")
        super().on_new_request(request)
        if self.context.use_prefetch and not request.skip_reading_external_kv:
            self._arrivals[key] = time.monotonic()

    def _refresh_attempt(self, request_state: RequestState) -> None:
        request = request_state.request
        # Rebuild the local snapshot on resume. Open windows outlive
        # preemption and complete through worker receipts.
        if request_state.num_preemptions != request.num_preemptions:
            request_state.external_hit_tokens = 0
            request_state.needs_load = False
            request_state.logged_hit = False
            request_state.prefetch_failed = False
            request_state.num_tokens = len(request.all_token_ids)
            request_state.chunk_hashes = tuple(self._chunk_hasher(request))
            request_state.num_preemptions = request.num_preemptions
            if request.num_preemptions > 0:
                logger.info(
                    "UCM request %s resumed after preemption #%d (tokens=%d)",
                    request.request_id,
                    request.num_preemptions,
                    request_state.num_tokens,
                )

    def _protect_lookup(self, state: RequestState) -> bool:
        # Match V1's acquire-before-lookup ordering. The actual hit boundary
        # can shrink or grow, so cover the attempt's entire reusable prefix.
        if self._leases is None:
            return True
        key = str(state.request.request_id)
        if self._leases.covers(key, state.chunk_hashes):
            return True
        limit = max(state.num_tokens - self._recompute_tokens, 0) // self.spec.chunk_size
        hashes = state.chunk_hashes[:limit]
        if not hashes:
            return True
        try:
            self._leases.acquire(
                key, state.chunk_hashes, self._lookup_keys(hashes, RestorePolicy.FA)
            )
        except OSError as exc:
            # A conflicting remover must win over an unprotected cache hit.
            logger.warning("Early read lease unavailable for %s (errno=%s)", key, exc.errno)
            return False
        return True

    def _close_finished_request(self, request_id: str, state: RequestState) -> None:
        # A cancelled request can still have a worker opening its L2 file.
        if (
            self._leases is not None
            and not state.pending_job_count
            and (state.finished or state.prefetch_failed)
        ):
            self._leases.release(request_id)
        super()._close_finished_request(request_id, state)

    def _match(
        self, request_state: RequestState, num_computed_tokens: int
    ) -> tuple[int, tuple[bytes, ...]]:
        request_state.hbm_hit_tokens = num_computed_tokens
        if (
            request_state.request.skip_reading_external_kv
            or request_state.prefetch_failed
            or not self._protect_lookup(request_state)
        ):
            return 0, ()
        hit_tokens, prefetch_keys = self._lookup_hit_tokens(
            request_state.chunk_hashes,
            request_state.num_tokens,
            num_computed_tokens,
        )
        if hit_tokens > self.load_threshold_tokens:
            return hit_tokens, prefetch_keys
        if self._leases is not None and not request_state.pending_job_count:
            self._leases.release(str(request_state.request.request_id))
        return 0, ()

    def _offer(
        self, key: str, entered: float, *, rank: bool = False
    ) -> _Offer | None:
        state = self._request_states[key]
        if state.finished or state.request.skip_reading_external_kv:
            self._release_resident(key)
            return None
        if state.num_preemptions != state.request.num_preemptions:
            self._release_resident(key)
        self._refresh_attempt(state)
        observer = self._observer if rank or self._resident_limit else None
        active = observer is not None and observer.begin()
        lower = None
        try:
            tokens, keys = self._match(state, state.request.num_computed_tokens)
        finally:
            if active:
                lower = observer.end()
        if not keys:
            if tokens:
                self._resident_windows.setdefault(key, ())
                self._resident_since[key] = entered
                if self._resident_limit:
                    self._hold_resident(key, tokens)
            else:
                self._release_resident(key)
            return None
        # A score is a snapshot. The full prefix still goes to PreparePrefetch
        # because earlier grants can evict a key before this offer is admitted.
        work = scoring_keys(keys, lower) if observer is not None else None
        return _Offer(key, entered, tokens, keys, work)

    def _order_new_offers(self, offers: list[_Offer], now: float) -> list[_Offer]:
        if len(offers) < 2:
            return offers

        if self._observer is not None:
            self._ranked_offers += len(offers)
            for offer in offers:
                if offer.lower_keys is None:
                    self._observation_misses += 1
                elif len(offer.lower_keys) < len(offer.keys):
                    self._partial_offers += 1

        # A new round observes newly published blocks during lookup. Never
        # rescore a partially admitted request while it waits for capacity.
        return sorted(offers, key=lambda offer: offer.priority(now))

    def _complete_ready_jobs(self) -> None:
        # V2 closes windows only after all expected ranks report. A callback
        # alone (including a duplicate receipt) does not imply available space.
        completed = []
        if self._cache_windows and self._resident_count < self._resident_limit:
            for job in self._pending_jobs.values():
                if (
                    job.operation is JobOperation.PREFETCH
                    and not job.failed
                    and job.completed_ranks == self._expected_worker_ranks
                ):
                    completed.append(job)
        pending = len(self._pending_jobs)
        super()._complete_ready_jobs()
        for job in completed:
            key = job.request_id
            state = self._request_states.get(key)
            entered = self._continuations.get(key, self._resident_since.get(key))
            if (
                entered is not None
                and state is not None
                and not state.finished
                and state.num_preemptions == state.request.num_preemptions
                and not state.request.skip_reading_external_kv
            ):
                self._pin_confirmed(key, entered, job.prepared_job.ucm_keys)
        if len(self._pending_jobs) < pending:
            self._capacity_generation += 1

    def _defer(self, key: str, entered: float) -> None:
        # The retry record owns no storage. Keep separately bounded resident
        # holds across a refusal, including earlier partial IO.
        self._deferrals += 1
        self._capacity_waiters[key] = _CapacityWaiter(
            entered,
            self._capacity_generation,
            self._request_states[key].request.num_preemptions,
            key in self._continuations,
        )

    def _take_retries(self) -> dict[str, _CapacityWaiter]:
        # A single release can wake a long queue. Limit fresh Store lookups per
        # model step and rotate refused requests behind older opportunities.
        retries = {}
        for _ in range(_MAX_RETRIES_PER_STEP):
            if not self._capacity_waiters:
                break
            oldest = next(iter(self._capacity_waiters.values()))
            if oldest.generation == self._capacity_generation:
                break
            key, waiter = self._capacity_waiters.popitem(last=False)
            state = self._request_states.get(key)
            if (
                state is None
                or state.finished
                or state.prefetch_failed
                or state.prefetch_job_id is not None
                or state.request.num_preemptions != waiter.preemptions
                or state.request.skip_reading_external_kv
            ):
                self._release_resident(key)
                if self._leases is not None and (state is None or not state.pending_job_count):
                    self._leases.release(key)
                continue
            retries[key] = waiter
        return retries

    def prepare_waiting(self, *, retry_capacity: bool = False) -> None:
        """Freeze each HRRN round and backfill while older jobs are in flight."""
        retries = self._take_retries() if retry_capacity else {}
        for key, waiter in retries.items():
            queue = self._continuations if waiter.continuation else self._arrivals
            queue[key] = waiter.entered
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
        rank = len(self._arrivals) > 1
        new_offers = (
            self._offer(k, t, rank=rank) for k, t in self._arrivals.items()
        )
        offers.extend(self._order_new_offers([o for o in new_offers if o], now))
        self._arrivals.clear()
        for offer in offers:
            key = offer.request_id
            # Like V1 deferred reservations, ranking itself takes no L1
            # references for a mixed hit. Revalidate at the actual grant.
            self._protect_mixed_hits(offer)
            retry = key in retries
            if retry:
                self._retry_attempts += 1
            if self._prepare_prefetch(key, offer.keys, offer.tokens, offer.entered):
                self._continuations[key] = offer.entered
                if retry:
                    self._retry_grants += 1
            else:
                self._continuations.pop(key, None)

    def _prepare_prefetch(
        self,
        request_id: str,
        prefetch_keys: tuple[bytes, ...],
        external_hit_tokens: int,
        entered: float | None = None,
    ) -> bool:
        if not self.context.use_prefetch:
            return False
        try:
            accepted_keys = self._store_scheduler.prepare_prefetch(prefetch_keys)
        except Exception as exc:
            log_store_failure(
                logger,
                exc,
                "UCM PreparePrefetch failed for request %s; using demand load",
                request_id,
                client=self._store_scheduler,
                level=logging.WARNING,
            )
            return False
        if not accepted_keys:
            # A direct one-shot probe has no waiting-queue age to restore.
            if not self._retry_enabled or entered is None:
                return False
            self._defer(request_id, entered)
            return False
        job_id = self._allocate_job_id()
        self._track_prepared_job(
            job_id, JobOperation.PREFETCH, request_id, accepted_keys
        )
        self._request_states[request_id].prefetch_job_id = job_id
        logger.info(
            "UCM request %s prefetch scheduled: job=%d, chunks=%d, "
            "external_hit_tokens=%d",
            request_id,
            job_id,
            len(accepted_keys),
            external_hit_tokens,
        )
        # Partial acceptance only proves which keys are in flight. The end
        # of the matched prefix can lie beyond the last accepted key.
        state = self._request_states[request_id]
        self._prefetch_ends[request_id] = state.hbm_hit_tokens + external_hit_tokens
        return True

    def _covered_by_hbm(self, request: Request, local: int) -> bool:
        # The final recompute suffix and an unaligned tail cannot extend the
        # external hit. An HBM prefix ending before that boundary still can.
        chunk = self.spec.chunk_size
        end = max(len(request.all_token_ids) - self._recompute_tokens, 0)
        if local <= 0:
            return False
        if local // chunk >= end // chunk:
            return True
        key = str(request.request_id)
        state = self._request_states[key]
        matched = self._prefetch_ends.get(key)
        if (
            state.prefetch_job_id is None
            or state.num_preemptions != request.num_preemptions
            or matched is None
            or local < matched
        ):
            return False
        # Another writer could have extended the prefix since the offer.
        hits, _ = self._match(state, local)
        return not hits

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        key = str(request.request_id)
        state = self._request_states[key]
        if self._covered_by_hbm(request, num_computed_tokens) and (
            state.prefetch_job_id is None
            or state.num_preemptions == request.num_preemptions
        ):
            # The demand is independent of this prefetch. Keep its native
            # parent alive until all ranks acknowledge it, even after finish.
            self._capacity_waiters.pop(key, None)
            self._arrivals.pop(key, None)
            self._continuations.pop(key, None)
            self._release_resident(key)
            self._refresh_attempt(state)
            state.hbm_hit_tokens = num_computed_tokens
            if self._leases is not None and not state.pending_job_count:
                self._leases.release(key)
            return 0, False
        if self._arrivals:
            self.prepare_waiting()
        if state.prefetch_job_id is not None:
            return None, False
        if key in self._continuations:
            self.prepare_waiting()
            if state.prefetch_job_id is not None:
                return None, False
        if state.num_preemptions != request.num_preemptions:
            self._capacity_waiters.pop(key, None)
            self._release_resident(key)
        self._refresh_attempt(state)
        # Only the demand probe knows the engine's actual HBM prefix. A
        # speculative L1 hit may have been evicted while waiting for a slot.
        hits, lower = self._match(state, num_computed_tokens)
        if key in self._resident_windows:
            if lower and key not in self._capacity_waiters:
                if self._prepare_prefetch(key, lower, hits, self._resident_since[key]):
                    return None, False
                if key not in self._capacity_waiters:
                    self._release_resident(key)
            elif not hits:
                self._release_resident(key)
        return hits, False

    def update_state_after_alloc(
        self, request: Request, num_external_tokens: int
    ) -> None:
        # A probe may be followed by a failed HBM allocation. Only a committed
        # demand path supersedes the speculative opportunity.
        super().update_state_after_alloc(request, num_external_tokens)
        self._capacity_waiters.pop(str(request.request_id), None)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UCMConnectorMetadata:
        # Retry after normal scheduling so quota recovery cannot turn this
        # step's demand hit into a wait for speculative IO.
        self.prepare_waiting(retry_capacity=bool(self._capacity_waiters))
        order = tuple(
            job.request_id for job in self._undispatched_prefetch_jobs.values()
        )
        metadata = super().build_connector_meta(scheduler_output)
        # vLLM's scheduled IDs are a set. A mixed request already present in
        # metadata must not accidentally acquire that set's dispatch order.
        if order:
            jobs = {key: metadata.requests.pop(key) for key in order}
            # Worker submission follows insertion order. Start async prefetch
            # before unrelated first-layer DMA setup, without moving Store
            # calls off the scheduler or worker thread that owns them.
            jobs.update(metadata.requests)
            metadata.requests = jobs
        return metadata

    def has_pending_push_work(self) -> bool:
        # An empty compute step can still carry newly prepared prefetch jobs.
        return bool(self._arrivals or self._continuations) or super().has_pending_push_work()

    def request_finished(self, request_id: str) -> None:
        self._release_resident(str(request_id))
        self._prefetch_ends.pop(str(request_id), None)
        self._arrivals.pop(str(request_id), None)
        self._continuations.pop(str(request_id), None)
        self._capacity_waiters.pop(str(request_id), None)
        pending = len(self._pending_jobs)
        super().request_finished(request_id)
        if len(self._pending_jobs) < pending:
            # Cancellation before dispatch has no worker completion callback.
            self._capacity_generation += 1

    def shutdown(self) -> None:
        self._capacity_waiters.clear()
        logger.info(
            "Early capacity retries: deferred=%d attempted=%d granted=%d",
            self._deferrals,
            self._retry_attempts,
            self._retry_grants,
        )
        for key in tuple(self._resident_windows):
            self._release_resident(key)
        if self._observer is not None:
            logger.info(
                "Early HRRN lookup summary: ranked=%d partial=%d fallback=%d",
                self._ranked_offers,
                self._partial_offers,
                self._observation_misses,
            )
        if self._leases is not None:
            for key, state in self._request_states.items():
                if not state.pending_job_count:
                    self._leases.release(key)
        super().shutdown()
