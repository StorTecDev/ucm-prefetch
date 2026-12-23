"""Request-level early scheduling over the V2 store's prepare/finish windows."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ucm.logger import init_logger

from .connector_scheduler import JobOperation, RequestState, UCMConnectorScheduler
from .dispatch_planner import _build_shard_plans
from .early_lookup import PrefixObserver, scoring_keys
from .kv_cache_spec import RestorePolicy
from .store_client import StoreIOError, log_store_failure

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

    from .protocol import UCMConnectorMetadata, UCMDispatchPlan
    from .runtime import UCMRuntimeContext, UCMStorageHandshake


logger = init_logger(__name__)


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


class EarlyConnectorScheduler(UCMConnectorScheduler):
    """Prepare waiting requests even when the engine's compute budget is full.

    Only the scheduler thread may negotiate windows. Worker IO, including
    prefetches spanning multiple model steps, stays on the V2 completion path.
    """

    def __init__(self, context: UCMRuntimeContext, *, recompute_tokens: int = 1):
        super().__init__(context, recompute_tokens=recompute_tokens)
        self._arrivals: dict[str, float] = {}
        self._continuations: dict[str, float] = {}
        # Empty values mark a resident lookup that could not take a window.
        # It still needs V2's lower-tier check at demand time.
        self._resident_windows: dict[str, tuple[bytes, ...]] = {}
        self._prefetch_ends: dict[str, int] = {}
        self._cache_windows = False
        self._resident_limit = 0
        self._resident_count = 0
        self._observer: PrefixObserver | None = None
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
        if not observed and stores != ["cache", "posix"]:
            return
        if set(self.groups_by_policy) != {RestorePolicy.FA}:
            return
        if observed:
            self._observer = PrefixObserver(self._store_scheduler._proxy.__file__)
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
        exclusive = int(cfg.get("cache_load_exclusive_buffer_number", 1024))
        reserve = min(exclusive, slots // 2)
        self._resident_limit = max(0, min(budget, slots - budget - reserve))

    def _hold_resident(self, key: str, tokens: int) -> None:
        state = self._request_states[key]
        chunk = self.spec.chunk_size
        start = state.hbm_hit_tokens // chunk
        end = (state.hbm_hit_tokens + tokens) // chunk
        width = len(self.shards_by_policy[RestorePolicy.FA])
        if (end - start) * width > self._resident_limit - self._resident_count:
            return
        # The same scheduler owns lookup and eviction. No intervening Store
        # allocation may invalidate the resident-only observation before pinning.
        shards = _build_shard_plans(
            self.groups_by_policy[RestorePolicy.FA],
            state.chunk_hashes[start:end],
            self.shards_by_group,
        )
        keys = tuple(k for shard in shards for k in shard.ucm_keys)
        if not keys:
            return
        try:
            self._store_scheduler.prepare_load(keys)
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
        self._resident_windows[key] = keys
        self._resident_count += len(keys)

    def _release_resident(self, key: str) -> None:
        keys = self._resident_windows.pop(key, ())
        if keys:
            self._store_scheduler.finish_load(keys, False)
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

    def _match(
        self, request_state: RequestState, num_computed_tokens: int
    ) -> tuple[int, tuple[bytes, ...]]:
        request_state.hbm_hit_tokens = num_computed_tokens
        if (
            request_state.request.skip_reading_external_kv
            or request_state.prefetch_failed
        ):
            return 0, ()
        hit_tokens, prefetch_keys = self._lookup_hit_tokens(
            request_state.chunk_hashes,
            request_state.num_tokens,
            num_computed_tokens,
        )
        return (
            (hit_tokens, prefetch_keys)
            if hit_tokens > self.load_threshold_tokens
            else (0, ())
        )

    def _offer(
        self, key: str, entered: float, *, rank: bool = False
    ) -> _Offer | None:
        state = self._request_states[key]
        if state.finished or state.request.skip_reading_external_kv:
            return None
        self._refresh_attempt(state)
        observer = self._observer if rank else None
        active = observer is not None and observer.begin()
        lower = None
        try:
            tokens, keys = self._match(state, state.request.num_computed_tokens)
        finally:
            if active:
                lower = observer.end()
        if not keys:
            if tokens:
                self._resident_windows[key] = ()
                if self._resident_limit:
                    self._hold_resident(key, tokens)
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
        rank = len(self._arrivals) > 1
        new_offers = (
            self._offer(k, t, rank=rank) for k, t in self._arrivals.items()
        )
        offers.extend(self._order_new_offers([o for o in new_offers if o], now))
        self._arrivals.clear()
        for offer in offers:
            key = offer.request_id
            if self._prepare_prefetch(key, offer.keys, offer.tokens):
                self._continuations[key] = offer.entered
            else:
                # Zero acceptance can also mean shared in-flight data.
                # Leave demand loading available instead of spinning for quota.
                self._continuations.pop(key, None)

    def _prepare_prefetch(
        self,
        request_id: str,
        prefetch_keys: tuple[bytes, ...],
        external_hit_tokens: int,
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
            self._arrivals.pop(key, None)
            self._continuations.pop(key, None)
            self._release_resident(key)
            self._refresh_attempt(state)
            state.hbm_hit_tokens = num_computed_tokens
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
            self._release_resident(key)
        self._refresh_attempt(state)
        # Only the demand probe knows the engine's actual HBM prefix. A
        # speculative L1 hit may have been evicted while waiting for a slot.
        hits, lower = self._match(state, num_computed_tokens)
        if key in self._resident_windows:
            if lower and self._prepare_prefetch(key, lower, hits):
                return None, False
            if lower or not hits:
                # A refused window must not consume more prefetch attempts
                # every time the engine probes the same waiting request.
                self._release_resident(key)
        return hits, False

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
        super().request_finished(request_id)

    def shutdown(self) -> None:
        for key in tuple(self._resident_windows):
            self._release_resident(key)
        if self._observer is not None:
            logger.info(
                "Early HRRN lookup summary: ranked=%d partial=%d fallback=%d",
                self._ranked_offers,
                self._partial_offers,
                self._observation_misses,
            )
        super().shutdown()
