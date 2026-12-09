"""Same-step admission against the pinned scheduler and real KV allocator."""

from unittest.mock import Mock

import pytest
from test_early_native_scheduler import attach, requests_of_sizes, scheduler_factory
from test_early_ready_reuse import connector

from ucm.integration.vllm.early_connector import EarlyLayerWiseConnector
from ucm.integration.vllm.early_mixed import (
    CandidateIdentity,
    CandidatePhase,
    ProtectedCandidateOffer,
)
from ucm.integration.vllm.early_mixed_scheduler import EarlyMixedScheduler

pytestmark = pytest.mark.parametrize(
    "connector", [EarlyLayerWiseConnector], indirect=True
)


def setup(
    connector,
    scheduler_factory,
    sizes=(40000, 40000),
    states=("READY", "PENDING"),
    hits=(281, 281),
    **options,
):
    original = scheduler_factory(
        max_num_batched_tokens=8192, max_num_seqs=12, **options
    )
    scheduler = EarlyMixedScheduler(
        original.vllm_config,
        original.kv_cache_config,
        original.structured_output_manager,
        original.block_size,
    )
    connector.launch_config = {"enable_early_mixed_batch": True}
    requests = requests_of_sizes(*sizes)
    adapter = attach(connector, scheduler, requests, states, hits)
    for request, state, hit in zip(requests, states, hits):
        job = connector._early.jobs[request.request_id]
        job.owner, job.attempt, job.grant = "owner", "attempt", 1
        if state == "PENDING":
            job.mixed_offer = ProtectedCandidateOffer(
                CandidateIdentity(job.key, job.attempt, job.grant),
                job.owner,
                hit,
            )
    scheduler._update_after_schedule = Mock(wraps=scheduler._update_after_schedule)
    scheduler.kv_cache_manager.new_step_starts = Mock(
        wraps=scheduler.kv_cache_manager.new_step_starts
    )
    return scheduler, requests, adapter


def waiting_ids(scheduler):
    return [request.request_id for request in scheduler.skipped_waiting]


def test_partial_candidate_fills_current_step_without_ready(
    connector, scheduler_factory
):
    scheduler, requests, adapter = setup(connector, scheduler_factory)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032, "1": 4032}
    assert output.total_num_scheduled_tokens == 8064
    job = connector._early.jobs["1"]
    assert job.state == "PENDING"
    assert job.mixed_context.phase is CandidatePhase.ADMITTED
    assert waiting_ids(scheduler) == []
    scheduler._update_after_schedule.assert_called_once()
    scheduler.kv_cache_manager.new_step_starts.assert_called_once()
    adapter.build_connector_meta.assert_called_once()
    connector.store.store_.Prefetch.assert_not_called()


def test_trigger_is_frozen_and_remainder_does_not_create_a_chunk(
    connector, scheduler_factory
):
    scheduler, requests, _ = setup(
        connector,
        scheduler_factory,
        sizes=(40000, 40000, 40000),
        states=("READY", "PENDING", "PENDING"),
        hits=(281, 281, 281),
    )
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032, "1": 4032}
    assert waiting_ids(scheduler) == ["2"]
    assert connector._early.jobs["2"].mixed_context is None
    assert "2" not in connector.requests_meta


def test_no_normal_ready_can_still_admit_protected_candidates(
    connector, scheduler_factory
):
    scheduler, _, _ = setup(connector, scheduler_factory, states=("PENDING", "PENDING"))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032, "1": 4032}
    assert all(job.state == "PENDING" for job in connector._early.jobs.values())


def test_exact_half_does_not_trigger(connector, scheduler_factory):
    scheduler, _, _ = setup(
        connector, scheduler_factory, sizes=(8192, 8192), hits=(32, 48)
    )
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4096}
    assert waiting_ids(scheduler) == ["1"]
    assert connector._early.jobs["1"].mixed_context is None


def test_candidate_cannot_be_split_to_fit(connector, scheduler_factory):
    scheduler, _, _ = setup(connector, scheduler_factory, sizes=(40000, 41000))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032}
    assert waiting_ids(scheduler) == ["1"]
    assert "1" not in connector.requests_meta
    assert connector._early.jobs["1"].expected is None


def test_capacity_failure_preserves_candidate_and_normal_choice(
    connector, scheduler_factory
):
    scheduler, _, _ = setup(connector, scheduler_factory, num_blocks=320)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032}
    assert waiting_ids(scheduler) == ["1"]
    assert connector._early.jobs["1"].mixed_context is None
    assert "1" not in connector.requests_meta


def test_unprotected_normal_load_disables_mixed_supplement(
    connector, scheduler_factory
):
    scheduler, _, _ = setup(connector, scheduler_factory)
    connector._early.jobs["0"].owner = None
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032}
    assert waiting_ids(scheduler) == ["1"]
    assert "1" not in connector.requests_meta


def test_missing_offer_never_becomes_fake_ready(connector, scheduler_factory):
    scheduler, _, _ = setup(connector, scheduler_factory)
    connector._early.jobs["1"].mixed_offer = None
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032}
    assert waiting_ids(scheduler) == ["1"]
    assert connector._early.jobs["1"].state == "PENDING"


def test_allocation_exception_restores_skipped_queue_and_temporary_metadata(
    connector,
    scheduler_factory,
):
    scheduler, _, _ = setup(connector, scheduler_factory)
    original = scheduler.kv_cache_manager.allocate_slots

    def allocate(request, *args, **kwargs):
        if request.request_id == "1":
            raise RuntimeError("injected allocation failure")
        return original(request, *args, **kwargs)

    scheduler.kv_cache_manager.allocate_slots = allocate
    with pytest.raises(RuntimeError, match="injected allocation failure"):
        scheduler.schedule()
    assert waiting_ids(scheduler) == ["1"]
    assert "1" not in connector.requests_meta
    assert connector._early.jobs["1"].expected is None
    assert connector._early.jobs["1"].mixed_context is None


def test_disabled_feature_uses_original_schedule(connector, scheduler_factory):
    scheduler, _, _ = setup(connector, scheduler_factory)
    connector.launch_config["enable_early_mixed_batch"] = False
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032}
    assert waiting_ids(scheduler) == ["1"]
    scheduler._update_after_schedule.assert_called_once()
    assert connector._early.jobs["1"].mixed_context is None


def test_sequence_limit_preserves_pending_candidate(connector, scheduler_factory):
    scheduler, _, _ = setup(connector, scheduler_factory)
    scheduler.max_num_running_reqs = 1
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032}
    assert [request.request_id for request in scheduler.waiting] == ["1"]
    assert connector._early.jobs["1"].mixed_context is None


def test_ordinary_chunk_is_not_disabled(connector, scheduler_factory):
    scheduler, _, _ = setup(
        connector, scheduler_factory, sizes=(40000, 40000), hits=(128, 281)
    )
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 8192}
    assert connector._early.jobs["1"].mixed_context is None


@pytest.mark.parametrize(
    "states,hits,sizes",
    [
        (("READY", "READY"), (281, 281), (40000, 40000)),
        (("READY", "PENDING"), (281, 281), (40000, 40000)),
        (("FAILED", "READY"), (0, 281), (40000, 40000)),
        (("PENDING", "PENDING"), (281, 281), (40000, 40000)),
        (("READY", "READY"), (128, 281), (40000, 40000)),
        (("READY", "READY"), (31, 63), (4096, 8192)),
    ],
)
def test_normal_selection_matches_original_without_offers(
    connector,
    scheduler_factory,
    states,
    hits,
    sizes,
):
    snapshots = []
    for enabled in (False, True):
        connector.requests_meta.clear()
        connector._early.jobs.clear()
        connector._early.by_key.clear()
        scheduler, _, adapter = setup(connector, scheduler_factory, sizes, states, hits)
        connector.launch_config["enable_early_mixed_batch"] = enabled
        for job in connector._early.jobs.values():
            job.mixed_offer = None
        output = scheduler.schedule()
        snapshots.append(
            (
                output.num_scheduled_tokens,
                output.total_num_scheduled_tokens,
                waiting_ids(scheduler),
                [r.request_id for r in scheduler.waiting],
                [r.request_id for r in scheduler.running],
                {r.request_id: r.num_computed_tokens for r in scheduler.running},
                {
                    key: (
                        meta.hbm_hit_block_num,
                        meta.total_hit_block_num,
                        meta.token_processed,
                    )
                    for key, meta in connector.requests_meta.items()
                },
            )
        )
        scheduler._update_after_schedule.assert_called_once()
        scheduler.kv_cache_manager.new_step_starts.assert_called_once()
        adapter.build_connector_meta.assert_called_once()
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("chunked", [False, True])
def test_short_candidate_after_nonfitting_candidate_is_not_blocked(
    connector, scheduler_factory, chunked
):
    scheduler, _, _ = setup(
        connector,
        scheduler_factory,
        sizes=(8000, 8192, 8000),
        states=("READY", "PENDING", "PENDING"),
        hits=(31, 16, 31),
        enable_chunked_prefill=chunked,
        max_model_len=8192,
    )
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032, "2": 4032}
    assert waiting_ids(scheduler) == ["1"]
    assert connector._early.jobs["1"].mixed_context is None


def test_native_chunk_limit_is_not_bypassed(connector, scheduler_factory):
    scheduler, _, _ = setup(
        connector, scheduler_factory, long_prefill_token_threshold=2048
    )
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 2048}
    assert waiting_ids(scheduler) == ["1"]
    assert "1" not in connector.requests_meta


def test_stale_offer_cannot_admit_after_cancel(connector, scheduler_factory):
    scheduler, _, _ = setup(connector, scheduler_factory)
    prepare = connector.prepare_mixed_match

    def cancelled(request):
        match = prepare(request)
        connector._early.jobs[request.request_id].state = "CANCELLED"
        return match

    connector.prepare_mixed_match = cancelled
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032}
    assert waiting_ids(scheduler) == ["1"]
    assert "1" not in connector.requests_meta


def test_mismatched_scheduler_source_fails_closed(
    connector, scheduler_factory, monkeypatch
):
    from ucm.integration.vllm import early_mixed_scheduler as module

    scheduler, _, _ = setup(connector, scheduler_factory)
    module._verify_scheduler_source.cache_clear()
    with monkeypatch.context() as scope:
        scope.setattr(module, "_SUPPORTED_SCHEDULE_SHA256", "different")
        with pytest.raises(RuntimeError, match="verified scheduler.*source_sha256="):
            scheduler.schedule()
    module._verify_scheduler_source.cache_clear()
    assert len(scheduler.running) == 0


def test_direct_or_sharded_consumer_is_rejected(connector, scheduler_factory):
    scheduler, _, _ = setup(connector, scheduler_factory)
    connector.cp_world_size = 2
    with pytest.raises(ValueError, match="replicated"):
        scheduler.schedule()
    assert len(scheduler.running) == 0


def test_ready_notification_between_passes_keeps_the_same_protected_offer(
    connector,
    scheduler_factory,
):
    scheduler, _, _ = setup(connector, scheduler_factory)
    prepare = connector.prepare_mixed_match

    def ready_now(request):
        job = connector._early.jobs[request.request_id]
        job.state, job.hit = "READY", job.mixed_offer.hit
        return prepare(request)

    connector.prepare_mixed_match = ready_now
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"0": 4032, "1": 4032}
    assert connector._early.jobs["1"].mixed_context.phase is CandidatePhase.ADMITTED


@pytest.mark.parametrize("changed_base", [False, True])
def test_verified_balance_delegate_checks_its_native_base(
    connector, monkeypatch, changed_base
):
    from ucm.integration.vllm import early_mixed_scheduler as module

    original = module.NativeScheduler

    class BalanceDelegate(original):
        def schedule(self, throttle_prefills=False):
            if not self._balance_enabled:
                return super().schedule(throttle_prefills)
            raise AssertionError("Balance-enabled admission is not supported")

    BalanceDelegate.__module__ = "vllm_ascend.patch.platform.patch_balance_schedule"
    module._verify_scheduler_source.cache_clear()
    try:
        with monkeypatch.context() as scope:
            scope.setattr(module, "NativeScheduler", BalanceDelegate)
            scope.setattr(
                module,
                "_SUPPORTED_BALANCE_SCHEDULE_SHA256",
                {module._schedule_source_digest(BalanceDelegate.schedule)},
            )
            if changed_base:

                def changed(self, throttle_prefills=False):
                    return None

                scope.setattr(original, "schedule", changed)
                with pytest.raises(RuntimeError, match="verified scheduler"):
                    module._verify_scheduler_source()
            else:
                module._verify_scheduler_source()
    finally:
        module._verify_scheduler_source.cache_clear()


def test_unknown_balance_wrapper_is_not_unwrapped(connector, monkeypatch):
    from ucm.integration.vllm import early_mixed_scheduler as module

    class UnknownBalance(module.NativeScheduler):
        def schedule(self, throttle_prefills=False):
            return super().schedule(throttle_prefills)

    UnknownBalance.__module__ = "vllm_ascend.patch.platform.patch_balance_schedule"
    module._verify_scheduler_source.cache_clear()
    try:
        with monkeypatch.context() as scope:
            scope.setattr(module, "NativeScheduler", UnknownBalance)
            with pytest.raises(RuntimeError, match="verified scheduler"):
                module._verify_scheduler_source()
    finally:
        module._verify_scheduler_source.cache_clear()


def test_enabled_balance_rejects_before_admission(connector, scheduler_factory):
    scheduler, _, _ = setup(connector, scheduler_factory)
    scheduler._balance_enabled = True
    with pytest.raises(ValueError, match="disabled Ascend balance"):
        scheduler.schedule()
    assert not scheduler.running
    assert connector._early.jobs["1"].mixed_context is None
