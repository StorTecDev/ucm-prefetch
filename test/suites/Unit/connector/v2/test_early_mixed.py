"""V2 mixed admission exercises native dispatch and completion boundaries."""

import pickle
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.stage(0), pytest.mark.feature("connector_v2")]


def make_engine():
    from ucm.integration.vllm.v2.kv_cache_spec import (
        RestorePolicy,
        UCMKVCacheGroupSpec,
        UCMKVCacheSpec,
    )
    from ucm.integration.vllm.v2.mixed import MixedConnectorScheduler
    from ucm.integration.vllm.v2.runtime import ParallelTopology

    context = NS(
        spec=UCMKVCacheSpec((UCMKVCacheGroupSpec(0, 128, frozenset()),), 128, "npu"),
        parallel_topology=ParallelTopology(),
        launch_config={},
        fingerprint="test",
        num_hash_lookahead_tokens=0,
        use_prefetch=True,
        use_layerwise=True,
        drop_eagle_block=False,
    )
    engine = MixedConnectorScheduler(context)
    engine._store_scheduler = Mock()
    engine._store_scheduler._proxy.UcmError = RuntimeError
    engine._store_scheduler.lookup_on_prefix.side_effect = lambda keys: (
        len(keys) - 1,
        True,
    )
    engine._store_scheduler.prepare_prefetch.side_effect = lambda keys: keys
    engine._store_scheduler.prepare_offload.return_value = ()
    engine.shards_by_group = {0: ((0, 0), (1, 0))}
    engine.shards_by_policy = {RestorePolicy.FA: ((0, 0, 0), (0, 1, 0))}
    engine._chunk_hasher = lambda r: (b"a" * 16, b"b" * 16)
    return engine


def candidate(engine, key="a"):
    req = NS(
        request_id=key,
        num_preemptions=0,
        num_computed_tokens=0,
        num_tokens=320,
        all_token_ids=range(320),
        skip_reading_external_kv=False,
        has_encoder_inputs=False,
    )
    engine.on_new_request(req)
    return req


def begin(engine, used=63):
    from ucm.integration.vllm.v2.mixed import MixedBudget

    budget = MixedBudget(128, used)
    engine.begin_step(budget)
    budget.open_pass()
    return budget


def output(**tokens):
    return NS(
        num_scheduled_tokens=tokens,
        kv_connector_block_state=NS(
            req_ids=tuple(tokens),
            get_block_ids=lambda _: ([1, 2, 3],),
            boundary_state_offloads={},
        ),
    )


def test_mixed_without_local_transfer_cannot_be_consumed():
    from ucm.integration.vllm.v2.early_worker import MixedConnectorWorker
    from ucm.integration.vllm.v2.mixed import MixedRequestMetadata
    from ucm.integration.vllm.v2.protocol import RequestMetadata
    from ucm.integration.vllm.v2.store_client import StoreIOError

    worker = object.__new__(MixedConnectorWorker)
    worker._layer_load_tasks = {}
    worker._build_transfer_batches = Mock(return_value=())
    with pytest.raises(StoreIOError, match="no local transfer"):
        worker._submit_load(MixedRequestMetadata("candidate"), Mock(), 0)
    worker._submit_load(RequestMetadata("ordinary"), Mock(), 0)


def test_planner_error_releases_only_tentative_window():
    engine = make_engine()
    req = candidate(engine)
    begin(engine)
    engine.get_num_new_matched_tokens(req, 0)
    engine.update_state_after_alloc(req, 256)
    req.num_computed_tokens = 256
    engine._state_dump_plans = Mock(side_effect=RuntimeError("planner failed"))
    with pytest.raises(RuntimeError, match="planner failed"):
        engine.build_connector_meta(output(a=64))
    engine.end_step()
    store = engine._store_scheduler
    store.finish_load.assert_called_once_with(
        store.prepare_load.call_args.args[0], False
    )
    store.finish_prefetch.assert_not_called()
    assert len(engine._pending_jobs) == 1
    assert (engine._mixed_steps, engine._mixed_requests) == (0, 0)
    engine.request_finished("a")
    assert not engine._pending_jobs


def test_strict_trigger_then_fill_without_partial_new_chunks():
    from ucm.integration.vllm.v2.mixed import MixedBudget

    budget = MixedBudget(8192, 4096)
    budget.open_pass()
    assert not budget.fits(1)
    budget.used = 4032
    budget.open_pass()
    assert budget.fits(4032)
    budget.used += 4032
    assert not budget.fits(4032)
    assert budget.fits(128)
    assert not budget.fits(0)


@pytest.mark.parametrize("load_first", [False, True])
def test_mixed_demand_joins_once_and_completion_is_independent(load_first):
    from ucm.integration.vllm.v2.mixed import MixedRequestMetadata
    from ucm.integration.vllm.v2.protocol import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank

    engine = make_engine()
    engine._cache_windows = True
    engine._prefetch_budget = 4
    req = candidate(engine)
    begin(engine)
    assert engine.get_num_new_matched_tokens(req, 0) == (256, False)
    assert not engine._load_credits
    engine.update_state_after_alloc(req, 256)
    req.num_computed_tokens = 256
    metadata = engine.build_connector_meta(output(a=64)).requests["a"]
    engine.end_step()
    restored = pickle.loads(pickle.dumps(metadata))
    assert isinstance(restored, MixedRequestMetadata) and restored.mixed
    job = restored.load_plans[0].prepared_job
    assert job.job_id != metadata.prefetch_job.job_id
    assert (engine._mixed_steps, engine._mixed_requests) == (1, 1)
    store = engine._store_scheduler
    store.prepare_load.assert_called_once_with(job.ucm_keys)
    assert set(job.ucm_keys) == set(metadata.prefetch_job.ucm_keys)
    assert job.ucm_keys != metadata.prefetch_job.ucm_keys
    engine.request_finished("a")
    assert set(engine._load_credits[job.job_id]) == set(job.ucm_keys)
    assert engine._protected_count == 4
    jobs = (metadata.prefetch_job, job)
    for last, current in enumerate(reversed(jobs) if load_first else jobs):
        engine.update_connector_output(
            NS(
                kv_connector_worker_meta=UCMWorkerMetadata(
                    job_results={JobResult(current.job_id, ParallelRank(), True)}
                )
            )
        )
        assert ("a" in engine._request_states) == (not last)
        assert engine._protected_count == (0 if last else 4)
        assert bool(engine._load_credits) == (not last and not load_first)
        assert bool(next(engine._prefetch_windows((b"new",)), ())) == bool(last)
    store.finish_load.assert_called_once_with(job.ucm_keys, True)
    store.finish_prefetch.assert_called_once_with(metadata.prefetch_job.ucm_keys, True)


@pytest.mark.parametrize(
    "mode",
    [
        "cancel",
        "refusal",
        "preemption",
        "budget",
        "failed_rank",
        "partial",
        "rejected_hbm",
    ],
)
def test_unsafe_or_unallocated_candidate_never_publishes(mode):
    engine = make_engine()
    req = candidate(engine)
    store = engine._store_scheduler
    budget = begin(engine)
    if mode == "refusal":
        store.prepare_load.side_effect = RuntimeError("no headroom")
    if mode == "preemption":
        req.num_preemptions += 1
    if mode == "budget":
        budget.used = 65
    if mode == "failed_rank":
        next(iter(engine._pending_jobs.values())).failed = True
    tokens, async_load = engine.get_num_new_matched_tokens(req, 0)
    assert not async_load
    if mode in ("cancel", "partial", "rejected_hbm"):
        assert tokens == 256
        if mode == "partial":
            with pytest.raises(RuntimeError, match="changed"):
                engine.build_connector_meta(output(a=63))
        elif mode == "cancel":
            engine.request_finished("a")
        else:
            engine.build_connector_meta(output())
    else:
        assert tokens is None
    engine.end_step()
    if tokens:
        store.finish_load.assert_called_once_with(
            store.prepare_load.call_args.args[0], False
        )
    else:
        store.finish_load.assert_not_called()
    assert not engine._reservations


@pytest.mark.parametrize("failed", [False, True])
def test_first_layer_gate_waits_for_real_transfer_before_any_candidate_tail(failed):
    from ucm.integration.vllm.v2.early_worker import MixedConnectorWorker
    from ucm.integration.vllm.v2.mixed import MixedRequestMetadata
    from ucm.integration.vllm.v2.protocol import UCMConnectorMetadata, UCMWorkerMetadata

    worker = object.__new__(MixedConnectorWorker)
    worker._layer_load_tasks = {}
    worker._store_worker = Mock()
    worker._store_worker._proxy.UcmError = RuntimeError
    worker._completion_metadata = UCMWorkerMetadata()
    worker._invalid_vllm_block_ids = set()
    worker.use_layerwise = True
    worker.layout = NS(layer_ids=(5, 6, 7))
    plan = NS(vllm_block_ids_by_group=(), state_checkpoint_block_ids_by_group=())
    events = []

    def submit(request, plan, layer):
        events.append((request.request_id, layer))
        worker._layer_load_tasks.setdefault(layer, []).append(
            (request, NS(job_id=1, io_job_id=2, request=request.request_id))
        )

    def wait(task):
        events.append(("wait", task.request))
        if task.request == "a" and failed:
            raise RuntimeError("failed transfer")

    worker._submit_load = submit
    worker._wait_transfer = wait
    worker._device = None
    meta = UCMConnectorMetadata(
        requests={k: MixedRequestMetadata(k, (plan,)) for k in "ab"}
    )
    worker.start_load_kv(meta, None)
    assert len(events) == 4
    worker._wait_layer_load(5)
    worker._wait_layer_load(6)
    worker._wait_layer_load(7)
    assert events[:4] == [("a", 5), ("b", 5), ("wait", "a"), ("wait", "b")]
    assert [event for event in events[4:] if event[0] != "wait"] == [
        (r, n) for n in (6, 7) for r in ("b" if failed else "ab")
    ]
    assert worker._completion_metadata.failed_load_request_ids == (
        {"a"} if failed else set()
    )


@pytest.mark.parametrize("used, expected", [(63, 0), (65, None)])
def test_hbm_only_supplement_still_needs_a_complete_prefill(used, expected):
    engine = make_engine()
    req = candidate(engine)
    budget = begin(engine)
    budget.used = used
    assert engine.get_num_new_matched_tokens(req, 256) == (expected, False)
    assert not engine._reservations
    engine._store_scheduler.prepare_load.assert_not_called()
    engine.end_step()
    engine.request_finished("a")
    assert not engine._pending_jobs


def test_capacity_retry_mixed_withdraw_reopens_opportunity():
    engine = make_engine()
    first = candidate(engine)
    other = candidate(engine, "b")
    calls = 0

    def prepare(keys):
        nonlocal calls
        calls += 1
        return () if calls == 2 else keys

    engine._store_scheduler.prepare_prefetch.side_effect = prepare
    begin(engine)
    assert engine.is_candidate(first)
    assert not engine.is_candidate(other)
    engine.get_num_new_matched_tokens(first, 0)
    assert engine._reservations
    engine.end_step()
    assert list(engine.build_connector_meta(output()).requests) == ["a", "b"]
    assert engine.is_candidate(other)
    engine._store_scheduler.finish_load.assert_called_once()


def test_mixed_backfill_keeps_both_grants_until_demand_closes():
    from ucm.integration.vllm.v2.protocol import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank

    engine = make_engine()
    engine._cache_windows = True
    engine._prefetch_budget = 2
    store = engine._store_scheduler
    store.prepare_prefetch.side_effect = lambda keys: keys[:1]
    req = candidate(engine)
    begin(engine)
    assert engine.get_num_new_matched_tokens(req, 0) == (256, False)
    engine.update_state_after_alloc(req, 256)
    req.num_computed_tokens = 256
    meta = pickle.loads(pickle.dumps(engine.build_connector_meta(output(a=64))))
    engine.end_step()
    entry = meta.requests["a"]
    first, second = entry.prefetch_job.parts
    load = entry.load_plans[0].prepared_job
    assert len(load.ucm_keys) == 4
    assert len(first.ucm_keys) == len(second.ucm_keys) == 1
    assert set(engine._load_credits[load.job_id]) == set(first.ucm_keys + second.ucm_keys)
    engine.request_finished("a")
    for job in (second, first, load):
        assert engine._protected_count == 2
        engine.update_connector_output(
            NS(
                kv_connector_worker_meta=UCMWorkerMetadata(
                    job_results={JobResult(job.job_id, ParallelRank(), True)}
                )
            )
        )
    assert not engine._protected_count
    assert not engine._request_states
    assert not engine._prefetch_parts
    assert [c.args for c in store.finish_prefetch.call_args_list] == [
        (second.ucm_keys, True), (first.ucm_keys, True)
    ]
    store.finish_load.assert_called_once_with(load.ucm_keys, True)
