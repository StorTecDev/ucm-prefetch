"""Scoring and data-path checks for the optional lower lookup observer."""

import os
from dataclasses import replace
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.stage(0), pytest.mark.feature("connector_v2")]


def test_lower_subset_applies_only_to_order():
    from ucm.integration.vllm.v2.early_prefetch import _Offer

    keys = tuple(i.to_bytes(16, "big") for i in range(281))
    nearly = _Offer("late", 2.0, 35968, keys, keys[-1:])
    cold = _Offer("first", 1.0, 35968, keys, keys)
    assert nearly.priority(5) < cold.priority(5)
    assert nearly.keys == keys and nearly.priority(5)[0] == -4.0


def test_published_progress_changes_only_the_next_score():
    from ucm.integration.vllm.v2.early_prefetch import _Offer

    keys = tuple(i.to_bytes(16, "big") for i in range(100))
    initial = _Offer("a", 1.0, 12800, keys, keys)
    for published in (0, 30, 80):
        current = replace(initial, lower_keys=keys[published:])
        assert current.priority(3.0)[0] == -(1 + 2 / (100 - published))
        assert current.keys is keys
    assert initial.priority(3.0)[0] == -1.02


def test_lower_slice_drops_incomplete_tail():
    from ucm.integration.vllm.v2.early_lookup import scoring_keys

    a, b, c, d = (i.to_bytes(16, "big") for i in range(4))
    assert scoring_keys((a, b, c), b + d) == (b,)
    assert scoring_keys((a, b, c), a + b + c) == (a, b, c)
    assert scoring_keys((a, b, c), d) is None
    assert scoring_keys((a, b, c), b"broken") is None
    assert scoring_keys((a, b, c), None) is None


def test_truncated_or_failed_observation_keeps_the_original_offer():
    from test_early_prefetch import request, scheduler

    engine = scheduler()
    engine._observer = Mock()
    engine._observer.end.return_value = None
    engine.on_new_request(request("first", 2))
    offer = engine._offer("first", 1.0, rank=True)
    assert offer.lower_keys is None and offer.priority(5)[0] == -3.0
    engine._match = Mock(side_effect=ValueError("invalid lookup"))
    with pytest.raises(ValueError, match="invalid lookup"):
        engine._offer("first", 1.0, rank=True)
    assert engine._observer.end.call_count == 2


@pytest.mark.skipif(
    os.environ.get("UCM_V2_OBSERVER_TEST") != "1",
    reason="Requires the optional observer and V2 CPU DMA build",
)
def test_real_mixed_prefix_order_and_transfer(tmp_path):
    import torch
    from test_early_native import (
        _complete_step,
        _make_scheduler,
        _seed_lower_tier,
        _verify_layers,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.request import Request
    from vllm.v1.worker.utils import allocate_kv_cache

    from ucm.integration.vllm.v2.early_worker import EarlyConnectorWorker
    from ucm.integration.vllm.v2.runtime import ParallelRank, make_ucm_chunk_ids
    from ucm.integration.vllm.v2.store_client import PreparedJob

    scheduler = _make_scheduler(tmp_path, mixed=False)
    ctx = scheduler.connector.context
    ctx.launch_config["store_config"]["store_pipeline"] = "Cache|LookupObserver|Posix"
    engine = scheduler.connector.connector_scheduler
    layout = scheduler.kv_cache_config
    group = layout.kv_cache_groups[0]
    size = 2 * group.kv_cache_spec.page_size_bytes
    init_none_hash(sha256)

    def request(key, token):
        params = SamplingParams(max_tokens=1)
        params.update_from_generation_config({}, 2)
        return Request(
            request_id=key,
            prompt_token_ids=[token] * 64,
            sampling_params=params,
            pooling_params=None,
            block_hasher=get_request_block_hasher(16, sha256),
        )

    requests = (request("cold", 5), request("near", 9))
    cold, near = (
        tuple(make_ucm_chunk_ids(engine._chunk_hasher(req)[:3], group_id=0))
        for req in requests
    )
    source = _seed_lower_tier(ctx, cold + near, size)
    worker = EarlyConnectorWorker(
        replace(ctx, rank=ParallelRank(), role=KVConnectorRole.WORKER, worker_rank=0),
        layout,
        num_hidden_layers=2,
    )
    try:
        tensors = allocate_kv_cache(layout, torch.device("cpu"), KVCacheLayout.LBHNC)
        worker.register_kv_caches(tensors)
        engine.set_xfer_handshake_metadata({0: worker.get_handshake_metadata()})
        store = engine._store_scheduler
        assert engine._cache_windows and engine._observer is not None
        keys = store.prepare_prefetch((near[0], near[2]))
        assert keys == (near[0], near[2])

        def unpublished():
            assert engine._observer.begin()
            assert store.lookup_on_prefix(near) == (2, True)
            return engine._observer.end()

        # Producer ownership already suppresses duplicate prefetch. Even a
        # finished transfer needs the scheduler's successful publication.
        assert unpublished() == b"".join(near)
        assert not store.prepare_prefetch(keys)
        transport = worker._store_worker
        transport.wait(transport.prefetch(PreparedJob(500, keys)))
        assert unpublished() == b"".join(near)
        store.finish_prefetch(keys, True)
        assert store.lookup(near) == (bytes([1, 1, 1]), True)
        assert store.lookup_on_reverse(near) == (2, False)
        assert unpublished() == near[1]
        assert engine._observer.begin()
        assert store.lookup_on_prefix(keys) == (1, False)
        assert engine._observer.end() is None
        for req in requests:
            scheduler.add_request(req)
        engine._arrivals.update(cold=1.0, near=1.0)
        store.prepare_prefetch = Mock(wraps=store.prepare_prefetch)
        result = scheduler.schedule()
        meta = result.kv_connector_metadata
        assert [call.args[0] for call in store.prepare_prefetch.call_args_list] == [
            near, cold
        ]
        assert engine._resident_windows["near"] == (near[0], near[2])
        assert not engine._resident_windows.get("cold")
        assert engine._resident_count == 2
        for key in ("near", "cold"):
            assert engine._leases.covers(key, engine._request_states[key].chunk_hashes)
        assert meta.requests["near"].prefetch_job.ucm_keys == near[1:2]
        assert meta.requests["cold"].prefetch_job.ucm_keys == cold
        assert (engine._ranked_offers, engine._partial_offers) == (2, 1)
        assert engine._observation_misses == 0
        _complete_step(worker, engine, group, meta)
        assert engine._resident_count == 6
        assert set(engine._resident_windows["near"]) == set(near)
        assert engine._resident_windows["cold"] == cold
        assert store.lookup_on_prefix(near + cold) == (5, False)
        meta = scheduler.schedule().kv_connector_metadata
        _complete_step(worker, engine, group, meta)
        assert engine._resident_count == 0
        assert not engine._resident_windows
        for name, part, payload in (
            ("cold", cold, source[: 3 * size]),
            ("near", near, source[3 * size :]),
        ):
            _verify_layers(worker, meta.requests[name].load_plans[0], part, size, payload)
    finally:
        worker.shutdown()
        scheduler.connector.shutdown()


@pytest.mark.skipif(
    os.environ.get("UCM_V2_OBSERVER_TEST") != "1", reason="Requires the lease library"
)
def test_read_lease_is_shared_and_last_owner_unblocks_removal(tmp_path):
    import fcntl
    from pathlib import Path

    from ucm.integration.vllm.v2 import early_lookup

    proxy = Path(early_lookup.__file__).parents[3] / "_libs" / "proxy"
    leases = early_lookup.PrefixReadLeases(str(proxy), (str(tmp_path),))
    keys = (bytes(16), bytes(range(16)))
    leases.acquire("a", keys, keys)
    leases.acquire("b", keys, keys)
    with (tmp_path / ".ucm_read_leases").open("r+b") as writer:
        for key in ("a", "b"):
            with pytest.raises(BlockingIOError):
                fcntl.lockf(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            leases.release(key)
        fcntl.lockf(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            leases.acquire("conflict", keys, keys)
        assert not leases.covers("conflict", keys)
    leases.acquire("conflict", keys, keys)
    leases.release("conflict")
