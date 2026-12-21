"""Request ordering and lifetime checks for optional V2 early preparation."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.stage(0), pytest.mark.feature("connector_v2")]


def request(key, blocks=2, *, skip=False):
    return NS(
        request_id=key,
        num_preemptions=0,
        num_computed_tokens=0,
        num_tokens=blocks * 128 + 1,
        all_token_ids=range(blocks * 128 + 1),
        skip_reading_external_kv=skip,
    )


def scheduler(ranks=1):
    from ucm.integration.vllm.v2.early_prefetch import EarlyConnectorScheduler
    from ucm.integration.vllm.v2.runtime import ParallelTopology

    context = NS(
        spec=NS(chunk_size=128, groups=()),
        parallel_topology=ParallelTopology(pcp_size=ranks),
        launch_config={},
        fingerprint="test",
        num_hash_lookahead_tokens=0,
        use_layerwise=True,
    )
    engine = EarlyConnectorScheduler(context)
    engine._store_scheduler = Mock()
    engine._store_scheduler.prepare_prefetch.side_effect = lambda keys: keys
    engine._store_scheduler.prepare_offload.return_value = ()
    engine._chunk_hasher = lambda req: tuple(
        f"{req.request_id}:{n}".encode() for n in range(req.num_tokens // 128)
    )
    engine._lookup_hit_tokens = lambda hashes, _n, local: (
        len(hashes) * 128 - local,
        hashes[local // 128 :],
    )
    return engine


def dispatch(engine):
    return engine.build_connector_meta(NS(kv_connector_block_state=NS(req_ids=[])))


def complete(engine, job, rank=0, success=True):
    from ucm.integration.vllm.v2.protocol import JobResult, UCMWorkerMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank

    engine.update_connector_output(
        NS(
            kv_connector_worker_meta=UCMWorkerMetadata(
                job_results={
                    JobResult(job.job_id, ParallelRank(pcp_rank=rank), success)
                }
            )
        )
    )


def test_prepare_before_demand_and_freeze_partial_round(monkeypatch):
    from ucm.integration.vllm.v2 import early_prefetch

    monkeypatch.setattr(
        early_prefetch, "time", NS(monotonic=iter([0, 1, 2, 4, 5, 6]).__next__)
    )
    engine = scheduler()
    for req in (request("long", 8), request("short", 1), request("skip", skip=True)):
        engine.on_new_request(req)
    engine._store_scheduler.prepare_prefetch.side_effect = lambda keys: keys[:1]
    first = dispatch(engine).requests
    assert list(first) == ["short", "long"]
    assert engine._store_scheduler.prepare_prefetch.call_count == 2
    complete(engine, first["long"].prefetch_job)
    engine.on_new_request(request("new", 1))
    engine._lookup_hit_tokens = lambda hashes, _n, local: (128, hashes[1:] or hashes)
    assert list(dispatch(engine).requests) == ["long", "new"]


def test_arrival_age_can_outweigh_a_smaller_request(monkeypatch):
    from ucm.integration.vllm.v2 import early_prefetch

    monkeypatch.setattr(early_prefetch, "time", NS(monotonic=iter([0, 9, 10]).__next__))
    engine = scheduler()
    engine.on_new_request(request("old", 4))
    engine.on_new_request(request("new", 1))
    assert list(dispatch(engine).requests) == ["old", "new"]


def test_cancel_before_and_after_dispatch_and_duplicate_rank():
    engine = scheduler(ranks=2)
    req = request("r")
    engine.on_new_request(req)
    engine.prepare_waiting()
    engine.request_finished("r")
    store = engine._store_scheduler
    store.finish_prefetch.assert_called_once_with((b"r:0", b"r:1"), False)
    assert not dispatch(engine).requests
    engine.on_new_request(req)
    job = dispatch(engine).requests["r"].prefetch_job
    engine.request_finished("r")
    complete(engine, job)
    complete(engine, job)
    assert store.finish_prefetch.call_count == 1
    with pytest.raises(RuntimeError, match="reuse"):
        engine.on_new_request(req)
    complete(engine, job, 1)
    store.finish_prefetch.assert_called_with(job.ucm_keys, True)
    assert not engine.has_pending_push_work()
    assert "r" not in engine._request_states


def test_demand_rechecks_local_hits_and_failed_prefetch_is_not_a_hit():
    engine = scheduler()
    req = request("r")
    engine.on_new_request(req)
    assert engine.get_num_new_matched_tokens(req, 0) == (None, False)
    complete(engine, dispatch(engine).requests["r"].prefetch_job, success=False)
    assert engine.get_num_new_matched_tokens(req, 0) == (0, False)
    req.num_preemptions += 1
    engine._store_scheduler.prepare_prefetch.side_effect = lambda _: ()
    assert engine.get_num_new_matched_tokens(req, 128) == (128, False)
    engine.request_finished("r")
    engine.on_new_request(req)
    assert engine.get_num_new_matched_tokens(req, 128) == (128, False)
    assert not engine.has_pending_push_work()


def test_invalid_enable_is_rejected():
    from ucm.integration.vllm.v2.runtime import _parse_launch_config

    with pytest.raises(TypeError, match="enable_early_prefetch"):
        _parse_launch_config(
            {
                "ucm_connectors": [
                    {
                        "ucm_connector_name": "UCMConnectorV2",
                        "ucm_connector_config": {"enable_early_prefetch": "false"},
                    }
                ]
            }
        )
