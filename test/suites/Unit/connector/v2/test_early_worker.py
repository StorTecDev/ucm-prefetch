"""Demand ordering and completion ownership in the early V2 worker."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest


@pytest.fixture
def step(monkeypatch):
    from ucm.integration.vllm.v2 import connector_worker
    from ucm.integration.vllm.v2.early_worker import EarlyConnectorWorker
    from ucm.integration.vllm.v2.protocol import RequestMetadata, UCMConnectorMetadata
    from ucm.integration.vllm.v2.runtime import ParallelRank
    from ucm.integration.vllm.v2.store_client import (
        PreparedJob,
        StoreIOError,
        TransferTask,
    )

    calls = []
    releases = []
    failures = set()

    def record(action, job, layer):
        item = (action, job, layer)
        calls.append(item)
        if item in failures:
            raise StoreIOError("injected transfer failure")

    def load(job, batches, *, is_layerwise, prerequisite_handle):
        assert is_layerwise and len(batches) == 1
        layer = batches[0].layer
        record("load", job.job_id, layer)
        return TransferTask(job.job_id, layer, prerequisite_handle)

    def wait(task):
        record("wait", task.job_id, task.sub_job_id)

    def make_request(job):
        plan = SimpleNamespace(
            prepared_job=PreparedJob(job, (b"prefix",)),
            vllm_block_ids_by_group=((job, 0),),
            state_checkpoint_block_ids_by_group=(),
        )
        return RequestMetadata(str(job), load_plans=(plan,))

    monkeypatch.setattr(connector_worker, "create_device", lambda: None)
    context = SimpleNamespace(
        spec=None, parallel_topology=None, use_layerwise=True, rank=ParallelRank()
    )
    worker = EarlyConnectorWorker(context, None, num_hidden_layers=8)
    worker.layout = SimpleNamespace(
        layer_ids=(1, 3, 7), layer_id_by_name={"a": 1, "b": 3, "c": 7}
    )
    worker._device = SimpleNamespace(
        shared_event_scope=nullcontext,
        acquire_event_handle=lambda: 42,
        release_event_handle=releases.append,
        destroy_event_handles=lambda: None,
    )
    worker._store_worker = SimpleNamespace(load=load, wait=wait, close=lambda: None)
    worker._build_transfer_batches = lambda plan, is_dump, layer_id: (
        SimpleNamespace(layer=layer_id),
    )
    meta = UCMConnectorMetadata(requests={str(i): make_request(i) for i in (1, 2)})
    worker.begin_step(meta)
    return SimpleNamespace(
        worker=worker, meta=meta, calls=calls, releases=releases, failures=failures
    )


def _phase(action, layer):
    return [(action, job, layer) for job in (1, 2)]


def _results(step):
    return sorted(
        (result.job_id, result.success)
        for result in step.worker._completion_metadata.job_results
    )


def test_submit_whole_batch_then_advance_once(step):
    worker = step.worker
    worker.start_load_kv(step.meta, None)
    assert step.calls == _phase("load", 1)
    with pytest.raises(RuntimeError, match="still active"):
        worker.begin_step(step.meta)
    worker.wait_for_layer_load("a")
    worker.wait_for_layer_load("a")
    assert step.calls == _phase("load", 1) + _phase("wait", 1) + _phase("load", 3)
    assert step.releases == [42, 42]
    worker.wait_for_layer_load("c")
    worker.wait_for_layer_load("b")
    assert not _results(step)
    worker.finish_forward(step.meta)
    worker.finish_forward(step.meta)
    assert step.calls == sum(
        (_phase("load", i) + _phase("wait", i) for i in (1, 3, 7)), []
    )
    assert step.releases == [42] * 6
    assert _results(step) == [(1, True), (2, True)]


def test_missing_callbacks_drain_before_completion(step):
    worker = step.worker
    worker.start_load_kv(step.meta, None)
    worker.wait_for_save(step.meta)
    assert step.calls[-2:] == _phase("wait", 7)
    assert step.releases == [42] * 6
    assert _results(step) == [(1, True), (2, True)]
    worker.begin_step(step.meta)
    worker.start_load_kv(step.meta, None)
    assert step.calls[-2:] == _phase("load", 1)
    worker.finish_forward(step.meta)


@pytest.mark.parametrize("failed", ["load", "wait"])
def test_failed_transfer_stops_only_its_request(step, failed):
    worker = step.worker
    step.failures.add((failed, 1, 3))
    worker.start_load_kv(step.meta, None)
    worker.wait_for_layer_load("a")
    worker.wait_for_layer_load("b")
    worker.finish_forward(step.meta)
    assert ("load", 1, 7) not in step.calls
    assert step.calls[-1] == ("wait", 2, 7)
    assert step.releases == [42] * 5
    assert _results(step) == [(1, False), (2, True)]
    assert worker.get_block_ids_with_load_errors() == {1}


@pytest.mark.parametrize("teardown", ["unregister_kv_caches", "shutdown"])
def test_teardown_drains_only_submitted_work(step, teardown):
    worker = step.worker
    worker.start_load_kv(step.meta, None)
    getattr(worker, teardown)()
    worker.finish_forward(step.meta)
    assert step.calls == _phase("load", 1) + _phase("wait", 1)
    assert step.releases == [42, 42]
    assert _results(step) == [(1, False), (2, False)]


def test_adapter_constructs_only_the_layer_window_worker(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from ucm.integration.vllm.v2 import early_adapter as adapter
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy

    context = SimpleNamespace(
        use_layerwise=True,
        use_prefetch=True,
        launch_config={"enable_early_prefetch": True},
        spec=SimpleNamespace(groups=(SimpleNamespace(restore_policy=RestorePolicy.FA),)),
    )
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(scheduler_cls=None),
        kv_transfer_config=SimpleNamespace(kv_load_failure_policy="fail"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=3)
        ),
    )
    calls = []

    def make_worker(ctx, cache, num_hidden_layers):
        calls.append((ctx, cache, num_hidden_layers))
        return object()

    monkeypatch.setattr(adapter.KVConnectorBase_V1, "__init__", lambda *_: None)
    monkeypatch.setattr(
        adapter.UCMRuntimeContext, "from_vllm_config", lambda *_: context
    )
    monkeypatch.setattr(adapter, "EarlyConnectorWorker", make_worker)
    cache = SimpleNamespace(kv_cache_groups=[object()])
    entry = adapter.UCMConnector(cfg, KVConnectorRole.WORKER, cache)
    assert entry.connector_worker is not None and entry.connector_scheduler is None
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    cache.kv_cache_groups.append(object())
    with pytest.raises(ValueError, match="kv_load_failure_policy"):
        adapter.UCMConnector(cfg, KVConnectorRole.WORKER, cache)
    assert calls == [(context, cache, 3)]


@pytest.mark.parametrize("option", ["enable_early_prefetch", "use_prefetch"])
def test_adapter_uses_stock_components_when_disabled(option):
    from ucm.integration.vllm.v2.connector_scheduler import UCMConnectorScheduler
    from ucm.integration.vllm.v2.connector_worker import UCMConnectorWorker
    from ucm.integration.vllm.v2.early_adapter import _select_components

    config = {"enable_early_prefetch": True, "use_prefetch": True}
    config[option] = False
    context = SimpleNamespace(launch_config=config, use_prefetch=config["use_prefetch"])
    assert _select_components(context) == (UCMConnectorScheduler, UCMConnectorWorker)


def test_adapter_rejects_ambiguous_prefetch():
    from ucm.integration.vllm.v2.early_adapter import _select_components

    context = SimpleNamespace(launch_config={"use_prefetch": "false"})
    with pytest.raises(TypeError, match="use_prefetch"):
        _select_components(context)


def test_adapter_example_enables_early():
    from pathlib import Path

    from ucm.integration.vllm.v2.early_adapter import _select_components
    from ucm.integration.vllm.v2.early_prefetch import EarlyConnectorScheduler
    from ucm.integration.vllm.v2.early_worker import EarlyConnectorWorker
    from ucm.integration.vllm.v2.runtime import _load_launch_config

    root = Path(__file__).resolve().parents[5]
    config_file = root / "examples" / "early_prefetch_v2" / "ucm.yaml"
    kv = SimpleNamespace(kv_connector_extra_config={"UCM_CONFIG_FILE": str(config_file)})
    config = _load_launch_config(SimpleNamespace(kv_transfer_config=kv))
    assert config["use_prefetch"] is True and config["use_layerwise"] is True
    context = SimpleNamespace(
        launch_config=config,
        use_prefetch=config["use_prefetch"],
        use_layerwise=config["use_layerwise"],
        spec=SimpleNamespace(groups=[]),
    )
    assert _select_components(context) == (
        EarlyConnectorScheduler,
        EarlyConnectorWorker,
    )


def test_ready_scheduler_selects_layer_window_and_rejects_incompatible_modes():
    from ucm.integration.vllm.v2.early_adapter import _select_components
    from ucm.integration.vllm.v2.early_worker import EarlyConnectorWorker
    from ucm.integration.vllm.v2.kv_cache_spec import RestorePolicy
    from ucm.integration.vllm.v2.ready_connector import ReadyConnectorScheduler

    scheduler = "ucm.integration.vllm.v2.early_scheduler.EarlyScheduler"
    context = SimpleNamespace(
        launch_config={"enable_early_prefetch": True},
        use_prefetch=True,
        use_layerwise=True,
        spec=SimpleNamespace(groups=(SimpleNamespace(restore_policy=RestorePolicy.FA),)),
    )
    assert _select_components(context, scheduler, "fail") == (
        ReadyConnectorScheduler,
        EarlyConnectorWorker,
    )
    with pytest.raises(ValueError, match="fail policy"):
        _select_components(context, scheduler, "recompute")
    context.use_layerwise = False
    with pytest.raises(ValueError, match="layerwise"):
        _select_components(context, scheduler, "fail")
    context.use_prefetch = False
    with pytest.raises(ValueError, match="early prefetch"):
        _select_components(context, scheduler, "fail")
