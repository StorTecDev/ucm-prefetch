"""Real CPython/C++ batch lifetime and Posix reads, with simulated H2D.

Run against the native simulation build. No accelerator is initialized.
PSync seeds complete before lookup; this does not certify native AIO commit
ordering or measure SSD performance.
"""

import concurrent.futures
import array
import gc
from pathlib import Path
import time
import uuid
import weakref

import numpy as np
import pytest

from ucm.store.pipeline import ucmpipelinestore as native
from ucm.store.pipeline.early_connector import _ReservedLoad
from ucm.integration.vllm.early_consumer import Consumer, load_scope


def test_deferred_health_rejection_is_typed_and_release_events_survive(tmp_path):
    from ucm.integration.vllm.early_errors import EarlyLookupUnavailable
    from ucm.store.pipeline.early_connector import EarlyPipelineStore

    store_dir = Path(native.__file__).resolve().parent.parent
    backend, offline = tmp_path / "backend", tmp_path / "offline"
    backend.mkdir()
    config = dict(storage_backends=[str(backend)], device_id=0,
                  tensor_size=4096, shard_size=4096, block_size=4096,
                  data_dir_shard_bytes=1, posix_data_trans_concurrency=1,
                  posix_lookup_concurrency=1, posix_io_engine="psync", io_direct=False,
                  store_health=dict(health_check_interval_s=.05, health_check_timeout_s=.02,
                                    health_window_size=1, failure_threshold=1,
                                    initial_cooldown_s=0, max_cooldown_s=0))
    pipeline = native.PipelineStore()
    pipeline.Stack("EarlyPosix", str(store_dir / "posix/libposixstore.so"), config)
    pipeline.Stack("EarlyCache", str(store_dir / "cache/libcachestore.so"),
                   dict(config, unique_id=uuid.uuid4().hex,
                        cache_buffer_capacity_gb=1, share_buffer_enable=False,
                        cache_load_exclusive_buffer_number=128,
                        waiting_queue_depth=8, running_queue_depth=16,
                        cache_stream_number=1, store_health={"enabled": False}))
    connector = EarlyPipelineStore.__new__(EarlyPipelineStore)
    connector._native_store = pipeline
    ids = [uuid.uuid4().bytes]

    def wait_for_breaker():
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if native.EarlyDomainInfo(pipeline)["nodes"] == 0:
                return
            time.sleep(.01)
        pytest.fail("native health breaker did not open")

    assert native.EarlyDomainInfo(pipeline)["nodes"] > 0
    backend.rename(offline)
    try:
        wait_for_breaker()
        with pytest.raises(EarlyLookupUnavailable) as caught:
            connector.reserve_prefix(ids, deferred=True)
        assert isinstance(caught.value.__cause__, native.StoreUnhealthyError)
        for _ in range(5):
            epoch = native.EarlyReleaseEpoch(pipeline)
            native.EarlyWaitRelease(pipeline, epoch, 1)
            with pytest.raises(EarlyLookupUnavailable):
                connector.reserve_prefix(ids, deferred=True)
        # No batch was accepted during the rejected queries. Release waiting
        # still uses the same live L1 mapping while the backend is unavailable.
    finally:
        offline.rename(backend)
    deadline = time.monotonic() + 5
    while True:
        try:
            reservation = connector.reserve_prefix(ids, deferred=True)
            break
        except EarlyLookupUnavailable:
            assert time.monotonic() < deadline, "native health did not recover"
            time.sleep(.01)
    assert reservation["batch"].snapshot()["l2_read_bytes"] == 0
    native.EarlyReleaseReservation(pipeline, reservation["handle"])


@pytest.mark.parametrize("deferred,block_l1,mixed", [
    (False, False, False), (True, False, False),
    (False, True, False), (True, True, False), (True, True, True),
])
def test_native_pipeline_batch_keeps_store_alive_and_hands_off_before_release(
    tmp_path, deferred, block_l1, mixed
):
    store_dir = Path(native.__file__).resolve().parent.parent
    shard_bytes, shards = 4096, 128
    config = dict(storage_backends=[str(tmp_path)], device_id=0,
                  tensor_size=shard_bytes, shard_size=shard_bytes,
                  block_size=shards * shard_bytes, data_dir_shard_bytes=1,
                  posix_data_trans_concurrency=1, posix_lookup_concurrency=1,
                  posix_io_engine="psync", io_direct=False,
                  store_health={"enabled": False})
    block = uuid.uuid4().bytes
    one_id = np.frombuffer(block, dtype=np.uint8)
    ids = np.frombuffer(block * shards, dtype=np.uint8)
    indexes = array.array("Q", range(shards))
    source = np.arange(shards * shard_bytes, dtype=np.uint8).reshape(shards, shard_bytes)
    if block_l1:
        source ^= np.arange(shards, dtype=np.uint8)[:, None]
    addresses = np.array([[row.ctypes.data] for row in source], dtype=np.uint64)
    seed = native.PipelineStore()
    seed.Stack("Posix", str(store_dir / "posix/libposixstore.so"), config)
    seed.Wait(seed.Dump(ids, indexes, addresses))
    assert seed.LookupOnPrefix(one_id) == 0
    del seed

    pipeline = native.PipelineStore()
    if block_l1:
        config.update(posix_io_engine="aio", io_direct=True,
                      cache_full_block_load=True, cache_full_block_l1=True)
    pipeline.Stack("EarlyPosix", str(store_dir / "posix/libposixstore.so"), config)
    pipeline.Stack("EarlyCache", str(store_dir / "cache/libcachestore.so"),
                   dict(config, unique_id=uuid.uuid4().hex,
                        cache_buffer_capacity_gb=1, share_buffer_enable=False,
                        cache_load_exclusive_buffer_number=128,
                        waiting_queue_depth=8, running_queue_depth=16,
                        cache_stream_number=1))
    ref = weakref.ref(pipeline)
    domain = native.EarlyDomainInfo(pipeline)
    assert domain["backing"] == ""  # private buffer must never pass owner handshake
    assert domain["block_bytes"] == shards * shard_bytes
    assert domain["shard_bytes"] == (shards * shard_bytes if block_l1 else shard_bytes)
    assert domain["consumer_shard_bytes"] == shard_bytes
    assert domain["consumer_block_bytes"] == shards * shard_bytes
    assert domain["full_block_l1"] is block_l1
    cold = native.EarlyReservePrefix(pipeline, one_id, deferred)
    assert cold["total_hit_blocks"] == 1
    assert cold["remaining_l2_work"] == (1 if block_l1 else shards)
    batch = cold["batch"]
    if deferred:
        assert batch.protected_bytes == 0
        assert not batch.activate()["done"]
    if mixed:
        assert native.EARLY_MIXED_READ_PROTOCOL_VERSION == 1
        assert batch.prepare_mixed()
        assert batch.can_consume_partially
        assert batch.snapshot()["l2_read_bytes"] == 0
        batch.use_layer_reads()
    del pipeline
    gc.collect()
    assert ref() is not None  # the capability owns the exact creating pipeline
    progress = None
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        progress = batch.step(batch.window_bytes)
        assert progress["inflight_bytes"] <= batch.window_bytes
        if progress["done"]:
            break
        time.sleep(.001)
    assert progress["done"]
    assert progress["remaining_l2_work"] == 0
    assert progress["l2_read_shards"] == (1 if block_l1 and not mixed else shards)
    assert progress["l2_read_bytes"] == shards * shard_bytes
    assert batch.snapshot()["completed_read_bytes"] == shards * shard_bytes
    assert batch.protected_bytes == shards * shard_bytes
    assert batch.protection_limit_bytes < (1 << 30)  # native load-exclusive area

    warm = native.EarlyReservePrefix(ref(), one_id, deferred)
    assert warm["remaining_l2_work"] == 0
    if deferred:
        assert warm["batch"].protected_bytes == 0
        assert warm["batch"].activate()["done"]
    assert batch.protected_bytes == shards * shard_bytes  # shared block claim
    native.EarlyReleaseReservation(ref(), warm["handle"])
    assert batch.protected_bytes == shards * shard_bytes
    del warm

    target = np.zeros_like(source)
    destinations = np.array([[row.ctypes.data] for row in target], dtype=np.uint64)
    messages = []
    observer = Consumer("w0.1", messages.append, lambda reason: (_ for _ in ()).throw(AssertionError(reason)))
    ticket = dict(key="generation", attempt="attempt", expected=[block])
    if mixed:
        assert batch.can_consume_partially
        ticket.update(grant=1, mixed_layer_load=True, protected_hit=1)
    observer.bind({"request": ticket}, list(range(shards)))
    route = _ReservedLoad(ref())
    # Non-owner ranks have no local reservation, only the live shared producer.
    route.reservations = [] if mixed else [cold["handle"]]
    route.observer = observer
    context = load_scope.set(observer.scope(["request"]))
    try:
        task = route.Load(ids, indexes, destinations)
    finally:
        load_scope.reset(context)
    assert not messages  # submission/possibly fast native completion is not Wait
    native.EarlyReleaseReservation(ref(), cold["handle"])
    assert batch.protected_bytes == 0  # native load owns its own references now
    route.Wait(task)
    assert [m["op"] for m in messages] == ["consumed"]
    np.testing.assert_array_equal(source, target)
    del cold, batch, route
    gc.collect()
    assert ref() is None


def test_dump_guard_delegates_exact_native_arguments_and_rejects_before_io(monkeypatch):
    import pytest
    from unittest.mock import Mock
    pipeline = Mock()
    route = _ReservedLoad(pipeline)
    ids, indexes, addresses = object(), [0, 1], object()
    submit = Mock(return_value=19)
    monkeypatch.setattr(native, "EarlyDump", submit)
    assert route.Dump(ids, indexes, addresses, 17) == 19
    submit.assert_called_once_with(pipeline, ids, indexes, addresses, 17)
    pipeline.Dump.assert_not_called()
    errors = []
    route.observer = Consumer("w0.0", lambda message: None, errors.append)
    route.observer.domain_active = True
    submit.side_effect = native.EarlyCapacityRejected("before I/O")
    with pytest.raises(native.StoreNotFoundError):
        route.Dump(ids, indexes, addresses, 17)
    assert not errors


def test_failed_unscoped_native_io_fences_active_domain_only(monkeypatch):
    import pytest
    from unittest.mock import Mock
    for method in ("Load", "Dump", "Wait"):
        for active in (False, True):
            pipeline = Mock()
            failure = RuntimeError("native task error")
            submit = Mock(side_effect=failure)
            if method == "Wait":
                pipeline.Wait = submit
            else:
                monkeypatch.setattr(native, "Early" + method, submit)
            errors = []
            route = _ReservedLoad(pipeline)
            route.observer = Consumer("w0.0", lambda message: None, errors.append)
            route.observer.domain_active = active
            args = (7,) if method == "Wait" else (np.zeros(0, dtype=np.uint8), [], object())
            with pytest.raises(RuntimeError) as caught:
                getattr(route, method)(*args)
            assert caught.value is failure
            assert bool(errors) is active
            expected = args if method == "Wait" else (pipeline, *args, *( [()] if method == "Load" else []))
            submit.assert_called_once_with(*expected)


def test_real_no_space_binding_rejects_without_writing_and_retry_succeeds(tmp_path):
    import pytest
    store_dir = Path(native.__file__).resolve().parent.parent
    config = dict(storage_backends=[str(tmp_path)], device_id=0,
                  tensor_size=1 << 20, shard_size=1 << 20, block_size=1 << 20,
                  data_dir_shard_bytes=1, posix_data_trans_concurrency=1,
                  posix_lookup_concurrency=1, posix_io_engine="psync", io_direct=False,
                  store_health={"enabled": False})
    pipeline = native.PipelineStore()
    pipeline.Stack("EarlyPosix", str(store_dir / "posix/libposixstore.so"), config)
    pipeline.Stack("EarlyCache", str(store_dir / "cache/libcachestore.so"),
                   dict(config, unique_id=uuid.uuid4().hex,
                        cache_buffer_capacity_gb=1, share_buffer_enable=False,
                        cache_load_exclusive_buffer_number=128,
                        waiting_queue_depth=8, running_queue_depth=16,
                        cache_stream_number=1))
    ids = np.frombuffer(b"".join(i.to_bytes(16, "little") for i in range(1025)), dtype=np.uint8)
    indexes = array.array("Q", [0] * 1025)
    data = np.full(1 << 20, 0x56, dtype=np.uint8)
    addresses = np.full((1025, 1), data.ctypes.data, dtype=np.uint64)
    # v0.8.0 creates POSIX GC control files during Setup. Capacity rejection
    # must leave that initial file set unchanged and create no KV data files.
    setup_files = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    for operation in (lambda: native.EarlyLoad(pipeline, ids, indexes, addresses, []),
                      lambda: native.EarlyDump(pipeline, ids, indexes, addresses, 0)):
        with pytest.raises(native.EarlyCapacityRejected):
            operation()
        assert {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()} == setup_files
    # The failed task left no permanent LOADING owner or byte claim.
    task = native.EarlyDump(pipeline, ids[:16], array.array("Q", [0]), addresses[:1], 0)
    pipeline.Wait(task)
    destination = np.zeros_like(data)
    task = native.EarlyLoad(pipeline, ids[:16], array.array("Q", [0]),
                            np.array([[destination.ctypes.data]], dtype=np.uint64), [])
    pipeline.Wait(task)
    np.testing.assert_array_equal(data, destination)


def test_real_binding_capacity_returns_protected_prefix_not_entire_lookup(tmp_path):
    store_dir = Path(native.__file__).resolve().parent.parent
    shard = 1 << 20
    config = dict(storage_backends=[str(tmp_path)], device_id=0,
                  tensor_size=shard, shard_size=shard, block_size=2 * shard,
                  data_dir_shard_bytes=1, posix_data_trans_concurrency=1,
                  posix_lookup_concurrency=1, posix_io_engine="psync", io_direct=False,
                  store_health={"enabled": False})
    blocks = [uuid.uuid4().bytes for _ in range(3)]
    block_ids = np.frombuffer(b"".join(blocks), dtype=np.uint8)
    ids = np.frombuffer(b"".join(block for block in blocks for _ in range(2)), dtype=np.uint8)
    indices = array.array("Q", [0, 1] * 3)
    source = np.arange(6 * shard, dtype=np.uint8).reshape(6, shard)
    addresses = np.array([[row.ctypes.data] for row in source], dtype=np.uint64)
    seed = native.PipelineStore()
    seed.Stack("Posix", str(store_dir / "posix/libposixstore.so"), config)
    seed.Wait(seed.Dump(ids, indices, addresses))
    del seed
    pipeline = native.PipelineStore()
    pipeline.Stack("EarlyPosix", str(store_dir / "posix/libposixstore.so"), config)
    pipeline.Stack("EarlyCache", str(store_dir / "cache/libcachestore.so"),
                   dict(config, unique_id=uuid.uuid4().hex, cache_buffer_capacity_gb=1,
                        share_buffer_enable=False, cache_load_exclusive_buffer_number=512,
                        waiting_queue_depth=8, running_queue_depth=16, cache_stream_number=1))
    domain = native.EarlyDomainInfo(pipeline)
    assert domain["reservable_nodes"] == 512
    # Use valid native minimum sizing; another consumer holds 508 actual slots.
    # The tested request then has four slots, i.e. two complete blocks.
    held_blocks = [uuid.uuid4().bytes for _ in range(254)]
    held_ids = np.frombuffer(b"".join(b for b in held_blocks for _ in range(2)), dtype=np.uint8)
    held_ptrs = np.full((508, 1), source[0].ctypes.data, dtype=np.uint64)
    pipeline.Wait(native.EarlyDump(pipeline, held_ids, array.array("Q", [0, 1] * 254), held_ptrs, 0))
    held = native.EarlyReservePrefix(pipeline, np.frombuffer(b"".join(held_blocks), dtype=np.uint8))
    assert held["total_hit_blocks"] == 254 and held["remaining_l2_work"] == 0
    r = native.EarlyReservePrefix(pipeline, block_ids)
    assert r["total_hit_blocks"] == 3 and r["batch"].protected_bytes == 0
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        progress = r["batch"].step(r["batch"].window_bytes)
        if progress["done"]:
            break
        time.sleep(.001)
    assert progress["done"] and progress["capacity_truncated"]
    assert progress["total_hit_blocks"] == 2 and progress["inflight_bytes"] == 0
    assert r["batch"].protected_bytes == 4 * shard
    target = np.zeros((2, shard), dtype=np.uint8)
    task = native.EarlyLoad(pipeline, ids[:32], array.array("Q", [0, 1]),
                            np.array([[row.ctypes.data] for row in target], dtype=np.uint64), [r["handle"]])
    native.EarlyReleaseReservation(pipeline, r["handle"])
    pipeline.Wait(task)
    np.testing.assert_array_equal(target, source[:2])
    # Finishing does not delete reusable native DRAM data.
    warm = native.EarlyReservePrefix(pipeline, block_ids[:16])
    assert warm["total_hit_blocks"] == 1 and warm["remaining_l2_work"] == 0
    native.EarlyReleaseReservation(pipeline, warm["handle"])
    native.EarlyReleaseReservation(pipeline, held["handle"])


@pytest.mark.parametrize("block_count", [1, 115, 384])
def test_reserved_load_scratch_lifetime_with_repeated_blocks(tmp_path, block_count):
    """Returned DMA pins outlive task-local lookup storage and reservations."""
    store_dir = Path(native.__file__).resolve().parent.parent
    shard_bytes, layers = 4096, 4
    config = dict(storage_backends=[str(tmp_path)], device_id=0,
                  tensor_size=shard_bytes, shard_size=shard_bytes,
                  block_size=layers * shard_bytes, data_dir_shard_bytes=1,
                  posix_data_trans_concurrency=1, posix_lookup_concurrency=1,
                  posix_io_engine="psync", io_direct=False,
                  store_health={"enabled": False})
    blocks = [uuid.uuid4().bytes for _ in range(block_count)]
    source = np.arange(block_count * layers * shard_bytes, dtype=np.uint8)
    source = source.reshape(block_count * layers, shard_bytes)
    source ^= (np.arange(block_count * layers) % 251).astype(np.uint8)[:, None]
    ids = np.frombuffer(b"".join(b for b in blocks for _ in range(layers)), dtype=np.uint8)
    addresses = np.array([[row.ctypes.data] for row in source], dtype=np.uint64)
    seed = native.PipelineStore()
    seed.Stack("Posix", str(store_dir / "posix/libposixstore.so"), config)
    seed.Wait(seed.Dump(ids, array.array("Q", list(range(layers)) * block_count), addresses))
    del seed

    config.update(posix_io_engine="aio", io_direct=True,
                  cache_full_block_load=True, cache_full_block_l1=True)
    pipeline = native.PipelineStore()
    pipeline.Stack("EarlyPosix", str(store_dir / "posix/libposixstore.so"), config)
    pipeline.Stack("EarlyCache", str(store_dir / "cache/libcachestore.so"),
                   dict(config, unique_id=uuid.uuid4().hex,
                        cache_buffer_capacity_gb=1, share_buffer_enable=False,
                        cache_load_exclusive_buffer_number=512,
                        waiting_queue_depth=8, running_queue_depth=16,
                        cache_stream_number=1))
    reservation = native.EarlyReservePrefix(
        pipeline, np.frombuffer(b"".join(blocks), dtype=np.uint8))
    batch = reservation["batch"]
    deadline = time.monotonic() + 10
    while True:
        progress = batch.step(batch.window_bytes)
        if progress["done"]:
            break
        assert time.monotonic() < deadline
        time.sleep(.001)
    assert progress["total_hit_blocks"] == block_count
    # Nonconsecutive duplicates share one lookup but retain separate layer views.
    # The largest case also exceeds the small task-local allocation buffer.
    order = list(range(block_count)) + list(reversed(range(block_count)))
    layer_ids = [i % layers for i in range(len(order))]
    target = np.zeros((len(order), shard_bytes), dtype=np.uint8)
    task = native.EarlyLoad(
        pipeline, np.frombuffer(b"".join(blocks[i] for i in order), dtype=np.uint8),
        array.array("Q", layer_ids),
        np.array([[row.ctypes.data] for row in target], dtype=np.uint64),
        [reservation["handle"]])
    native.EarlyReleaseReservation(pipeline, reservation["handle"])
    del reservation, batch
    gc.collect()
    pipeline.Wait(task)
    expected = source[[block * layers + layer for block, layer in zip(order, layer_ids)]]
    np.testing.assert_array_equal(target, expected)



def test_mixed_layer_h2d_completes_before_later_layers_are_read(tmp_path):
    """Real AIO offsets and native views; no device or throughput assertion."""
    store_dir = Path(native.__file__).resolve().parent.parent
    layers, block_count, shard_bytes = 3, 2, 4096
    config = dict(
        storage_backends=[str(tmp_path)], device_id=0, tensor_size=shard_bytes,
        shard_size=shard_bytes, block_size=layers * shard_bytes,
        data_dir_shard_bytes=1, posix_data_trans_concurrency=1,
        posix_lookup_concurrency=1, posix_io_engine="psync", io_direct=False,
        store_health={"enabled": False},
    )
    blocks = [uuid.uuid4().bytes for _ in range(block_count)]
    ids = np.frombuffer(b"".join(b for b in blocks for _ in range(layers)), dtype=np.uint8)
    indexes = array.array("Q", list(range(layers)) * block_count)
    source = np.arange(block_count * layers * shard_bytes, dtype=np.uint8).reshape(
        block_count, layers, shard_bytes
    )
    source ^= np.arange(block_count * layers, dtype=np.uint8).reshape(block_count, layers, 1)
    addresses = np.array([[row.ctypes.data] for row in source.reshape(-1, shard_bytes)], dtype=np.uint64)
    seed = native.PipelineStore()
    seed.Stack("Posix", str(store_dir / "posix/libposixstore.so"), config)
    seed.Wait(seed.Dump(ids, indexes, addresses))
    del seed
    config.update(posix_io_engine="aio", io_direct=True,
                  cache_full_block_l1=True, cache_full_block_load=True)
    pipeline = native.PipelineStore()
    pipeline.Stack("EarlyPosix", str(store_dir / "posix/libposixstore.so"), config)
    pipeline.Stack("EarlyCache", str(store_dir / "cache/libcachestore.so"), dict(
        config, unique_id=uuid.uuid4().hex, cache_buffer_capacity_gb=1,
        share_buffer_enable=False, cache_load_exclusive_buffer_number=128,
        waiting_queue_depth=8, running_queue_depth=16, cache_stream_number=1,
    ))
    block_ids = np.frombuffer(b"".join(blocks), dtype=np.uint8)
    reservation = native.EarlyReservePrefix(pipeline, block_ids, True)
    batch = reservation["batch"]
    assert not batch.activate()["done"]
    assert batch.prepare_mixed() and batch.can_consume_partially
    group = batch.use_layer_reads(first_layer_members=1)
    assert batch.read_unit_bytes == shard_bytes
    assert group is not None
    assert batch.use_layer_reads() is group
    assert batch.use_layer_reads(group) is group
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        assert all(item is group for item in pool.map(lambda _: batch.use_layer_reads(), range(4)))
    target = np.zeros_like(source)
    messages = []
    observer = Consumer("consumer", messages.append, lambda reason: pytest.fail(reason))
    observer.bind({"request": dict(
        key="candidate", attempt="attempt", grant=1, expected=blocks,
        mixed_layer_load=True, protected_hit=block_count,
    )}, list(range(layers)))
    route = _ReservedLoad(pipeline)
    route.reservations = []
    route.observer = observer
    for layer in range(layers):
        destinations = np.array([[target[b, layer].ctypes.data] for b in range(block_count)], dtype=np.uint64)
        context = load_scope.set(observer.scope(["request"]))
        try:
            task = route.Load(block_ids, array.array("Q", [layer] * block_count), destinations)
        finally:
            load_scope.reset(context)
        assert not pipeline.Check(task)
        batch.step(block_count * shard_bytes)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            progress = batch.step(0)
            if pipeline.Check(task):
                break
            time.sleep(.001)
        else:
            pytest.fail("layer read/H2D did not complete")
        route.Wait(task)
        np.testing.assert_array_equal(target[:, layer], source[:, layer])
        assert batch.snapshot()["l2_read_bytes"] == (layer + 1) * block_count * shard_bytes
        assert progress["done"] is (layer == layers - 1)
        assert bool(messages) is (layer == layers - 1)
    assert [message["op"] for message in messages] == ["consumed"]
    native.EarlyReleaseReservation(pipeline, reservation["handle"])
