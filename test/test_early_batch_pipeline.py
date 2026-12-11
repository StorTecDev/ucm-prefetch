"""Real worker threads/control callbacks, mocked storage; no SSD/NPU claims."""

import importlib
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

package = ModuleType("batch_pipeline_source")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "ucm/integration/vllm")]
sys.modules[package.__name__] = package
early = importlib.import_module(package.__name__ + ".early_prefetch")


def wait(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline, "bounded worker test wait expired"
        time.sleep(0.002)


def wait_answer(worker, key):
    # State is published before the control message while holding this lock.
    # Observing READY without the lock does not imply its answer was sent.
    def answered():
        with worker.condition:
            return any(
                m.get("key") == key and m["op"] == "answer"
                for m in worker.control.messages
            )

    wait(answered)


class Control:
    def __init__(self, *args, **kwargs):
        self.messages = []

    def send(self, message):
        self.messages.append(message)

    def close(self):
        pass


@pytest.fixture
def worker():
    store = Mock()
    store.domain_info.return_value = dict(block_bytes=1, shard_bytes=1)
    connector = SimpleNamespace(
        use_request_async_load=False,
        store=store,
        tp_rank=0,
        tp_size=8,
        is_mla=True,
        unique_id="batch-unit",
        request_hasher=Mock(side_effect=lambda block: bytes(reversed(block))),
        _vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_index=0)
        ),
    )
    instance = early.EarlyWorker(connector, Control)
    yield instance
    instance.close()


def blocks(count):
    return [i.to_bytes(16, "little") for i in range(count)]


class Capability:
    shard_bytes = 1
    window_bytes = 2
    protection_limit_bytes = 10000
    protected_bytes = 100

    def __init__(self, work, submit=lambda: None, gate=None):
        self.work, self.submit, self.gate = work, submit, gate
        self.pending = self.reads = self.steps = 0
        self.cancelled = False
        self.discarded = False
        self.hit = work
        self.drained = threading.Event()

    def step(self, available):
        self.steps += 1
        advanced = False
        if self.pending and (self.gate is None or self.gate.is_set()):
            self.work -= self.pending
            self.pending = 0
            advanced = True
        if self.cancelled and not self.pending:
            self.protected_bytes = 0
            self.drained.set()
            raise RuntimeError("cancelled after draining")
        if (
            available
            and self.work > self.pending
            and not self.cancelled
            and not self.discarded
        ):
            self.submit()
            self.reads += 1
            if self.gate is None or self.gate.is_set():
                self.work -= 1
            else:
                self.pending += 1
            advanced = True
        done = self.work == 0 or (self.discarded and not self.pending)
        return dict(
            done=done,
            advanced=advanced,
            inflight_bytes=self.pending,
            can_submit=self.work > self.pending
            and not self.cancelled
            and not self.discarded,
            remaining_l2_work=self.work,
            l2_read_bytes=self.reads,
            l2_read_shards=self.reads,
            coalesced_shards=0,
            total_hit_blocks=self.hit if done else 0,
            capacity_truncated=False,
            discarded=self.discarded,
        )

    def discard(self):
        self.discarded = True

    def snapshot(self):
        return dict(
            l2_read_bytes=self.reads, completed_read_bytes=self.reads - self.pending
        )


def result(handle, hit, work):
    cap = Capability(work)
    cap.hit = hit
    return dict(handle=handle, total_hit_blocks=hit, remaining_l2_work=work, batch=cap)


def test_first_batch_reads_before_next_reserve_finishes(worker):
    reading = threading.Event()
    second_entered = threading.Event()
    allow_second = threading.Event()
    calls = []

    def reserve(ids):
        calls.append(ids)
        if len(calls) == 2:
            second_entered.set()
            assert reading.wait(2), "reserve still precedes all reads"
            assert allow_second.wait(2)
        reservation = result(len(calls), len(ids), len(ids))
        reservation["batch"].submit = reading.set
        return reservation

    worker.store.reserve_prefix.side_effect = reserve
    worker.receive(dict(op="reserve", key="overlap", request="r", blocks=blocks(96)))
    try:
        assert second_entered.wait(1)
        assert reading.wait(1)
        assert not worker.jobs["overlap"].ready  # no premature whole-request READY
        assert not worker.control.messages
    finally:
        allow_second.set()
    wait_answer(worker, "overlap")
    assert [len(ids) for ids in calls] == [32, 64]
    assert worker.control.messages[-1]["hit"] == 96
    worker.bind(
        SimpleNamespace(
            early_keys={"r": "overlap"},
            request_meta={"r": SimpleNamespace(load_block_ids=([b"a" * 16], []))},
        )
    )
    worker.store.set_load_reservations.assert_called_with([1, 2])
    worker.loaded({"r"})
    assert [
        call.args[0] for call in worker.store.release_reservation.call_args_list
    ] == [1, 2]


def test_all_l1_and_short_prefix_never_use_data_queue(worker):
    worker.store.reserve_prefix.side_effect = [result(1, 32, 0), result(2, 7, 0)]
    worker.receive(dict(op="reserve", key="short", blocks=blocks(512)))
    wait_answer(worker, "short")
    assert worker.control.messages[-1]["hit"] == 39
    assert worker.store.reserve_prefix.call_count == 2
    worker.store.prefetch_reserved.assert_not_called()
    assert not worker.preparing and not worker.selected


def test_late_reservation_after_cancel_is_released_without_more_candidates(worker):
    entered, finish = threading.Event(), threading.Event()

    def reserve(ids):
        entered.set()
        assert finish.wait(2)
        return result(7, len(ids), len(ids))

    worker.store.reserve_prefix.side_effect = reserve
    worker.receive(dict(op="reserve", key="cancel", blocks=blocks(512)))
    try:
        assert entered.wait(1)
        worker.receive(dict(op="release", key="cancel"))
    finally:
        finish.set()
    wait(lambda: worker.store.release_reservation.called)
    worker.store.release_reservation.assert_called_once_with(7)
    worker.store.prefetch_reserved.assert_not_called()
    assert not worker.control.messages


def test_later_lookup_failure_releases_earlier_batches_and_falls_back(worker):
    worker.store.reserve_prefix.side_effect = [
        result(1, 32, 0),
        RuntimeError("L2 failed"),
    ]
    worker.receive(dict(op="reserve", key="failed", blocks=blocks(96)))
    wait(lambda: worker.control.messages)
    assert worker.control.messages[-1]["state"] == "FAILED"
    worker.store.release_reservation.assert_called_once_with(1)
    assert not worker.jobs["failed"].ready


@pytest.mark.parametrize("mla, rank", [(True, 7), (False, 0), (False, 7)])
def test_each_block_identity_is_computed_once_across_batches(worker, mla, rank):
    worker.connector.is_mla, worker.connector.tp_rank = mla, rank
    handles = iter(range(1, 10))
    worker.store.reserve_prefix.side_effect = lambda ids: result(
        next(handles), len(ids), 0
    )
    message = dict(op="reserve", key="once", blocks=blocks(96))
    worker.receive(message)
    worker.receive(message)
    wait(lambda: worker.jobs["once"].ready)
    assert worker.store.reserve_prefix.call_count == 2
    assert worker.connector.request_hasher.call_count == (96 if not mla and rank else 0)
    submitted = [
        block
        for call in worker.store.reserve_prefix.call_args_list
        for block in call.args[0]
    ]
    assert submitted == (
        [bytes(reversed(block)) for block in message["blocks"]]
        if not mla and rank
        else message["blocks"]
    )


def test_hrrn_service_estimate_is_request_work_not_total_prefix(worker):
    long = early.WorkerJob(
        "long",
        blocks(512),
        entered=0,
        reserve_done=True,
        batches=[early.WorkerBatch(0, 0, result(1, 512, 1))],
    )
    short = early.WorkerJob(
        "short",
        blocks(2),
        entered=0,
        reserve_done=True,
        batches=[early.WorkerBatch(0, 0, result(2, 2, 4))],
    )
    assert worker.ratio(long, 10) == 11
    assert worker.ratio(long, 10) > worker.ratio(short, 10)


def enqueue(worker, key, handle, capability, age=0):
    reservation = result(handle, 32, capability.work)
    reservation["batch"] = capability
    batch = early.WorkerBatch(0, 0, reservation, entered=time.monotonic() - age)
    job = early.WorkerJob(
        key,
        [],
        entered=batch.entered,
        batches=[batch],
        reserve_done=True,
        lookup_finished=True,
    )
    worker.jobs[key] = job
    worker.preparing.append((job, batch))
    return job, batch


def test_pending_long_read_does_not_block_another_request(worker):
    gate = threading.Event()
    submitted = []
    long = Capability(1, submit=lambda: submitted.append("long"), gate=gate)
    short = Capability(1, submit=lambda: submitted.append("short"))
    with worker.condition:
        a, _ = enqueue(worker, "long", 1, long, age=100)
        b, _ = enqueue(worker, "short", 2, short)
        worker.condition.notify_all()
    try:
        wait(lambda: b.ready)
        assert not a.ready
        assert submitted[:2] == ["long", "short"]
        assert long.pending + short.pending <= 2
    finally:
        gate.set()
    wait(lambda: a.ready)
    worker.store.prefetch_reserved.assert_not_called()  # no synchronous whole-job waits


@pytest.mark.parametrize("minimum", [1, 16])
def test_window_is_shared_and_shutdown_drains_without_new_submissions(worker, minimum):
    worker.min_submit_reads = minimum
    gates = [threading.Event(), threading.Event()]
    submitted = []
    capabilities = [
        Capability(4, submit=lambda i=i: submitted.append(i), gate=gates[i])
        for i in range(2)
    ]

    def release(handle):
        cap = capabilities[handle - 1]
        cap.cancelled = True
        if not cap.pending:  # An unstarted reservation has no physical I/O to drain.
            cap.protected_bytes = 0
            cap.drained.set()

    worker.store.release_reservation.side_effect = release
    with worker.condition:
        for i, cap in enumerate(capabilities):
            enqueue(worker, str(i), i + 1, cap, age=20 - i)
        worker.condition.notify_all()
    closer = None
    try:
        wait(lambda: sum(cap.pending for cap in capabilities) == 2)
        time.sleep(0.02)
        assert len(submitted) == 2  # the window is per worker, not per request
        closer = threading.Thread(target=worker.close)
        closer.start()
        wait(lambda: all(cap.cancelled for cap in capabilities))
        assert closer.is_alive()
        assert all(cap.protected_bytes for cap in capabilities if cap.pending)
        assert len(submitted) == 2
    finally:
        for gate in gates:
            gate.set()
        if closer is not None:
            closer.join(2)
    assert closer is not None and not closer.is_alive()
    assert all(
        cap.drained.is_set() and cap.protected_bytes == 0 for cap in capabilities
    )
    assert len(submitted) == 2


def test_new_arrivals_do_not_preempt_selected_request(worker):
    with worker.condition:
        job, first = enqueue(worker, "first", 1, Capability(100), age=20)
        worker._choose()
        assert worker.selected == [(job, first)]
        worker.preparing.extend(worker.selected)
        worker.selected.clear()
        for i in range(10):
            enqueue(worker, "new" + str(i), i + 2, Capability(1), age=10)
        worker._choose()
        assert worker.selected == [(job, first)]
        worker.preparing.clear()
        worker.selected.clear()


def test_finish_and_load_failure_are_not_reported_as_completed_handoff(
    worker, monkeypatch
):
    logger = Mock()
    monkeypatch.setattr(early, "log", logger)
    with worker.condition:
        for key, handle in [("finished", 1), ("failed", 2), ("loaded", 3)]:
            worker.jobs[key] = early.WorkerJob(
                key,
                [],
                batches=[early.WorkerBatch(0, 0, result(handle, 1, 0), done=True)],
            )
            worker.request_keys[key] = key
    worker.finished(["finished"])
    worker.loaded(["failed"], reason="load_failure")
    worker.loaded(["loaded"])
    releases = [
        call.args
        for call in logger.info.call_args_list
        if call.args[0].startswith("UCM_EARLY released")
    ]
    assert [args[3] for args in releases] == ["finish", "load_failure", "handoff"]
    assert not worker.jobs
    assert worker.store.release_reservation.call_count == 3


class TruncatingCapability(Capability):
    def __init__(self, hit, gate):
        super().__init__(1, gate=gate)
        self.hit = hit

    def step(self, available):
        result = super().step(available)
        result["capacity_truncated"] = result["done"] and not self.discarded
        return result


@pytest.mark.parametrize("retained", [0, 7])
def test_capacity_cutoff_waits_for_submitted_tail_drain_and_never_requeries(
    worker, retained
):
    first_gate, tail_gate = threading.Event(), threading.Event()
    first, tail = TruncatingCapability(retained, first_gate), Capability(
        4, gate=tail_gate
    )
    first_result, tail_result = result(1, 32, 1), result(2, 64, 4)
    first_result["batch"], tail_result["batch"] = first, tail
    worker.store.reserve_prefix.side_effect = [first_result, tail_result]
    worker.receive(dict(op="reserve", key="cut", request="r", blocks=blocks(96)))
    try:
        wait(lambda: first.pending and tail.pending)
        first_gate.set()
        wait(lambda: worker.jobs["cut"].capacity_end is not None)
        assert not worker.jobs["cut"].ready
        assert tail.discarded and not tail.drained.is_set()
        before = tail.reads
        tail_gate.set()
        wait_answer(worker, "cut")
        assert tail.reads == before
        assert worker.control.messages[-1]["hit"] == retained
        assert worker.store.reserve_prefix.call_count == 2
        worker.bind(
            SimpleNamespace(
                early_keys={"r": "cut"},
                request_meta={
                    "r": SimpleNamespace(load_block_ids=(blocks(retained), []))
                },
            )
        )
        worker.store.set_load_reservations.assert_called_with([1] if retained else [])
        assert any(
            c.args == (2,) for c in worker.store.release_reservation.call_args_list
        )
    finally:
        first_gate.set()
        tail_gate.set()


def test_capacity_in_later_batch_preserves_completed_earlier_prefix(worker):
    gate = threading.Event()
    gate.set()
    last = result(2, 10, 1)
    last["batch"] = TruncatingCapability(3, gate)
    worker.store.reserve_prefix.side_effect = [result(1, 32, 0), last]
    worker.receive(dict(op="reserve", key="later", blocks=blocks(100)))
    wait_answer(worker, "later")
    assert worker.control.messages[-1]["hit"] == 35
    worker.store.release_reservation.assert_not_called()


def test_late_reserve_after_capacity_cutoff_releases_without_publishing(worker):
    entered, finish, gate = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def reserve(ids):
        calls.append(ids)
        if len(calls) == 1:
            r = result(1, 32, 1)
            r["batch"] = TruncatingCapability(2, gate)
            return r
        entered.set()
        assert finish.wait(2)
        return result(2, len(ids), 0)

    worker.store.reserve_prefix.side_effect = reserve
    worker.receive(dict(op="reserve", key="race", blocks=blocks(512)))
    try:
        assert entered.wait(1)
        gate.set()
        wait(lambda: worker.jobs["race"].capacity_end == 2)
        assert not worker.jobs["race"].ready
        finish.set()
        wait_answer(worker, "race")
        assert worker.control.messages[-1]["hit"] == 2
        assert len(worker.jobs["race"].batches) == 1
        worker.store.release_reservation.assert_called_once_with(2)
    finally:
        gate.set()
        finish.set()


def test_real_io_error_in_discarded_tail_is_failure_not_successful_capacity(worker):
    first_gate, tail_gate = threading.Event(), threading.Event()
    first = TruncatingCapability(7, first_gate)
    tail = Capability(4, gate=tail_gate)
    original = tail.step

    def faulty_step(available):
        result = original(available)
        if result["done"] and tail.discarded:
            raise OSError("backend fault after accepted tail I/O drain")
        return result

    tail.step = faulty_step
    a, b = result(1, 32, 1), result(2, 64, 4)
    a["batch"], b["batch"] = first, tail
    worker.store.reserve_prefix.side_effect = [a, b]
    worker.receive(dict(op="reserve", key="fault", blocks=blocks(96)))
    try:
        wait(lambda: first.pending and tail.pending)
        first_gate.set()
        wait(lambda: tail.discarded)
        tail_gate.set()
        wait_answer(worker, "fault")
        assert worker.control.messages[-1]["state"] == "FAILED"
    finally:
        first_gate.set()
        tail_gate.set()


@pytest.mark.parametrize(
    "first_work, expected", [(4, ["first", "first"]), (1, ["first", "next"])]
)
def test_hrrn_round_fills_window_and_backfills_unfinished_tail(
    worker, first_work, expected
):
    first_gate, next_gate = threading.Event(), threading.Event()
    submitted = []
    first = Capability(
        first_work, submit=lambda: submitted.append("first"), gate=first_gate
    )
    next_cap = Capability(4, submit=lambda: submitted.append("next"), gate=next_gate)
    with worker.condition:
        a, _ = enqueue(worker, "first", 1, first)
        b, _ = enqueue(worker, "next", 2, next_cap)
        a.entered, b.entered = 1, 2
        worker.condition.notify_all()
    try:
        wait(lambda: first.pending + next_cap.pending == 2)
        time.sleep(0.02)
        assert submitted == expected
        assert not a.ready and not b.ready
        first_gate.set()
        wait(lambda: a.ready)
        assert not b.ready  # READY can publish while the backfilled request drains.
        assert first.pending + next_cap.pending <= 2
    finally:
        first_gate.set()
        next_gate.set()
    wait(lambda: a.ready and b.ready)


def test_hrrn_capacity_wait_backfills_and_resumes(worker):
    released, next_gate = threading.Event(), threading.Event()

    class CapacityWait(Capability):
        def step(self, available):
            if not released.is_set():
                self.steps += 1
                return dict(
                    done=False,
                    advanced=False,
                    inflight_bytes=0,
                    can_submit=False,
                    remaining_l2_work=self.work,
                    waiting_capacity=True,
                    wait_epoch=0,
                )
            return super().step(available)

    first = CapacityWait(1)
    later = Capability(4, gate=next_gate)
    with worker.condition:
        a, batch = enqueue(worker, "first", 1, first)
        b, _ = enqueue(worker, "next", 2, later)
        a.entered, b.entered = 1, 2
        worker.condition.notify_all()
    try:
        wait(lambda: batch.waiting_capacity and later.pending == 2)
        assert not a.ready and not b.ready and first.reads == 0
        released.set()
        next_gate.set()
        with worker.condition:
            worker.release_serial += 1
            worker.condition.notify_all()
        wait(lambda: a.ready and b.ready)
        assert not batch.waiting_capacity and first.reads == 1
    finally:
        released.set()
        next_gate.set()


def test_hrrn_orders_batches_and_skips_resource_blocked_jobs(worker):
    with worker.condition:
        a, first = enqueue(worker, "first", 1, Capability(3))
        b, other = enqueue(worker, "next", 2, Capability(3))
        # The first request has two batches; its age must outweigh that work
        # to win whole-request HRRN before exercising batch-order recovery.
        now = time.monotonic()
        a.entered, b.entered = now - 60, now - 10
        second = early.WorkerBatch(1, 32, result(3, 32, 3))
        a.batches.append(second)
        worker.preparing.insert(0, (a, second))
        worker._choose()
        assert worker.selected == [(a, first)]
        worker.selected.clear()
        first.waiting_capacity, first.can_submit = True, False
        worker.preparing.append((a, first))
        worker._choose()
        assert worker.selected == [(b, other)]
        worker.selected.clear()
        first.waiting_capacity, first.done = False, True
        worker._choose()
        assert worker.selected == [(a, second)]
        worker.preparing.clear()
        worker.selected.clear()


def test_returned_credit_does_not_hide_pending_task_from_completion_polling(
    worker, monkeypatch
):
    """Credit can reach zero before the last callback publishes task completion."""
    finish, observed = threading.Event(), threading.Event()
    waits = []

    class CreditReturned(Capability):
        def step(self, available):
            self.steps += 1
            done = finish.is_set()
            return dict(
                done=done,
                advanced=self.steps == 1 or done,
                inflight_bytes=0,
                pending_read_tasks=0 if done else 1,
                can_submit=False,
                waiting_capacity=not done,
                wait_epoch=0,
                remaining_l2_work=0 if done else 1,
                l2_read_bytes=1,
                completed_read_bytes=1 if done else 0,
                total_hit_blocks=1,
                capacity_truncated=False,
            )

    cap = CreditReturned(1)
    original_wait = worker.condition.wait

    def record_wait(timeout=None):
        if cap.steps and not finish.is_set():
            waits.append(timeout)
            observed.set()
        return original_wait(timeout)

    monkeypatch.setattr(worker.condition, "wait", record_wait)
    worker.store.reserve_prefix.return_value = dict(
        handle=1, total_hit_blocks=1, remaining_l2_work=1, batch=cap
    )
    worker.receive(dict(op="reserve", key="credit", blocks=blocks(1)))
    try:
        assert observed.wait(1)
        assert waits[0] == 0.001  # Never take the two-second capacity-only sleep.
    finally:
        with worker.condition:
            finish.set()
            worker.condition.notify_all()
        wait(lambda: worker.jobs["credit"].ready)
        worker.receive(dict(op="release", key="credit"))


@pytest.mark.parametrize("flush", ["threshold", "deadline"])
def test_completed_credit_is_coalesced_but_bounded_in_time(worker, monkeypatch, flush):
    clock, submissions = [10.0], []
    drain = threading.Event()

    class GroupedCapability(Capability):
        window_bytes = 8

        def __init__(self):
            super().__init__(32)
            self.retired = 0

        def step(self, available):
            self.steps += 1
            if drain.is_set():
                self.pending = self.work = 0
            retired, self.retired = self.retired, 0
            self.pending -= retired
            self.work -= retired
            count = min(available, self.work - self.pending)
            if count:
                self.pending += count
                self.reads += count
                submissions.append(count)
            return dict(
                done=self.work == 0,
                advanced=bool(retired or count),
                inflight_bytes=self.pending,
                can_submit=self.work > self.pending,
                remaining_l2_work=self.work,
                total_hit_blocks=self.hit,
                l2_read_bytes=self.reads,
                l2_read_shards=self.reads,
                capacity_truncated=False,
            )

    monkeypatch.setattr(
        early,
        "time",
        SimpleNamespace(monotonic=lambda: clock[0], monotonic_ns=time.monotonic_ns),
    )
    cap = GroupedCapability()
    with worker.condition:
        worker.min_submit_reads, worker.submit_max_wait_ms = 4, 2
        job, batch = enqueue(worker, "coalesce", 1, cap)
        worker.condition.notify_all()
    try:
        wait(lambda: submissions == [8])
        cap.retired = 1
        wait(lambda: batch.inflight_bytes == 7)
        time.sleep(0.01)
        assert submissions == [8]  # One retired unit is not a new tiny task.
        if flush == "threshold":
            cap.retired = 3
            expected = 4
        else:
            clock[0] += 0.003
            expected = 1
        with worker.condition:
            worker.condition.notify_all()
        wait(lambda: len(submissions) == 2)
        assert submissions == [8, expected]
        assert cap.pending <= cap.window_bytes
    finally:
        drain.set()
        with worker.condition:
            worker.condition.notify_all()
        wait(lambda: job.ready)


@pytest.mark.parametrize(
    "config",
    [
        {"early_prefetch_min_submit_reads": 0},
        {"early_prefetch_min_submit_reads": 65},
        {"early_prefetch_min_submit_reads": True},
        {"early_prefetch_submit_max_wait_ms": 0},
        {"early_prefetch_submit_max_wait_ms": float("nan")},
    ],
)
def test_invalid_coalescing_config_rejected_before_threads(config):
    with pytest.raises(ValueError, match="early_prefetch_"):
        early.EarlyWorker(SimpleNamespace(store=Mock(), launch_config=config), Control)


@pytest.mark.parametrize("minimum", [1, 8])
def test_mixed_first_layer_can_use_credit_smaller_than_a_whole_block(worker, minimum):
    drain = threading.Event()
    submissions = []

    class LayerCapability(Capability):
        shard_bytes = window_bytes = 8
        read_unit_bytes = 1

        def __init__(self):
            super().__init__(16)
            self.retired = 0

        def step(self, available):
            if drain.is_set():
                self.pending = self.work = 0
            retired, self.retired = self.retired, 0
            self.pending -= retired
            self.work -= retired
            count = min(available, self.work - self.pending)
            if count:
                self.pending += count
                self.reads += count
                submissions.append(count)
            return dict(
                done=self.work == 0, advanced=bool(retired or count),
                inflight_bytes=self.pending, can_submit=self.work > self.pending,
                remaining_l2_work=self.work, total_hit_blocks=self.hit,
                l2_read_bytes=self.reads, l2_read_shards=self.reads,
                capacity_truncated=False,
            )

    cap = LayerCapability()
    with worker.condition:
        worker.min_submit_reads, worker.submit_max_wait_ms = minimum, 1
        job, batch = enqueue(worker, "mixed-credit", 1, cap)
        job.mixed_selected = True
        batch.mixed_prepared = batch.mixed_layer_plan = True
        worker.condition.notify_all()
    try:
        wait(lambda: submissions == [8])
        with worker.condition:
            cap.retired = 1
            worker.condition.notify_all()
        wait(lambda: len(submissions) == 2)
        assert submissions == [8, 1]
        assert cap.pending == cap.window_bytes
    finally:
        drain.set()
        with worker.condition:
            worker.condition.notify_all()
        wait(lambda: job.ready)
