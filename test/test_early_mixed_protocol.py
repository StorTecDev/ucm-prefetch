"""Partial offers retain the ordinary cohort drain and capacity protocols."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_early_owner_protocol import Cluster, blocks, early, owner


mixed = __import__("owner_protocol_source.early_mixed", fromlist=["CandidateIdentity"])
owner_worker = __import__(
    "owner_protocol_source.early_owner_worker", fromlist=["OwnerWorker"]
)


def granted_job():
    cluster = Cluster()
    for capability in cluster.b.capabilities.values():
        capability["mixed_l1"] = True
    job = cluster.job()
    cluster.message(job, "lookup_complete", hit=4)
    cluster.message(job, "execution_request", batch=0, begin=0, count=4)
    assert job["execution_grants"]
    return cluster, job


def offer(cluster, job, **overrides):
    message = dict(grant=job["grant"], hit=4)
    message.update(overrides)
    cluster.message(job, "mixed_offer", **message)


def test_offer_is_not_ready_or_capacity_completion_and_is_idempotent():
    cluster, job = granted_job()
    claim = job["domain"]["execution"].claims[job["key"]]
    held = set(claim.held)
    offer(cluster, job)
    offer(cluster, job)
    assert job["status"] == "PENDING"
    assert not claim.completed and claim.held == held
    sent = [message for _, message in cluster.out if message["op"] == "mixed_offer"]
    assert len(sent) == 1 and sent[0]["hit"] == 4
    assert not any(message["op"] == "result" for _, message in cluster.out)


def test_partial_consumption_retires_only_after_all_workers_and_owner_drain():
    cluster, job = granted_job()
    offer(cluster, job)
    window = job["domain"]["execution"]
    cluster.message(job, "consumed", "w0.0")
    assert not job.get("retiring")
    cluster.message(job, "consumed", "w0.1")
    assert job["retiring"] and window.used == 4
    cluster.message(job, "quiesced", "w0.0")
    cluster.message(job, "owner_drained")
    assert job["key"] in window.claims
    cluster.message(job, "quiesced", "w0.1")
    assert job["key"] in window.claims
    cluster.message(job, "owner_drained")
    assert job["key"] not in window.claims and window.used == 0


@pytest.mark.parametrize("missing", ["lookup", "grant", "cohort", "hit", "generation"])
def test_offer_without_protocol_proof_fences_and_retains_capacity(missing):
    cluster, job = granted_job()
    overrides = {}
    if missing == "lookup":
        del job["storage_hit"]
    elif missing == "grant":
        job["domain"]["execution"].claims[job["key"]].held.clear()
    elif missing == "cohort":
        cluster.b.capabilities["w0.1"]["mixed_l1"] = False
    elif missing == "hit":
        overrides["hit"] = 3
    else:
        overrides["grant"] = job["grant"] + 1
    offer(cluster, job, **overrides)
    assert cluster.b.fenced
    assert job["key"] in job["domain"]["execution"].claims
    assert not any(message["op"] == "mixed_offer" for _, message in cluster.out)


def test_stale_or_foreign_offer_cannot_authorize_consumption():
    cluster, job = granted_job()
    cluster.b.receive(
        "w0.1",
        dict(
            op="mixed_offer",
            key=job["key"],
            attempt=job["attempt"],
            grant=job["grant"],
            hit=4,
        ),
    )
    cluster.b.receive(
        job["owner"],
        dict(
            op="mixed_offer", key=job["key"], attempt="stale", grant=job["grant"], hit=4
        ),
    )
    cluster.message(job, "consumed", "w0.0")
    cluster.message(job, "consumed", "w0.1")
    assert not job.get("mixed_offer") and not job.get("retiring")
    assert not cluster.b.fenced


def test_cancel_before_offer_cannot_revive_attempt():
    cluster, job = granted_job()
    cluster.b.receive(job["client"], dict(op="cancel", key=job["key"]))
    offer(cluster, job)
    assert job["status"] == "CANCELLED"
    assert not job.get("mixed_offer")
    assert not cluster.b.fenced


def worker_fixture():
    job = early.WorkerJob(
        "candidate",
        blocks(4),
        owner="w0.0",
        attempt="attempt",
        grant=1,
        deferred=True,
        reserve_done=True,
        lookup_finished=True,
    )
    native = SimpleNamespace(can_consume_partially=True)
    part = early.WorkerBatch(
        0,
        0,
        dict(total_hit_blocks=4, batch=native),
        eligible=True,
        activated=True,
    )
    job.batches = [part]
    worker = SimpleNamespace(
        condition=threading.Condition(threading.RLock()),
        jobs={job.key: job},
        control=Mock(),
        store=Mock(),
        _release=Mock(),
        _hit=early.EarlyWorker._hit,
        connector=SimpleNamespace(tp_rank=0),
    )
    worker._prepare_mixed_read_plan = (
        lambda job: early.EarlyWorker._prepare_mixed_read_plan(worker, job)
    )
    protocol = owner_worker.OwnerWorker(
        worker, dict(ready=False, mixed_l1=True), "w0.0"
    )
    return worker, protocol, job, part


def test_publication_precedes_send_and_pending_retire_keeps_pins():
    worker, protocol, job, _ = worker_fixture()
    worker.control.send.side_effect = lambda message: (
        protocol.receive(dict(op="retire", key=job.key, attempt=job.attempt))
        if message["op"] == "mixed_offer"
        else None
    )
    protocol.offer_mixed(job)
    assert job.mixed_offer is not None and not job.ready
    worker._release.assert_not_called()
    protocol.receive(dict(op="release_owner", key=job.key, attempt=job.attempt))
    worker._release.assert_called_once_with(job)


@pytest.mark.parametrize(
    "blocked",
    [
        "disabled",
        "lookup",
        "activation",
        "capacity",
        "partial",
        "cancelled",
        "truncated",
    ],
)
def test_offer_requires_actual_full_prefix_protection(blocked):
    worker, protocol, job, part = worker_fixture()
    if blocked == "disabled":
        protocol.capability["mixed_l1"] = False
    elif blocked == "lookup":
        job.lookup_finished = False
    elif blocked == "activation":
        part.activated = False
    elif blocked == "capacity":
        part.waiting_capacity = True
    elif blocked == "partial":
        part.reservation["batch"].can_consume_partially = False
    elif blocked == "cancelled":
        job.cancelled = True
    else:
        job.capacity_end = 3
    protocol.offer_mixed(job)
    assert job.mixed_offer is None
    worker.control.send.assert_not_called()


def test_failed_published_producer_fences_instead_of_releasing_live_sources():
    worker, protocol, job, _ = worker_fixture()
    protocol.offer_mixed(job)
    protocol.answer(job, "read failed")
    assert protocol.fatal
    worker._release.assert_not_called()
    assert not job.ready


def scheduler_fixture():
    scheduler = early.EarlyScheduler.__new__(early.EarlyScheduler)
    scheduler.lock = threading.RLock()
    scheduler.ready_reserve = early.ReadyReserve(12)
    job = early.Job(
        object(),
        (),
        (),
        key="candidate",
        blocks=blocks(4),
        owner="w0.0",
        attempt="attempt",
        grant=1,
    )
    scheduler.by_key = {job.key: job}
    return scheduler, job


def test_scheduler_offer_does_not_enter_ready_reserve_or_change_hit():
    scheduler, job = scheduler_fixture()
    message = dict(
        op="mixed_offer",
        key=job.key,
        attempt=job.attempt,
        grant=job.grant,
        owner=job.owner,
        hit=4,
    )
    scheduler.receive(message)
    scheduler.receive(message)
    assert job.state == "PENDING" and job.hit == 0
    assert job.mixed_offer.hit == 4
    assert not scheduler.ready_reserve.attempts


@pytest.mark.parametrize("change", ["attempt", "grant", "owner", "cancelled", "ready"])
def test_scheduler_rejects_stale_offer_without_mutating_job(change):
    scheduler, job = scheduler_fixture()
    message = dict(
        op="mixed_offer",
        key=job.key,
        attempt=job.attempt,
        grant=job.grant,
        owner=job.owner,
        hit=4,
    )
    if change in ("cancelled", "ready"):
        job.state = change.upper()
    elif change == "grant":
        message["grant"] = 2
    else:
        message[change] = "another"
    scheduler.receive(message)
    assert job.mixed_offer is None


def test_mixed_native_scope_requires_all_descriptors_to_be_protected():
    from test_early_owner_protocol import consumer, start_load, ticket

    observer = consumer.Consumer("w0.1", Mock(), Mock())
    candidate = dict(ticket(), mixed_layer_load=True, protected_hit=2)
    observer.bind({"r": candidate}, [0, 1])
    token = start_load(observer, "r", blocks(2), 0)
    assert observer.mixed_load(token)
    observer.complete(token, 1, True)
    invalid = start_load(observer, "r", blocks(3), 1)
    with pytest.raises(RuntimeError, match="unprotected"):
        observer.mixed_load(invalid)
    observer.rejected(invalid)


def test_mixed_and_normal_owned_requests_share_one_native_task_safely():
    import numpy as np
    from test_early_owner_protocol import consumer, ticket

    observer = consumer.Consumer("w0.1", Mock(), Mock())
    normal = ticket("normal", expected=blocks(4)[2:])
    candidate = dict(ticket(), mixed_layer_load=True, protected_hit=2)
    observer.bind({"r": candidate, "normal": normal}, [0, 1])
    scope = consumer.load_scope.set(observer.scope(["r", "normal"]))
    try:
        token = observer.begin(
            np.frombuffer(b"".join(blocks(4)), dtype=np.uint8),
            np.zeros(4, dtype=np.uint64),
        )
    finally:
        consumer.load_scope.reset(scope)
    assert observer.mixed_load(token)
    observer.complete(token, 1, True)
    assert all(state["active"] == 0 for state in observer.generations.values())


def test_mixed_context_retires_before_drain_and_releases_only_on_forget():
    from test_early_owner_protocol import consumer, start_load, ticket

    sent = []
    observer = consumer.Consumer("w0.1", sent.append, Mock())
    candidate = dict(ticket(), mixed_layer_load=True, protected_hit=2)
    observer.bind({"r": candidate}, [0, 1])
    state = observer.generations[("g", "a-g")]
    context = state["mixed_context"]
    token = start_load(observer, "r", blocks(2), 0)
    assert context.phase is mixed.CandidatePhase.CONSUMING
    observer.retire("g", "a-g")
    assert context.phase is mixed.CandidatePhase.RETIRING
    assert not sent
    observer.forget("g", "a-g")
    assert ("g", "a-g") in observer.generations
    observer.complete(token, 1, True)
    assert [message["op"] for message in sent] == ["quiesced"]
    assert context.phase is mixed.CandidatePhase.RETIRING
    observer.forget("g", "a-g")
    assert context.phase is mixed.CandidatePhase.RELEASED


def test_retired_metadata_cannot_create_a_live_mixed_context():
    from test_early_owner_protocol import consumer, start_load, ticket

    observer = consumer.Consumer("w0.1", Mock(), Mock())
    observer.retire("g", "a-g")
    observer.bind({"r": dict(ticket(), mixed_layer_load=True, protected_hit=2)}, [0])
    assert observer.generations[("g", "a-g")].get("mixed_context") is None
    with pytest.raises(RuntimeError, match="retired"):
        start_load(observer, "r", blocks(2), 0)


@pytest.mark.parametrize("change", ["grant", "mode"])
def test_mixed_metadata_cannot_change_generation_or_downgrade_to_ready(change):
    from test_early_owner_protocol import consumer, ticket

    faults = []
    observer = consumer.Consumer("w0.1", Mock(), faults.append)
    candidate = dict(ticket(), mixed_layer_load=True, protected_hit=2)
    observer.bind({"r": candidate}, [0])
    changed = dict(candidate)
    changed["grant" if change == "grant" else "mixed_layer_load"] = (
        2 if change == "grant" else False
    )
    with pytest.raises(RuntimeError, match="metadata changed"):
        observer.bind({"r": changed}, [0])
    assert faults


def test_owner_binding_only_signals_layer_plan_and_never_calls_native_inline():
    worker, protocol, job, part = worker_fixture()
    part.reservation["batch"].use_layer_reads = Mock()
    protocol.offer_mixed(job)
    metadata = SimpleNamespace(
        early_owners={
            "request": dict(
                key=job.key,
                attempt=job.attempt,
                owner=job.owner,
                grant=job.grant,
                protected_hit=4,
                expected=blocks(4),
                mixed_layer_load=True,
            )
        }
    )
    protocol.bind(metadata)
    assert job.mixed_selected
    part.reservation["batch"].use_layer_reads.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_existing_data_thread_prepares_and_switches_only_selected_candidates(enabled):
    worker, protocol, job, part = worker_fixture()
    protocol.capability["mixed_l1"] = enabled
    worker.owner_protocol = protocol
    worker._answer = Mock()
    worker.preparing = []
    part.reservation["handle"] = 1
    native = part.reservation["batch"]
    events = []
    native.prepare_mixed = Mock(side_effect=lambda: events.append("prepare") or True)
    native.use_layer_reads = Mock(
        side_effect=lambda **kwargs: events.append("layers") or Mock()
    )
    native.step = Mock(
        side_effect=lambda available: events.append("step")
        or dict(
            done=False,
            advanced=True,
            inflight_bytes=0,
            can_submit=True,
            remaining_l2_work=4,
        )
    )
    assert early.EarlyWorker._step(worker, job, part, 64)
    assert events == (["prepare", "step"] if enabled else ["step"])
    assert not job.mixed_selected
    if enabled:
        job.mixed_selected = True
        assert early.EarlyWorker._step(worker, job, part, 64)
        assert early.EarlyWorker._step(worker, job, part, 64)
        assert events == ["prepare", "step", "layers", "step", "step"]
        native.use_layer_reads.assert_called_once()
        native.prepare_mixed.assert_called_once()
    else:
        native.prepare_mixed.assert_not_called()
        native.use_layer_reads.assert_not_called()
    worker._answer.assert_not_called()


def test_layer_plan_failure_uses_existing_fence_and_keeps_published_pins():
    worker, protocol, job, part = worker_fixture()
    protocol.offer_mixed(job)
    worker.owner_protocol = protocol
    worker._answer = protocol.answer
    worker.preparing = []
    part.reservation["handle"] = 1
    part.mixed_prepared = True
    job.mixed_selected = True
    native = part.reservation["batch"]
    native.use_layer_reads = Mock(side_effect=RuntimeError("lost layer plan"))
    native.step = Mock()
    assert early.EarlyWorker._step(worker, job, part, 64)
    assert protocol.fatal
    native.step.assert_not_called()
    worker._release.assert_not_called()


def test_selected_attempt_reuses_one_read_group_across_reservations():
    from copy import copy

    worker, protocol, job, first = worker_fixture()
    worker.owner_protocol = protocol
    worker._answer = Mock()
    worker.preparing = []
    job.mixed_selected = True
    first.mixed_prepared = True
    first.reservation["handle"] = 1
    first_native = first.reservation["batch"]
    group = object()
    first_native.use_layer_reads = Mock(return_value=group)
    progress = dict(done=False, advanced=True, inflight_bytes=0,
                    can_submit=True, remaining_l2_work=4)
    first_native.step = Mock(return_value=progress)
    second = copy(first)
    second.index = 1
    second.reservation = dict(first.reservation, handle=2)
    second_native = SimpleNamespace(
        use_layer_reads=Mock(return_value=group), step=Mock(return_value=progress))
    second.reservation["batch"] = second_native
    job.batches.append(second)
    assert early.EarlyWorker._step(worker, job, first, 64)
    second_native.use_layer_reads.assert_called_once_with(group)
    second_native.step.assert_not_called()
    assert early.EarlyWorker._step(worker, job, second, 64)
    first_native.use_layer_reads.assert_called_once_with(first_layer_members=2)
    second_native.use_layer_reads.assert_called_once_with(group)
    assert job.mixed_read_group is group
    fresh = early.WorkerJob(job.key, job.blocks, attempt="retry", grant=job.grant + 1)
    assert fresh.mixed_read_group is None


@pytest.mark.parametrize("completed_first", [False, True])
def test_first_layer_gate_counts_every_protected_reservation(completed_first):
    from copy import copy

    worker, _, job, first = worker_fixture()
    second = copy(first)
    group = Mock()
    first.done = completed_first
    first.reservation["batch"].use_layer_reads = Mock(return_value=group)
    second.reservation = dict(first.reservation, batch=SimpleNamespace(
        use_layer_reads=Mock(return_value=group)))
    job.batches.append(second)
    worker._prepare_mixed_read_plan(job)
    first.reservation["batch"].use_layer_reads.assert_called_once_with(
        first_layer_members=2)
    second.reservation["batch"].use_layer_reads.assert_called_once_with(group)
    assert all(part.mixed_layer_plan for part in job.batches)
    group.cancel.assert_not_called()


def test_first_layer_plan_failure_cancels_previously_registered_members():
    from copy import copy

    worker, _, job, first = worker_fixture()
    group = Mock()
    first.reservation["batch"].use_layer_reads = Mock(return_value=group)
    second = copy(first)
    second.reservation = dict(first.reservation, batch=SimpleNamespace(
        use_layer_reads=Mock(side_effect=RuntimeError("replan failed"))))
    job.batches.append(second)
    with pytest.raises(RuntimeError, match="replan failed"):
        worker._prepare_mixed_read_plan(job)
    group.cancel.assert_called_once_with()
    assert first.mixed_layer_plan and not second.mixed_layer_plan


def test_opened_first_layer_gate_returns_work_to_existing_admission_queue():
    worker, protocol, job, part = worker_fixture()
    worker.owner_protocol = protocol
    worker._answer = Mock()
    worker.preparing = []
    job.mixed_selected = True
    part.mixed_prepared = part.mixed_layer_plan = True
    part.can_submit = False
    part.reservation["handle"] = 1
    native = part.reservation["batch"]
    native.step = Mock(return_value=dict(
        done=False, advanced=True, inflight_bytes=0, can_submit=True,
        remaining_l2_work=4))
    assert early.EarlyWorker._step(worker, job, part, 0)
    assert worker.preparing == [(job, part)]
    assert early.EarlyWorker._step(worker, job, part, 0)
    assert worker.preparing == [(job, part)]
