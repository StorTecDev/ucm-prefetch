"""Partial offers retain the ordinary cohort drain and capacity protocols."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_early_owner_protocol import Cluster, blocks, early, owner


mixed = __import__(
    "owner_protocol_source.early_mixed", fromlist=["CandidateIdentity"]
)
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
    cluster.b.receive("w0.1", dict(op="mixed_offer", key=job["key"],
                                  attempt=job["attempt"], grant=job["grant"], hit=4))
    cluster.b.receive(job["owner"], dict(op="mixed_offer", key=job["key"],
                                       attempt="stale", grant=job["grant"], hit=4))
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
        "candidate", blocks(4), owner="w0.0", attempt="attempt", grant=1,
        deferred=True, reserve_done=True, lookup_finished=True,
    )
    native = SimpleNamespace(can_consume_partially=True)
    part = early.WorkerBatch(
        0, 0, dict(total_hit_blocks=4, batch=native),
        eligible=True, activated=True,
    )
    job.batches = [part]
    worker = SimpleNamespace(
        condition=threading.Condition(threading.RLock()),
        jobs={job.key: job}, control=Mock(), store=Mock(), _release=Mock(),
        _hit=early.EarlyWorker._hit, connector=SimpleNamespace(tp_rank=0),
    )
    protocol = owner_worker.OwnerWorker(
        worker, dict(ready=False, mixed_l1=True), "w0.0"
    )
    return worker, protocol, job, part


def test_publication_precedes_send_and_pending_retire_keeps_pins():
    worker, protocol, job, _ = worker_fixture()
    worker.control.send.side_effect = lambda message: (
        protocol.receive(dict(op="retire", key=job.key, attempt=job.attempt))
        if message["op"] == "mixed_offer" else None
    )
    protocol.offer_mixed(job)
    assert job.mixed_offer is not None and not job.ready
    worker._release.assert_not_called()
    protocol.receive(dict(op="release_owner", key=job.key, attempt=job.attempt))
    worker._release.assert_called_once_with(job)


@pytest.mark.parametrize("blocked", [
    "disabled", "lookup", "activation", "capacity", "partial", "cancelled", "truncated",
])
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
    job = early.Job(object(), (), (), key="candidate", blocks=blocks(4),
                    owner="w0.0", attempt="attempt", grant=1)
    scheduler.by_key = {job.key: job}
    return scheduler, job


def test_scheduler_offer_does_not_enter_ready_reserve_or_change_hit():
    scheduler, job = scheduler_fixture()
    message = dict(op="mixed_offer", key=job.key, attempt=job.attempt,
                   grant=job.grant, owner=job.owner, hit=4)
    scheduler.receive(message)
    scheduler.receive(message)
    assert job.state == "PENDING" and job.hit == 0
    assert job.mixed_offer.hit == 4
    assert not scheduler.ready_reserve.attempts


@pytest.mark.parametrize("change", ["attempt", "grant", "owner", "cancelled", "ready"])
def test_scheduler_rejects_stale_offer_without_mutating_job(change):
    scheduler, job = scheduler_fixture()
    message = dict(op="mixed_offer", key=job.key, attempt=job.attempt,
                   grant=job.grant, owner=job.owner, hit=4)
    if change in ("cancelled", "ready"):
        job.state = change.upper()
    elif change == "grant":
        message["grant"] = 2
    else:
        message[change] = "another"
    scheduler.receive(message)
    assert job.mixed_offer is None
