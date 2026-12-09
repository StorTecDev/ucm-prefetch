"""Transactional candidate matching without an inference runtime."""

import importlib
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_early_mixed_protocol import mixed

match_module = importlib.import_module("owner_protocol_source.early_mixed_match")


def fixture(previous=False):
    request = SimpleNamespace(request_id="request")
    offer = mixed.ProtectedCandidateOffer(
        mixed.CandidateIdentity("key", "attempt", 1), "owner", 2
    )
    job = SimpleNamespace(
        key="key",
        attempt="attempt",
        grant=1,
        state="PENDING",
        dispatched=False,
        expected=None,
        mixed_offer=offer,
        mixed_context=None,
    )
    early = SimpleNamespace(
        lock=threading.RLock(),
        jobs={request.request_id: job},
        valid=lambda actual, query: actual is job and query is request,
    )
    connector = SimpleNamespace(_early=early, requests_meta={})
    original = object()
    if previous:
        connector.requests_meta[request.request_id] = original

    def lookup(query, hbm, actual, *, protected_hit):
        assert actual is job and protected_hit == 2
        connector.requests_meta[query.request_id] = object()
        actual.expected = (b"a", b"b")
        return 256, False

    connector._get_prepared_matched_tokens = Mock(side_effect=lookup)
    return connector, request, job, original


@pytest.mark.parametrize("previous", [False, True])
def test_unselected_match_restores_metadata_without_cancelling_prefetch(previous):
    connector, request, job, original = fixture(previous)
    with match_module.MixedMatch(connector, request, job) as match:
        assert match.lookup(128) == 256
        assert job.state == "PENDING"
    assert match.context.phase is mixed.CandidatePhase.WITHDRAWN
    assert job.expected is None and job.mixed_context is None
    assert (connector.requests_meta.get(request.request_id) is original) is previous
    if not previous:
        assert request.request_id not in connector.requests_meta


def test_commit_follows_exact_budget_and_preserves_pending_job():
    connector, request, job, _ = fixture()
    budget = mixed.MixedBatchBudget(8192, 4032, 11)
    with match_module.MixedMatch(connector, request, job) as match:
        match.lookup(0)
        assert budget.examine(match.context.identity, 4032)
        match.commit(budget, 4032)
    assert budget.remaining_tokens == 128
    assert job.state == "PENDING"
    assert job.mixed_context.phase is mixed.CandidatePhase.ADMITTED
    assert connector.requests_meta[request.request_id] is match.prepared_metadata


@pytest.mark.parametrize("event", ["cancel", "replace", "grant", "metadata"])
def test_lost_proof_between_match_and_allocation_cannot_commit(event):
    connector, request, job, _ = fixture()
    budget = mixed.MixedBatchBudget(8192, 4032, 11)
    with match_module.MixedMatch(connector, request, job) as match:
        match.lookup(0)
        assert budget.examine(match.context.identity, 4032)
        if event == "cancel":
            job.state = "CANCELLED"
        elif event == "replace":
            connector._early.jobs[request.request_id] = object()
        elif event == "grant":
            job.grant = 2
        else:
            connector.requests_meta[request.request_id] = object()
        with pytest.raises(RuntimeError, match="proof"):
            match.commit(budget, 4032)
    assert budget.remaining_tokens == 4160
    assert job.mixed_context is None


def test_match_exception_restores_previous_state():
    connector, request, job, original = fixture(True)

    def failing(*args, **kwargs):
        connector.requests_meta[request.request_id] = object()
        job.expected = (b"partial",)
        raise ValueError("metadata failure")

    connector._get_prepared_matched_tokens.side_effect = failing
    with pytest.raises(ValueError, match="metadata failure"):
        with match_module.MixedMatch(connector, request, job) as match:
            match.lookup(0)
    assert connector.requests_meta[request.request_id] is original
    assert job.expected is None
    assert match.context.phase is mixed.CandidatePhase.WITHDRAWN


def test_whole_ready_notification_during_selection_does_not_invalidate_same_offer():
    connector, request, job, _ = fixture()
    budget = mixed.MixedBatchBudget(8192, 4032, 11)
    with match_module.MixedMatch(connector, request, job) as match:
        match.lookup(0)
        job.state = "READY"
        assert budget.examine(match.context.identity, 4032)
        match.commit(budget, 4032)
    assert job.mixed_context.phase is mixed.CandidatePhase.ADMITTED
