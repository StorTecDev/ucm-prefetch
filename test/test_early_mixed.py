"""CPU-only candidate lifetime and complete-prefill admission regressions."""

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "ucm/integration/vllm/early_mixed.py"
_SPEC = importlib.util.spec_from_file_location("early_mixed_under_test", _PATH)
mixed = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = mixed
_SPEC.loader.exec_module(mixed)


def identity(index=0, grant=1):
    return mixed.CandidateIdentity(f"key-{index}", f"attempt-{index}", grant)


def admit(budget, index, tokens):
    candidate = mixed.MixedCandidateContext(identity(index))
    assert budget.examine(candidate.identity, tokens)
    budget.commit(candidate, tokens)
    return candidate


@pytest.mark.parametrize(
    "normal,expected",
    [
        (0, True),
        (4032, True),
        (4095, True),
        (4096, False),
        (8064, False),
        (8192, False),
    ],
)
def test_trigger_uses_current_token_fill_not_sequence_count(normal, expected):
    assert mixed.MixedBatchBudget(8192, normal, 11).triggered is expected


def test_complete_candidate_fills_8064_without_splitting_another():
    budget = mixed.MixedBatchBudget(8192, 4032, 11)
    candidate = admit(budget, 0, 4032)
    assert candidate.phase is mixed.CandidatePhase.ADMITTED
    assert budget.remaining_tokens == 128
    assert not budget.examine(identity(1), 4032)
    assert budget.admitted == [identity()]


def test_filling_continues_above_trigger_without_waiting_for_more_candidates():
    budget = mixed.MixedBatchBudget(8192, 0, 12)
    for index in range(8):
        admit(budget, index, 1024)
    assert budget.remaining_tokens == 0
    assert len(budget.admitted) == 8


def test_variable_lengths_and_slots_use_actual_values():
    budget = mixed.MixedBatchBudget(8192, 1000, 2)
    assert not budget.examine(identity(0), 8000)
    admit(budget, 1, 4000)
    admit(budget, 2, 3000)
    assert budget.remaining_tokens == 192
    assert not budget.examine(identity(3), 128)


@pytest.mark.parametrize(
    "total,normal,slots,allowed",
    [
        (0, 0, 12, True),
        (8192, 0, 0, True),
        (8192, 0, 12, False),
    ],
)
def test_zero_budget_pause_and_sequence_limit_cannot_admit(
    total, normal, slots, allowed
):
    budget = mixed.MixedBatchBudget(total, normal, slots, admission_allowed=allowed)
    assert not budget.examine(identity(), 128)


def test_candidate_would_be_chunked_by_engine_is_not_admitted():
    budget = mixed.MixedBatchBudget(8192, 0, 12)
    assert not budget.examine(identity(), 4032, engine_token_limit=2048)
    assert budget.remaining_tokens == 8192


def test_failed_allocation_leaves_budget_and_original_prefetch_intact():
    budget = mixed.MixedBatchBudget(8192, 4032, 11)
    candidate = mixed.MixedCandidateContext(identity())
    assert budget.examine(candidate.identity, 4032)
    candidate.withdraw()
    candidate.withdraw()
    assert budget.remaining_tokens == 4160
    assert not budget.admitted
    assert not budget.examine(candidate.identity, 4032)


def test_duplicate_or_stale_commit_never_charges_twice():
    budget = mixed.MixedBatchBudget(8192, 0, 12)
    candidate = admit(budget, 0, 4032)
    with pytest.raises(RuntimeError):
        budget.commit(candidate, 4032)
    assert budget.remaining_tokens == 4160
    assert budget.remaining_slots == 11


def test_pending_first_layer_does_not_change_candidate_lifetime():
    budget = mixed.MixedBatchBudget(8192, 4032, 11)
    candidate = admit(budget, 0, 4032)
    candidate.begin(identity())
    candidate.begin(identity())
    assert candidate.phase is mixed.CandidatePhase.CONSUMING


@pytest.mark.parametrize("started", [False, True])
def test_retirement_rejects_late_metadata_and_requires_both_drains(started):
    candidate = admit(mixed.MixedBatchBudget(8192, 0, 12), 0, 4032)
    if started:
        candidate.begin(identity())
    candidate.retire()
    candidate.retire()
    with pytest.raises(RuntimeError):
        candidate.begin(identity())
    for producers, consumers in [(False, False), (True, False), (False, True)]:
        with pytest.raises(RuntimeError):
            candidate.release(producers_drained=producers, consumers_quiesced=consumers)
    candidate.release(producers_drained=True, consumers_quiesced=True)
    candidate.release(producers_drained=True, consumers_quiesced=True)
    assert candidate.phase is mixed.CandidatePhase.RELEASED


def test_generation_mismatch_and_unknown_completion_cannot_authorize_release():
    candidate = admit(mixed.MixedBatchBudget(8192, 0, 12), 0, 4032)
    with pytest.raises(RuntimeError, match="generation"):
        candidate.begin(identity(grant=2))
    candidate.fence()
    candidate.retire()
    with pytest.raises(RuntimeError):
        candidate.release(producers_drained=True, consumers_quiesced=True)
    assert candidate.phase is mixed.CandidatePhase.FENCED


@pytest.mark.parametrize("args", [(-1, 0, 1), (10, 11, 1), (10, 0, -1), (True, 0, 1)])
def test_invalid_budget_is_rejected(args):
    with pytest.raises(ValueError):
        mixed.MixedBatchBudget(*args)


def test_admitted_candidate_cannot_be_withdrawn_like_unused_selection():
    candidate = admit(mixed.MixedBatchBudget(8192, 0, 12), 0, 4032)
    with pytest.raises(RuntimeError):
        candidate.withdraw()


@pytest.mark.parametrize("actual", [128, 2048, 4031])
def test_partial_prefill_cannot_be_committed_after_complete_fit(actual):
    budget = mixed.MixedBatchBudget(8192, 0, 12)
    candidate = mixed.MixedCandidateContext(identity())
    assert budget.examine(candidate.identity, 4032)
    with pytest.raises(RuntimeError):
        budget.commit(candidate, actual)
    assert budget.remaining_tokens == 8192


def test_rejected_selection_cannot_be_committed_with_a_smaller_chunk():
    budget = mixed.MixedBatchBudget(8192, 4032, 11)
    candidate = mixed.MixedCandidateContext(identity())
    assert not budget.examine(candidate.identity, 8000)
    with pytest.raises(RuntimeError):
        budget.commit(candidate, 128)
    assert budget.remaining_tokens == 4160


def test_cancel_between_fit_and_allocation_completion_does_not_charge_budget():
    budget = mixed.MixedBatchBudget(8192, 0, 12)
    candidate = mixed.MixedCandidateContext(identity())
    assert budget.examine(candidate.identity, 4032)
    candidate.withdraw()
    with pytest.raises(RuntimeError):
        budget.commit(candidate, 4032)
    assert budget.remaining_tokens == 8192
