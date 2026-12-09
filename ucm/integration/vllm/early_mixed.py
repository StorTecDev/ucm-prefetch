"""Admission bookkeeping for mixed candidates, independent of full READY."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


@dataclass(frozen=True)
class CandidateIdentity:
    """Identify one owner generation without conflating request retries."""

    key: str
    attempt: str
    grant: int

    def __post_init__(self):
        if (
            not self.key
            or not self.attempt
            or type(self.grant) is not int
            or self.grant <= 0
        ):
            raise ValueError("a mixed candidate requires a valid owner generation")


@dataclass(frozen=True)
class ProtectedCandidateOffer:
    """Describe a pinned prefix without claiming that its reads are complete."""

    identity: CandidateIdentity
    owner: str
    hit: int

    def __post_init__(self):
        if not self.owner or type(self.hit) is not int or self.hit <= 0:
            raise ValueError("a mixed offer requires an owner and a protected prefix")


class CandidatePhase(Enum):
    SELECTED = auto()
    ADMITTED = auto()
    CONSUMING = auto()
    RETIRING = auto()
    RELEASED = auto()
    WITHDRAWN = auto()
    FENCED = auto()


@dataclass
class MixedCandidateContext:
    """Keep partial-consumption lifetime separate from ordinary job state.

    The caller serializes transitions with its existing protocol lock. This
    object cannot create a pin, grant capacity, or prove native completion.
    """

    identity: CandidateIdentity
    phase: CandidatePhase = field(default=CandidatePhase.SELECTED, init=False)

    def admit(self) -> None:
        """Commit only after the original KV allocation has succeeded."""
        if self.phase is not CandidatePhase.SELECTED:
            raise RuntimeError("candidate is no longer selectable")
        self.phase = CandidatePhase.ADMITTED

    def withdraw(self) -> None:
        """Drop a selection without cancelling its underlying prefetch."""
        if self.phase is CandidatePhase.WITHDRAWN:
            return
        if self.phase is not CandidatePhase.SELECTED:
            raise RuntimeError("an admitted candidate must retire, not withdraw")
        self.phase = CandidatePhase.WITHDRAWN

    def begin(self, identity: CandidateIdentity) -> None:
        """Reject late metadata after retirement or an owner-generation change."""
        if identity != self.identity:
            raise RuntimeError("mixed candidate generation mismatch")
        if self.phase not in (CandidatePhase.ADMITTED, CandidatePhase.CONSUMING):
            raise RuntimeError("mixed candidate cannot start consumption")
        self.phase = CandidatePhase.CONSUMING

    def retire(self) -> None:
        """Stop new consumption while the original drain protocol runs."""
        if self.phase in (
            CandidatePhase.RETIRING,
            CandidatePhase.RELEASED,
            CandidatePhase.FENCED,
        ):
            return
        if self.phase not in (CandidatePhase.ADMITTED, CandidatePhase.CONSUMING):
            raise RuntimeError("only an admitted candidate can retire")
        self.phase = CandidatePhase.RETIRING

    def fence(self) -> None:
        """Retain ownership when completion cannot be established."""
        if self.phase in (CandidatePhase.RELEASED, CandidatePhase.WITHDRAWN):
            raise RuntimeError("candidate has already relinquished ownership")
        self.phase = CandidatePhase.FENCED

    def release(self, *, producers_drained: bool, consumers_quiesced: bool) -> None:
        """Accept a release proven by the existing producer/consumer protocol.

        Args:
            producers_drained: All accepted reads have actually stopped.
            consumers_quiesced: All required consumers have actually stopped.

        Raises:
            RuntimeError: Retirement or a required completion proof is absent.
        """
        if self.phase is CandidatePhase.RELEASED:
            return
        if self.phase is not CandidatePhase.RETIRING:
            raise RuntimeError("candidate is not safely retiring")
        if not producers_drained or not consumers_quiesced:
            raise RuntimeError("mixed candidate still has active owners")
        self.phase = CandidatePhase.RELEASED


class MixedBatchBudget:
    """Freeze the trigger at the end of normal selection for one model step.

    Token fit is necessary, not sufficient: the model scheduler still owns KV
    allocation and all original admission checks. No operation waits for work.
    """

    def __init__(
        self,
        effective_token_budget: int,
        normal_scheduled_tokens: int,
        remaining_sequence_slots: int,
        *,
        admission_allowed: bool = True,
    ):
        for value in (
            effective_token_budget,
            normal_scheduled_tokens,
            remaining_sequence_slots,
        ):
            if type(value) is not int or value < 0:
                raise ValueError("mixed batch budgets must be nonnegative integers")
        if normal_scheduled_tokens > effective_token_budget:
            raise ValueError("normal selection exceeds the effective token budget")
        self.triggered = (
            admission_allowed
            and effective_token_budget > 0
            and 2 * normal_scheduled_tokens < effective_token_budget
            and remaining_sequence_slots > 0
        )
        self.remaining_tokens = effective_token_budget - normal_scheduled_tokens
        self.remaining_slots = remaining_sequence_slots
        self._examined: set[CandidateIdentity] = set()
        self._fitting: dict[CandidateIdentity, int] = {}
        self.admitted: list[CandidateIdentity] = []

    def examine(
        self,
        identity: CandidateIdentity,
        remaining_prefill_tokens: int,
        *,
        engine_token_limit: int | None = None,
    ) -> bool:
        """Consider one complete candidate once, retaining the original order.

        Args:
            identity: Generation selected from the finite skipped-request set.
            remaining_prefill_tokens: Actual uncached prefill, not an average.
            engine_token_limit: Any stricter current engine chunk/input limit.

        Returns:
            Whether a complete candidate fits; this does not allocate memory.
        """
        if identity in self._examined:
            return False
        self._examined.add(identity)
        if type(remaining_prefill_tokens) is not int or remaining_prefill_tokens <= 0:
            return False
        if engine_token_limit is not None and (
            type(engine_token_limit) is not int or engine_token_limit < 0
        ):
            raise ValueError("engine token limit must be a nonnegative integer")
        fits = (
            self.triggered
            and self.remaining_slots > 0
            and remaining_prefill_tokens <= self.remaining_tokens
            and (
                engine_token_limit is None
                or remaining_prefill_tokens <= engine_token_limit
            )
        )

        if fits:
            self._fitting[identity] = remaining_prefill_tokens
        return fits

    def commit(self, candidate: MixedCandidateContext, scheduled_tokens: int) -> None:
        """Charge the snapshot after successful original engine admission.

        Args:
            candidate: The still-selected generation whose KV allocation passed.
            scheduled_tokens: Its complete remaining prefill for this model step.

        Raises:
            RuntimeError: The selection is stale or exceeds the remaining budget.
        """
        identity = candidate.identity
        if (
            not self.triggered
            or self._fitting.get(identity) != scheduled_tokens
            or identity in self.admitted
            or type(scheduled_tokens) is not int
            or scheduled_tokens <= 0
            or scheduled_tokens > self.remaining_tokens
            or self.remaining_slots <= 0
        ):
            raise RuntimeError("invalid mixed candidate admission")
        candidate.admit()
        self.remaining_tokens -= scheduled_tokens
        self.remaining_slots -= 1
        self.admitted.append(identity)
