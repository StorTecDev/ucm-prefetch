"""Local READY insertion estimates in units of prefill completion steps."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BatchBudget:
    """Token and sequence constraints visible to the synchronous scheduler."""

    tokens: int
    sequences: int
    running: tuple[int, ...]
    chunked: bool

    def _append(self, state: tuple[int, int, int], cost: int) -> tuple[int, int, int]:
        step, used, count = state
        if (
            count == self.sequences
            or used == self.tokens
            or (not self.chunked and used and used + cost > self.tokens)
        ):
            step, used, count = step + 1, 0, 0
        # Existing requests have FCFS priority. Full intermediate chunks
        # occupy one sequence by themselves, regardless of prompt length.
        extra, offset = divmod(used + cost - 1, self.tokens)
        return step + extra, offset + 1, 1 if extra else count + 1

    def position(self, waiting: list[int], incoming: int, first_gap: int) -> int:
        """Minimize the sum of predicted completion steps for a legal insertion.

        Args:
            waiting: Frozen prefill costs of existing READY requests.
            incoming: Prefill tokens of the incoming request.
            first_gap: Earliest legal insertion after bypass barriers.

        Returns:
            Latest gap minimizing the sum. Running work is constant across
            candidates. Unknown future decoding and allocation failures are
            excluded, leaving final admission entirely to the engine.
        """
        state = (1, 0, 0)
        for cost in self.running:
            state = self._append(state, cost)
        best = None
        position = len(waiting)
        # Prefix state is shared between adjacent gaps. O(n²) in the READY
        # length with no loop over token count, model steps or Store keys.
        prefix = 0
        for gap in range(len(waiting) + 1):
            if gap >= first_gap:
                probe = self._append(state, incoming)
                score = prefix + probe[0]
                for j in range(gap, len(waiting)):
                    probe = self._append(probe, waiting[j])
                    score += probe[0]
                if best is None or score <= best:
                    best, position = score, gap
            if gap < len(waiting):
                state = self._append(state, waiting[gap])
                prefix += state[0]
        return position

