"""Transactional matching for candidates considered by one model batch."""

from .early_mixed import CandidateIdentity, CandidatePhase, MixedCandidateContext

_MISSING = object()


class MixedMatch:
    """Keep speculative metadata out of a batch until KV allocation succeeds.

    Args:
        connector: Early connector retaining the ordinary metadata implementation.
        request: Waiting request being considered in the current model step.
        job: Matching owner generation with a protected-prefix offer.
    """

    def __init__(self, connector, request, job):
        self.connector = connector
        self.request = request
        self.job = job
        self.offer = job.mixed_offer
        self.context = MixedCandidateContext(self.offer.identity)
        self.previous_metadata = connector.requests_meta.get(
            request.request_id, _MISSING
        )
        self.previous_expected = job.expected
        self.prepared_metadata = _MISSING
        self.external_tokens = None
        self.finished = False

    def _valid(self):
        early = self.connector._early
        job = self.job
        return (
            early.jobs.get(self.request.request_id) is job
            and early.valid(job, self.request)
            and job.state in ("PENDING", "READY")
            and not job.dispatched
            and job.mixed_offer == self.offer
            and CandidateIdentity(job.key, job.attempt, job.grant)
            == self.context.identity
        )

    def lookup(self, num_computed_tokens):
        """Reuse native token accounting with a call-local protected prefix."""
        if self.finished or self.prepared_metadata is not _MISSING:
            raise RuntimeError("mixed match cannot be reused")
        try:
            with self.connector._early.lock:
                if not self._valid():
                    return None
                result = self.connector._get_prepared_matched_tokens(
                    self.request,
                    num_computed_tokens,
                    self.job,
                    protected_hit=self.offer.hit,
                )
                self.prepared_metadata = self.connector.requests_meta.get(
                    self.request.request_id, _MISSING
                )
                if result[1]:
                    raise RuntimeError("mixed matching requires layerwise consumption")
                self.external_tokens = result[0]
                return self.external_tokens
        except Exception:
            self.prepared_metadata = self.connector.requests_meta.get(
                self.request.request_id, _MISSING
            )
            self.withdraw()
            raise

    def commit(self, budget, prefill_tokens):
        """Publish after original KV allocation; never shorten a fitted prefill."""
        with self.connector._early.lock:
            if (
                self.finished
                or not self._valid()
                or self.job.expected is None
                or self.external_tokens is None
                or self.external_tokens <= 0
                or self.prepared_metadata is _MISSING
                or self.connector.requests_meta.get(self.request.request_id)
                is not self.prepared_metadata
            ):
                raise RuntimeError("mixed match lost its admission proof")
            budget.commit(self.context, prefill_tokens)
            self.job.mixed_context = self.context
            self.finished = True

    def withdraw(self):
        """Undo uncommitted metadata without cancelling shared prefetch work."""
        if self.finished:
            return
        with self.connector._early.lock:
            current = self.connector.requests_meta.get(
                self.request.request_id, _MISSING
            )
            if (
                self.prepared_metadata is not _MISSING
                and current is self.prepared_metadata
            ):
                if self.previous_metadata is _MISSING:
                    self.connector.requests_meta.pop(self.request.request_id, None)
                else:
                    self.connector.requests_meta[self.request.request_id] = (
                        self.previous_metadata
                    )
            self.job.expected = self.previous_expected
            if self.context.phase is CandidatePhase.SELECTED:
                self.context.withdraw()
            self.finished = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.withdraw()
