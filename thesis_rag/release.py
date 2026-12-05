"""Decide whether to release an already generated HS answer."""

from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256

ABSTENTION = b"I cannot answer from the available evidence."


class ReleaseStatus(StrEnum):
    RELEASED = "released"
    INELIGIBLE = "ineligible_claims"
    BLOCKING_CONTRADICTION = "blocking_contradiction"
    BELOW_THRESHOLD = "below_threshold"


@dataclass(frozen=True)
class ClaimVerdict:
    """An upstream verdict for one citation-requiring factual claim."""

    has_valid_citations: bool
    support_score: float | None
    blocking_contradiction: bool = False


@dataclass(frozen=True)
class ReleaseDecision:
    raw_hs_sha256: str
    status: ReleaseStatus
    output: bytes


def decide_release(
    raw_hs_answer: bytes,
    claim_verdicts: tuple[ClaimVerdict, ...],
    *,
    threshold: float,
) -> ReleaseDecision:
    """Apply the HSV policy to saved HS bytes and precomputed verdicts.

    The caller supplies a successfully generated answer and a verdict for every
    factual claim. Generator abstentions and parse failures belong upstream.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between zero and one")
    if not raw_hs_answer.strip():
        raise ValueError("a generated HS answer must contain non-whitespace bytes")

    status = _release_status(claim_verdicts, threshold)
    output = raw_hs_answer if status is ReleaseStatus.RELEASED else ABSTENTION
    return ReleaseDecision(sha256(raw_hs_answer).hexdigest(), status, output)


def _release_status(
    claim_verdicts: tuple[ClaimVerdict, ...],
    threshold: float,
) -> ReleaseStatus:
    if not claim_verdicts:
        return ReleaseStatus.INELIGIBLE

    scores = []
    for verdict in claim_verdicts:
        score = verdict.support_score
        if not verdict.has_valid_citations or score is None or not 0.0 <= score <= 1.0:
            return ReleaseStatus.INELIGIBLE
        scores.append(score)

    if any(verdict.blocking_contradiction for verdict in claim_verdicts):
        return ReleaseStatus.BLOCKING_CONTRADICTION
    if min(scores) < threshold:
        return ReleaseStatus.BELOW_THRESHOLD
    return ReleaseStatus.RELEASED
