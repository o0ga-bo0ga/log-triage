"""When a diagnosis gets a second look, and what the final answer is afterwards. Plain Python: the classifier (the
junior) and the senior engineer each give their own answer, and code compares them.

    second look says        final diagnosis                      status
    the same service        the junior's                         unchanged
    another service         the senior's                         tentative: two reviews disagree
    cannot tell             the junior's                         tentative: the second look could not back it up
    nothing (it failed)     the junior's                         unchanged, and the report says it was not checked

A tentative incident gets steps to investigate but no fix, so nobody is told to repair something the two disagree on.
"""

import os

from log_triage.classifier import ClassifyResult
from log_triage.schemas import ClassifiedIncident, Escalation, ReviewedIncident, SeniorReview
from log_triage.senior import ReviewResult

# At or below this, the classifier's answer gets a second look. Measured on 144 scenarios: it caught 15 of 19 mistakes
# and sent a third of the cases on. The model rarely says less than 0.8, even when it is wrong.
DEFAULT_CONFIDENCE = 0.9


def escalation_confidence() -> float:
    raw = os.getenv("ESCALATION_CONFIDENCE") or str(DEFAULT_CONFIDENCE)
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not 0 <= value <= 1:
        raise RuntimeError(f"ESCALATION_CONFIDENCE is '{raw}', expected a number from 0 to 1")
    return value


def needs_second_look(incident: ClassifiedIncident | None) -> bool:
    """Also when there is no valid answer at all: then the senior is the only chance of a report."""
    return incident is None or incident.confidence <= escalation_confidence()


def _top(incident: ClassifiedIncident | None) -> str | None:
    return incident.root_cause_candidates[0].service if incident and incident.root_cause_candidates else None


def _from_review(review: SeniorReview, junior_pick: str | None) -> ReviewedIncident:
    limitations = (
        f"Two reviews disagree: the first one blamed {junior_pick}."
        if junior_pick
        else "Only the second review named a root cause; the first one did not."
    )
    return ReviewedIncident(
        status="tentative",
        category=review.category,
        root_cause_candidates=[
            {
                "service": review.root_cause_service,
                "evidence_lines": review.evidence_lines,
                "symptom_lines": review.symptom_lines,
            }
        ],
        limitations=limitations,
        summary=review.reasoning,
    )


def settle(classified: ClassifyResult, reviewed: ReviewResult) -> tuple[ClassifiedIncident | None, Escalation]:
    """The final diagnosis (None if neither gave one) and the record of how it was reached."""
    junior, review = classified.incident, reviewed.review
    pick = _top(junior)

    def record(outcome: str, why_rejected: str = "") -> Escalation:
        return Escalation(
            outcome=outcome,
            first_answer=junior,
            why_first_was_rejected=why_rejected,
            review=review,
            error=reviewed.error,
            model_id=reviewed.model_id,
        )

    if review is None:
        return junior, record("unavailable")
    if review.verdict == "cannot_tell":
        doubted = junior and junior.status == "identified"
        return junior.model_copy(update={"status": "tentative"}) if doubted else junior, record("cannot_tell")
    if review.root_cause_service == pick:
        return junior, record("agreed")
    reasons = [r.reason for r in review.ruled_out if r.service == pick]
    return _from_review(review, pick), record("overruled" if pick else "only_answer", " ".join(reasons))
