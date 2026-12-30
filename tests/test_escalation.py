"""Offline tests for the second look: when it happens, what the final answer is, and what the report says about it."""

from typing import Any

import pytest

from log_triage import escalation, flow
from log_triage.classifier import ClassifyResult
from log_triage.fix_suggestor import SuggestResult
from log_triage.schemas import ClassifiedIncident, FixPlan, SeniorReview, TriageReport
from log_triage.senior import ReviewResult

LOG = "2026-01-15T14:00:00.000Z main-db WARN slow query\n2026-01-15T14:00:01.000Z api ERROR upstream timeout\n"
PLAN = FixPlan(
    how_it_happened=[],
    next_steps=[{"kind": "investigate", "action": "a", "rationale": "r", "addresses": [], "check_first": "c"}],
)


def junior(confidence: float = 0.8, service: str = "main-db", line: int = 1) -> ClassifyResult:
    incident = ClassifiedIncident(
        status="identified",
        category="db_slowdown",
        root_cause_candidates=[{"service": service, "confidence": 0.8, "evidence_lines": [line], "symptom_lines": []}],
        confidence=confidence,
        limitations="none",
        summary="s",
    )
    return ClassifyResult(incident=incident, error=None, model_id="junior-model", total_tokens=1, attempts=1)


NO_ANSWER = ClassifyResult(incident=None, error="gave up", model_id="junior-model", total_tokens=None, attempts=3)


def senior(pick: str | None, **changes: Any) -> ReviewResult:
    review = SeniorReview(
        verdict="decided" if pick else "cannot_tell",
        root_cause_service=pick or "",
        category="db_slowdown",
        reasoning="because",
        evidence_lines=[2] if pick == "api" else [1] if pick else [],
        symptom_lines=[],
        ruled_out=[{"service": "main-db", "reason": "nobody complained about it", "lines": []}] if pick == "api" else [],
    )
    values = {"review": review, "error": None, "suspects": [], "lookups": [], "model_id": "senior-model"}
    return ReviewResult(**{**values, "total_tokens": 1, "attempts": 1, **changes})


FAILED = senior(None, review=None, error="limit reached", total_tokens=None)


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Any:
    """run(junior answer, senior answer) -> (report, state, who was asked)"""
    monkeypatch.delenv("ESCALATION_CONFIDENCE", raising=False)

    def go(first: ClassifyResult, second: ReviewResult, **options: Any) -> tuple[TriageReport | None, Any, list[str]]:
        asked: list[str] = []

        def fake_review(incident: object, parsed: object) -> ReviewResult:
            asked.append("senior")
            return second

        def fake_suggest(incident: ClassifiedIncident, parsed: object) -> SuggestResult:
            asked.append(f"suggest for {incident.root_cause_candidates[0].service}, {incident.status}")
            return SuggestResult(plan=PLAN, error=None, model_id="m", total_tokens=1, attempts=1)

        monkeypatch.setattr(flow, "classify", lambda parsed, service_map: first)
        monkeypatch.setattr(flow, "review", fake_review)
        monkeypatch.setattr(flow, "suggest", fake_suggest)
        report, state = flow.triage(LOG, **options)
        return report, state, asked

    return go


def test_a_confident_answer_is_not_escalated(run: Any) -> None:
    report, _, asked = run(junior(0.95), senior("api"))
    assert asked == ["suggest for main-db, identified"] and report.escalation is None


def test_the_cutoff_itself_escalates_and_can_be_configured(run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "senior" in run(junior(0.9), senior("main-db"))[2]
    monkeypatch.setenv("ESCALATION_CONFIDENCE", "0.5")
    assert "senior" not in run(junior(0.9), senior("main-db"))[2]


@pytest.mark.parametrize("bad", ["high", "90", "-1", "nan"])
def test_a_bad_cutoff_stops_the_run(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("ESCALATION_CONFIDENCE", bad)
    with pytest.raises(RuntimeError, match="ESCALATION_CONFIDENCE"):
        escalation.escalation_confidence()


def test_evals_can_measure_the_junior_alone(run: Any) -> None:
    report, state, asked = run(junior(0.1), senior("api"), escalate=False)
    assert "senior" not in asked and state.reviewed is None and report.escalation is None


def test_agreement_keeps_the_answer_and_never_claims_proof(run: Any) -> None:
    first = junior()
    report, _, asked = run(first, senior("main-db"))
    assert asked == ["senior", "suggest for main-db, identified"]
    assert report.incident == first.incident and report.escalation.outcome == "agreed"
    assert "A second review agreed on main-db. That is not proof." in report.caveats
    assert not any("confirmed" in c for c in report.caveats)


def test_overruling_shows_both_answers_and_why(run: Any) -> None:
    first = junior()
    report, _, asked = run(first, senior("api"))
    assert asked == ["senior", "suggest for api, tentative"]  # disagreement, so no fix may be recommended
    assert report.incident.root_cause_candidates[0].service == "api" and report.incident.confidence is None
    assert report.escalation.first_answer == first.incident
    assert report.escalation.why_first_was_rejected == "nobody complained about it"
    assert any("blamed api instead of main-db" in c for c in report.caveats)
    assert (report.model_id, report.escalation.model_id) == ("junior-model", "senior-model")


def test_an_overruled_report_survives_being_saved(run: Any) -> None:
    report, _, _ = run(junior(), senior("api"))
    assert TriageReport.model_validate_json(report.model_dump_json()) == report


def test_when_the_senior_cannot_tell_the_answer_becomes_tentative(run: Any) -> None:
    report, _, asked = run(junior(), senior(None))
    assert asked == ["senior", "suggest for main-db, tentative"]
    assert report.escalation.first_answer.status == "identified"  # as the junior gave it
    assert any("could not tell" in c for c in report.caveats)


def test_when_the_senior_fails_the_answer_stays_and_is_marked_unchecked(run: Any) -> None:
    first = junior()
    report, _, _ = run(first, FAILED)
    assert report.incident == first.incident and report.escalation.outcome == "unavailable"
    assert any("nobody checked this (limit reached)" in c for c in report.caveats)


def test_the_senior_can_rescue_a_case_without_an_answer(run: Any) -> None:
    report, _, asked = run(NO_ANSWER, senior("api"))
    assert asked == ["senior", "suggest for api, tentative"] and report.escalation.outcome == "only_answer"
    assert not any("attempts" in c for c in report.caveats)  # the junior's 3 attempts are not about this answer


@pytest.mark.parametrize("second", [senior(None), FAILED])
def test_no_answer_from_either_means_no_report(run: Any, second: ReviewResult) -> None:
    report, state, asked = run(NO_ANSWER, second)
    assert report is None and asked == ["senior"] and state.escalation is not None


def test_caveats_describe_the_answer_that_was_used(run: Any) -> None:
    report, _, _ = run(junior(), senior("api", attempts=2, moved_lines=[2]))
    assert any("needed 2 attempts" in c for c in report.caveats)
    assert any("moved from symptoms to evidence" in c and c.endswith(": 2.") for c in report.caveats)
