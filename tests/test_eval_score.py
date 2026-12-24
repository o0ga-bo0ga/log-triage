"""Offline tests for eval scoring, on hand-made answers to one real generated scenario."""

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from evals.run import EvalRecord
from evals.score import details, floor_guess, score, table
from generator.generate import generate_scenario
from log_triage.classifier import ClassifyResult
from log_triage.schemas import ClassifiedIncident

# Truth: db_slowdown, medium, main-db.
LABELS = generate_scenario("db_slowdown", "easy", 101).labels


def record(services: list[str] | None, category: str = "db_slowdown", severity: str = "medium") -> EvalRecord:
    """An answer naming these services in order, or no valid answer when services is None."""
    incident = None
    if services is not None:
        incident = ClassifiedIncident(
            status="identified" if services else "insufficient_evidence",
            category=category,
            root_cause_candidates=[
                {"service": s, "confidence": 0.5, "evidence_lines": [1], "symptom_lines": []} for s in services
            ],
            confidence=0.5,
            limitations="",
            summary="",
        )
    error = None if incident else "guardrail validation failed"
    return EvalRecord(
        scenario_id=LABELS.scenario_id,
        labels=LABELS,
        severity=severity if incident else None,
        classified=ClassifyResult(incident=incident, error=error, model_id="m", total_tokens=10, attempts=1),
        suggested=None,
        caveats=[],
        seconds=1,
        model_id="m",
        prompt_version="p",
        code_version="c",
        finished_at=datetime.now(timezone.utc),
    )


def test_a_fully_right_answer() -> None:
    s = score(record(["main-db", "orders-api"]))
    assert s.top1 and s.top3 and s.category and s.severity and s.severity_near


def test_the_right_service_in_second_place_is_top3_only() -> None:
    s = score(record(["orders-api", "main-db"]))
    assert not s.top1 and s.top3


@pytest.mark.parametrize(("severity", "near"), [("low", True), ("high", True), ("critical", False)])
def test_severity_within_one_level(severity: str, near: bool) -> None:
    s = score(record(["main-db"], severity=severity))
    assert not s.severity and s.severity_near == near


@pytest.mark.parametrize("services", [None, []])
def test_no_answer_and_no_candidates_never_count_as_finding_the_cause(services: list[str] | None) -> None:
    s = score(record(services))
    assert not s.top1 and not s.top3


def test_no_valid_answer_is_wrong_on_every_metric() -> None:
    s = score(record(None))
    assert not (s.category or s.severity or s.severity_near)


def test_the_floor_refuses_a_log_it_cannot_rebuild() -> None:
    with pytest.raises(ValueError, match="generator changed"):
        floor_guess(replace(LABELS, root_cause_service="frontend"))


def test_the_report_counts_by_difficulty_and_names_misses() -> None:
    records = [record(["main-db"]), record(["orders-api"], category="disk_full"), record(None)]
    scores = [score(r) for r in records]
    top1 = next(line for line in table(scores).splitlines() if line.startswith("root cause, top 1"))
    assert top1.split()[-4:] == ["1/3", "0/0", "0/0", "1/3"]  # easy, ambiguous, hard, all
    text = details(records, scores)
    assert "root cause orders-api -> main-db; category disk_full -> db_slowdown" in text
    assert "no valid answer" in text
