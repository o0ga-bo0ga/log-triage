"""Offline tests for the senior eval: review() is faked, so choosing, saving and counting are checked without an LLM."""

from pathlib import Path

import pytest

from evals import senior as runner
from evals.run import load_records
from log_triage.schemas import SeniorReview
from log_triage.senior import ReviewResult

RECORDS = load_records(Path("evals/results/gemini-messy.jsonl"))


def result(service: str | None, error: str | None = None) -> ReviewResult:
    review = None
    if service is not None:
        verdict = "decided" if service else "cannot_tell"
        review = SeniorReview(
            verdict=verdict, root_cause_service=service, category="unknown", reasoning="r",
            evidence_lines=[1], symptom_lines=[], ruled_out=[],
        )  # fmt: skip
    return ReviewResult(
        review=review, error=error, suspects=[], lookups=["x"], model_id=runner.model_id(senior=True), total_tokens=10, attempts=1
    )


def record(junior: str | None, senior: str | None) -> runner.SeniorRecord:
    return runner.SeniorRecord(
        scenario_id="s", truth="db", junior=junior, result=result(senior), seconds=1, prompt_version="p", code_version="c"
    )


def test_unsure_and_unanswered_cases_are_escalated() -> None:
    chosen = runner.escalated(RECORDS, 0.9)
    assert len(chosen) == 28 and all(r.classified.incident.confidence <= 0.9 for r in chosen)
    failed = RECORDS[0].model_copy(update={"classified": RECORDS[0].classified.model_copy(update={"incident": None})})
    assert runner.escalated([failed], 0.0) == [failed]


@pytest.mark.parametrize(
    ("senior", "pick"), [("db", "db"), ("", "api"), (None, "api")]  # cannot tell, or no valid answer: the junior's stays
)
def test_the_junior_keeps_its_answer_unless_the_senior_decides(senior: str | None, pick: str) -> None:
    assert record("api", senior).pick == pick


def test_the_summary_counts_damage_as_well_as_repairs() -> None:
    text = runner.summary([record("api", "db"), record("db", "api"), record("db", "db"), record("api", "api")])
    assert "right: 2/4 before the senior, 2/4 after" in text
    assert "fixed: 1" in text and "broken: 1" in text and "still wrong: 1" in text
    assert "when both agree: right 1 of 2" in text


def test_it_resumes_and_does_not_save_an_outside_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    answers = [result("main-db"), result(None, "usage limit reached"), result("main-db")]
    monkeypatch.setattr(runner, "review", lambda incident, parsed: answers.pop(0))
    path = tmp_path / "r.jsonl"
    assert not runner.run(path, RECORDS[:2], print)
    assert len(runner.load(path)) == 1
    assert runner.run(path, RECORDS[:2], print)
    assert [r.scenario_id for r in runner.load(path)] == [r.scenario_id for r in RECORDS[:2]]
