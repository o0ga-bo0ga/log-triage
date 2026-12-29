"""Offline tests for the senior engineer's deterministic parts. How well it judges is measured by evals, not here."""

from typing import Any

import pytest
from crewai import TaskOutput
from pydantic import ValidationError

from log_triage import senior
from log_triage.attempts import Attempted
from log_triage.digest import build_digest
from log_triage.parser import parse_log
from log_triage.schemas import ClassifiedIncident, SeniorReview
from log_triage.tools.log_search import Lookups

LOG = "2026-01-15T14:00:00.000Z zdb WARN slow query\n2026-01-15T14:00:01.000Z api ERROR call to zdb timed out\n" + "".join(
    f"2026-01-15T14:1{minute}:0{s}.000Z {service} ERROR boom\n"
    for minute, service in enumerate(("web", "queue", "cache"))
    for s in range(5)
)
PARSED = parse_log(LOG)
SUSPECTS = ["api", "zdb"]


def incident(*services: str) -> ClassifiedIncident:
    return ClassifiedIncident(
        status="identified",
        category="db_slowdown",
        root_cause_candidates=[
            {"service": s, "confidence": 0.9, "evidence_lines": [1], "symptom_lines": []} for s in services
        ],
        confidence=0.9,
        limitations="none",
        summary="s",
    )


def answer(**changes: Any) -> SeniorReview:
    values: dict[str, Any] = {
        "verdict": "decided",
        "root_cause_service": "zdb",
        "category": "db_slowdown",
        "reasoning": "r",
        "evidence_lines": [1],
        "symptom_lines": [2],
        "ruled_out": [{"service": "api", "reason": "it only waits for zdb", "lines": [2]}],
    }
    return SeniorReview(**{**values, **changes})


def check(review: SeniorReview, looked: bool = True) -> tuple[bool, Any]:
    lookups = Lookups(limit=6, made=["search_logs(text='zdb')"] if looked else [])
    output = TaskOutput(description="d", agent="a", raw=review.model_dump_json())
    return senior.review_guardrail(SUSPECTS, PARSED.events, lookups)(output)


def test_a_sound_review_passes_as_json_text() -> None:
    ok, value = check(answer())
    assert ok and SeniorReview.model_validate_json(value) == answer()


def test_an_answer_without_looking_is_rejected() -> None:
    ok, message = check(answer(), looked=False)
    assert not ok and "without looking" in message


def test_every_suspect_not_picked_needs_a_reason() -> None:
    ok, message = check(answer(ruled_out=[]))
    assert not ok and "say why 'api' is not the root cause" in message


def test_made_up_and_misattributed_lines_are_rejected() -> None:
    rejected = {"service": "api", "reason": "r", "lines": [998]}
    ok, message = check(answer(evidence_lines=[2, 999], ruled_out=[rejected]))
    assert not ok
    assert all(text in message for text in ("line 2 belongs to 'api'", "line 999 is not", "line 998 is not"))


def test_cannot_tell_is_a_valid_answer_without_reasons_for_every_suspect() -> None:
    unsure = answer(verdict="cannot_tell", root_cause_service="", evidence_lines=[], symptom_lines=[], ruled_out=[])
    assert check(unsure)[0]


@pytest.mark.parametrize(
    "changes",
    [
        {"verdict": "cannot_tell"},
        {"root_cause_service": ""},
        {"evidence_lines": [], "symptom_lines": []},
        {"ruled_out": [{"service": "zdb", "reason": "r", "lines": []}]},
    ],
)
def test_an_answer_that_contradicts_itself_is_not_a_review(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        answer(**changes)


@pytest.mark.parametrize(
    ("junior", "expected"),
    [
        (incident("zdb"), ["queue", "web", "zdb"]),  # filled up with the earliest onsets, so the pick is not obvious
        (incident("zdb", "api", "cache"), ["api", "cache", "zdb"]),
        (None, ["cache", "queue", "web"]),  # the classifier gave no valid answer
    ],
)
def test_suspects_are_alphabetical_and_never_just_one(junior: ClassifiedIncident | None, expected: list[str]) -> None:
    assert senior.choose_suspects(junior, build_digest(PARSED)) == expected


def test_the_senior_is_not_told_what_the_junior_thought(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str] = {}

    def fake_kickoff(build_crew: Any, inputs: dict[str, str], max_attempts: int) -> Attempted:
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        build_crew()
        seen.update(inputs)
        return Attempted(output=None, error="stop here", attempts=1)

    monkeypatch.setattr(senior, "kickoff_with_retries", fake_kickoff)
    result = senior.review(incident("zdb"), PARSED)
    assert result.review is None and result.error == "stop here"
    assert set(seen) == {"suspects", "digest", "max_lookups"}
    assert seen["suspects"] == "queue, web, zdb" and "0.9" not in seen["digest"]


def test_only_the_investigator_has_tools_and_only_the_writer_a_format(monkeypatch: pytest.MonkeyPatch) -> None:
    """Together in one task, crewai's format instructions stop the model from using its tools."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    investigate, write_up = senior.build_crew(SUSPECTS, PARSED.events, Lookups(limit=6)).tasks
    assert len(investigate.agent.tools) == 2 and investigate.output_pydantic is None
    assert not write_up.agent.tools and write_up.output_pydantic is SeniorReview
    assert write_up.context == [investigate]
    assert "{feedback}" in investigate.description and "{feedback}" in write_up.description
