import pytest

from log_triage.parser import parse_log
from log_triage.schemas import ChainLink, ClassifiedIncident, FixPlan, LogEvent, NextStep, RootCauseCandidate
from log_triage.validation import check_chain_order, check_incident, check_plan, refile_own_lines

# Line 3 is blank, so the parser rejects it: the numbering has a gap a model could trip over.
LOG = """\
2026-01-15T14:00:00.000Z main-db INFO healthy
2026-01-15T14:00:01.000Z api ERROR upstream timeout

2026-01-15T14:00:02.000Z main-db WARN slow query
"""
EVENTS: list[LogEvent] = parse_log(LOG).events


def incident(*candidates: RootCauseCandidate) -> ClassifiedIncident:
    return ClassifiedIncident(
        status="identified",
        category="db_slowdown",
        root_cause_candidates=list(candidates),
        confidence=0.8,
        limitations="none",
        summary="s",
    )


def candidate(service: str, *lines: int, symptoms: tuple[int, ...] = ()) -> RootCauseCandidate:
    return RootCauseCandidate(service=service, confidence=0.8, evidence_lines=list(lines), symptom_lines=list(symptoms))


def plan(*links: tuple[int, str]) -> FixPlan:
    chain = [ChainLink(line_number=n, service=s, description="d") for n, s in links]
    step = NextStep(kind="investigate", action="a", rationale="r", addresses=[], check_first="c")
    return FixPlan(how_it_happened=chain, next_steps=[step])


def test_a_correct_incident_has_no_problems() -> None:
    assert check_incident(incident(candidate("main-db", 1, 4), candidate("api", 2)), EVENTS) == []


def test_a_line_past_the_end_of_the_log_is_unknown() -> None:
    [problem] = check_incident(incident(candidate("main-db", 999)), EVENTS)
    assert problem.kind == "unknown_line"
    assert problem.location == "root_cause_candidates[0]"
    assert "999" in problem.message


def test_a_line_the_parser_rejected_is_unknown() -> None:
    [problem] = check_incident(incident(candidate("main-db", 3)), EVENTS)
    assert problem.kind == "unknown_line"


def test_a_line_from_another_service_is_wrong_service() -> None:
    [problem] = check_incident(incident(candidate("main-db", 2)), EVENTS)
    assert problem.kind == "wrong_service"
    assert "'api'" in problem.message and "'main-db'" in problem.message


def test_a_symptom_line_from_another_service_is_fine() -> None:
    assert check_incident(incident(candidate("main-db", 1, symptoms=(2,))), EVENTS) == []


def test_a_symptom_line_must_still_exist() -> None:
    [problem] = check_incident(incident(candidate("main-db", 1, symptoms=(3,))), EVENTS)  # line 3 was rejected
    assert problem.kind == "unknown_line"


def test_a_symptom_line_from_the_candidate_itself_is_misfiled() -> None:
    [problem] = check_incident(incident(candidate("main-db", 1, symptoms=(4,))), EVENTS)  # line 4 is main-db's own
    assert problem.kind == "wrong_service" and "move it to evidence_lines" in problem.message


def test_a_misfiled_line_is_moved_and_reported() -> None:
    fixed, moved = refile_own_lines(incident(candidate("main-db", 1, symptoms=(4, 2))), EVENTS)
    assert fixed.root_cause_candidates == [candidate("main-db", 1, 4, symptoms=(2,))]
    assert moved == [4] and check_incident(fixed, EVENTS) == []


def test_a_line_already_in_evidence_is_not_repeated() -> None:
    fixed, _ = refile_own_lines(incident(candidate("main-db", 4, symptoms=(4,))), EVENTS)
    assert fixed.root_cause_candidates == [candidate("main-db", 4)]


def test_problems_that_would_need_a_guess_are_left_for_the_model() -> None:
    wrong = incident(candidate("main-db", 2, 999, symptoms=(3,)))  # another service's line, and two that do not exist
    assert refile_own_lines(wrong, EVENTS) == (wrong, [])


def test_a_service_that_is_not_in_the_log_is_unknown() -> None:
    kinds = [p.kind for p in check_incident(incident(candidate("payments", 1)), EVENTS)]
    assert "unknown_service" in kinds


SILENT = parse_log("2026-01-15T14:00:00.000Z api ERROR publish to queue-1 timed out\n2026-01-15T14:00:01.000Z api WARN slow\n").events


def silent_incident(status: str, service: str = "queue-1", symptoms: tuple[int, ...] = (1,)) -> ClassifiedIncident:
    return incident(candidate(service, symptoms=symptoms)).model_copy(update={"status": status})


def test_a_silent_service_is_a_fair_suspect_when_a_cited_line_names_it() -> None:
    assert check_incident(silent_incident("tentative"), SILENT) == []


def test_a_silent_service_cannot_be_identified() -> None:
    [problem] = check_incident(silent_incident("identified"), SILENT)
    assert problem.kind == "unseen_service" and "'tentative'" in problem.message


@pytest.mark.parametrize(("service", "symptoms"), [("queue-1", (2,)), ("queue", (1,)), ("made-up", (1,))])
def test_a_service_nobody_names_is_still_unknown(service: str, symptoms: tuple[int, ...]) -> None:
    [problem] = check_incident(silent_incident("tentative", service, symptoms), SILENT)
    assert problem.kind == "unknown_service"


def test_only_the_top_candidate_decides_the_status() -> None:
    both = incident(candidate("api", 2), candidate("queue-1", symptoms=(1,)))
    assert check_incident(both, SILENT) == []


def test_every_problem_is_reported_not_just_the_first() -> None:
    problems = check_incident(incident(candidate("main-db", 999, 2), candidate("api", 4)), EVENTS)
    assert [(p.kind, p.location) for p in problems] == [
        ("unknown_line", "root_cause_candidates[0]"),
        ("wrong_service", "root_cause_candidates[0]"),
        ("wrong_service", "root_cause_candidates[1]"),
    ]


def test_incident_without_candidates_has_nothing_to_check() -> None:
    insufficient = ClassifiedIncident(
        status="insufficient_evidence",
        category="unknown",
        root_cause_candidates=[],
        confidence=0.1,
        limitations="x",
        summary="s",
    )
    assert check_incident(insufficient, EVENTS) == []


def test_a_correct_plan_has_no_problems() -> None:
    assert check_plan(plan((1, "main-db"), (2, "api")), EVENTS) == []


def test_plan_problems_are_located_by_link_number_from_one() -> None:
    problems = check_plan(plan((1, "main-db"), (2, "main-db"), (999, "api")), EVENTS)
    assert [(p.kind, p.location) for p in problems] == [
        ("wrong_service", "how_it_happened[2]"),
        ("unknown_line", "how_it_happened[3]"),
    ]


def test_an_empty_chain_has_no_problems() -> None:
    assert check_plan(plan(), EVENTS) == []


def test_a_chain_out_of_time_order_is_a_warning_not_a_citation_problem() -> None:
    plan_ = plan((4, "main-db"), (2, "api"))
    assert check_plan(plan_, EVENTS) == []  # both citations are real, so nothing to reject
    [warning] = check_chain_order(plan_, EVENTS)
    assert warning.kind == "out_of_order"
    assert warning.location == "how_it_happened[2]"
    assert "line 2 (14:00:01)" in warning.message and "line 4 (14:00:02)" in warning.message


def test_an_unknown_link_is_skipped_when_comparing_times() -> None:
    [warning] = check_chain_order(plan((2, "api"), (999, "api"), (1, "main-db")), EVENTS)
    assert warning.location == "how_it_happened[3]"


def test_the_same_line_twice_is_not_out_of_order() -> None:
    assert check_chain_order(plan((1, "main-db"), (1, "main-db")), EVENTS) == []
