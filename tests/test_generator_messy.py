"""A messy scenario is its false-lead twin with less helpful complaints, and nothing else may change."""

from collections import Counter
from dataclasses import replace

import pytest

from evals.score import floor_guess
from generator.faults import FAULTS
from generator.generate import MENTION_LINES, PROFILES, Scenario, generate_scenario
from generator.topology import DEPENDENCIES
from log_triage.parser import parse_log
from log_triage.severity import measure_severity

COMBOS = [(c, d) for c in FAULTS for d in PROFILES]


def pair(category: str, difficulty: str) -> tuple[Scenario, Scenario]:
    return (
        generate_scenario(category, difficulty, 101, false_lead=True),
        generate_scenario(category, difficulty, 101, messy=True),
    )


@pytest.mark.parametrize(("category", "difficulty"), COMBOS)
def test_only_the_complaints_change(category: str, difficulty: str) -> None:
    led, messy = pair(category, difficulty)
    labels = messy.labels
    added = [line.split(" ", 3) for line in (Counter(messy.lines) - Counter(led.lines)).elements()]
    removed = [line.split(" ", 3) for line in (Counter(led.lines) - Counter(messy.lines)).elements()]
    reworded = [line for line in added if "retry succeeded" not in line[3]]
    mentions = [line for line in added if "retry succeeded" in line[3]]

    assert sorted(line[:3] for line in reworded) == sorted(line[:3] for line in removed)  # same time, service, level
    assert {line[1] for line in reworded} == set(labels.unnamed_by)
    assert all(labels.root_cause_service in DEPENDENCIES[s] for s in labels.unnamed_by)
    if labels.false_lead_mentioned_by:
        assert MENTION_LINES[0] <= len(mentions) <= MENTION_LINES[1]
        assert {(line[1], line[2]) for line in mentions} == {(labels.false_lead_mentioned_by, "WARN")}
        assert all(labels.false_lead_service in line[3] for line in mentions)
    else:
        assert not mentions
    changed = ("scenario_id", "messy", "unnamed_by", "false_lead_mentioned_by")
    assert replace(labels, **{k: getattr(led.labels, k) for k in changed}) == led.labels


@pytest.mark.parametrize(("category", "difficulty"), COMBOS)
def test_a_caller_that_names_nobody_never_does(category: str, difficulty: str) -> None:
    messy = pair(category, difficulty)[1]
    events = parse_log("\n".join(messy.lines)).events
    assert not [e for e in events if e.service in messy.labels.unnamed_by and messy.labels.root_cause_service in e.message]


@pytest.mark.parametrize(("category", "difficulty"), COMBOS)
def test_code_that_does_not_read_wording_gives_the_same_answers(category: str, difficulty: str) -> None:
    led, messy = pair(category, difficulty)
    assert floor_guess(messy.labels) == messy.labels.false_lead_service
    assert measure_severity(parse_log("\n".join(messy.lines))) == measure_severity(parse_log("\n".join(led.lines)))


def test_the_set_has_every_mix() -> None:
    """Origins nobody names and false leads somebody mentions must both occur, each with and without the other."""
    mixes = set()
    for category, difficulty in COMBOS:
        for seed in (101, 102, 103):
            labels = generate_scenario(category, difficulty, seed, messy=True).labels
            callers = [s for s, calls in DEPENDENCIES.items() if labels.root_cause_service in calls]
            mixes.add((labels.unnamed_by == callers, labels.false_lead_mentioned_by is not None))
    assert len(mixes) == 4
