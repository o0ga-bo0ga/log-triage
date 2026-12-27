"""Vague scenarios must differ from their plain twins in wording only, and must stay solvable."""

import re
from dataclasses import replace

import pytest

from generator.faults import FAULTS, VAGUE_FAULTS
from generator.generate import PROFILES, generate_scenario
from log_triage.digest import build_digest
from log_triage.parser import parse_log

# Words that name a fault type outright. The point of the vague set is that none of them appear.
GIVEAWAYS = (
    "deadlock", "lock", "slow query", "pool", "connection count", "memory", "heap", "oom", "evict", "cache",
    "deploy", "version", "queue", "lag", "broker", "certificate", "tls", "x509", "expired", "disk", "space",
)


def test_every_fault_has_a_vague_version() -> None:
    assert set(VAGUE_FAULTS) == set(FAULTS)


@pytest.mark.parametrize("category", FAULTS)
def test_no_template_names_the_fault(category: str) -> None:
    f = VAGUE_FAULTS[category]
    for text in (*(t for _, t in f.lead_in), *f.origin_warn, *f.origin_error, *f.caller_errors):
        assert not [word for word in GIVEAWAYS if re.search(rf"\b{word}", text.lower())], text


@pytest.mark.parametrize("difficulty", PROFILES)
@pytest.mark.parametrize("category", FAULTS)
def test_only_the_wording_changes(category: str, difficulty: str) -> None:
    plain, vague = (generate_scenario(category, difficulty, 101, vague=v) for v in (False, True))
    # time, service and level of every line
    assert [line.split(" ", 3)[:3] for line in vague.lines] == [line.split(" ", 3)[:3] for line in plain.lines]
    assert vague.lines != plain.lines
    assert vague.labels.scenario_id == f"{plain.labels.scenario_id}-vague"
    assert replace(vague.labels, scenario_id=plain.labels.scenario_id, vague=False) == plain.labels


@pytest.mark.parametrize("category", FAULTS)
def test_even_a_hard_one_shows_the_model_a_clue_from_the_origin(category: str) -> None:
    scenario = generate_scenario(category, "hard", 101, vague=True)
    services = build_digest(parse_log("\n".join(scenario.lines))).services
    origin = next(s for s in services if s.service == scenario.labels.root_cause_service)
    shown = [p.example.message for p in origin.patterns if p.novel]
    known = [t for _, t in VAGUE_FAULTS[category].lead_in] + list(VAGUE_FAULTS[category].origin_warn)
    assert any(message.split(" ")[-1] == t.split(" ")[-1] for message in shown for t in known), shown
