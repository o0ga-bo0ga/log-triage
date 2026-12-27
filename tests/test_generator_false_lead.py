"""A false lead must be tempting (it comes first), harmless (nobody complains about it) and change nothing else."""

from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from evals.score import floor_guess
from generator.faults import FAULTS
from generator.generate import PROFILES, Scenario, generate_scenario
from log_triage.digest import build_digest
from log_triage.parser import parse_log

COMBOS = [(c, d) for c in FAULTS for d in PROFILES]


def pair(category: str, difficulty: str) -> tuple[Scenario, Scenario]:
    return (
        generate_scenario(category, difficulty, 101),
        generate_scenario(category, difficulty, 101, false_lead=True),
    )


@pytest.mark.parametrize(("category", "difficulty"), COMBOS)
def test_it_only_adds_non_error_lines_from_one_uninvolved_service(category: str, difficulty: str) -> None:
    plain, led = pair(category, difficulty)
    labels = led.labels
    assert not Counter(plain.lines) - Counter(led.lines)  # nothing removed or changed
    added = [line.split(" ", 3) for line in (Counter(led.lines) - Counter(plain.lines)).elements()]
    assert added and {service for _, service, _, _ in added} == {labels.false_lead_service}
    assert "ERROR" not in {level for _, _, level, _ in added}
    assert labels.false_lead_service not in [*labels.affected_services, labels.decoy_service]
    assert labels.false_lead_category != labels.category
    changed = {"scenario_id", "false_lead_service", "false_lead_category"}
    assert replace(labels, **{k: getattr(plain.labels, k) for k in changed}) == plain.labels


@pytest.mark.parametrize(("category", "difficulty"), COMBOS)
def test_it_comes_first_so_the_no_llm_rule_falls_for_it(category: str, difficulty: str) -> None:
    labels = pair(category, difficulty)[1].labels
    assert floor_guess(labels) == labels.false_lead_service


@pytest.mark.parametrize(("category", "difficulty"), COMBOS)
def test_the_digest_shows_it_as_new_and_callers_still_name_the_real_origin(category: str, difficulty: str) -> None:
    _, led = pair(category, difficulty)
    labels = led.labels
    services = {s.service: s for s in build_digest(parse_log("\n".join(led.lines))).services}
    lead = services[labels.false_lead_service]
    before = datetime.fromisoformat(labels.fault_start) - lead.onset
    assert timedelta(0) < before <= timedelta(minutes=3.5)
    templates = FAULTS[labels.false_lead_category]
    known = {t.split(" ")[0] for t in templates.origin_warn} | {t.split(" ")[0] for _, t in templates.lead_in}
    assert any(p.novel and p.example.message.split(" ")[0] in known for p in lead.patterns)
    complaints = [p.example.message for s in labels.affected_services[1:] for p in services[s].patterns if p.novel]
    assert any(labels.root_cause_service in text for text in complaints)
    assert not any(labels.false_lead_service in text for text in complaints)
