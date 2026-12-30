"""Missing logs only take lines away, and somebody must still name the service that went silent."""

from collections import Counter
from dataclasses import replace

import pytest

from generator.faults import FAULTS
from generator.generate import PROFILES, generate_scenario, rebuild
from log_triage.digest import build_digest, render
from log_triage.parser import parse_log
from log_triage.severity import measure_severity

COMBOS = [(c, d) for c in FAULTS for d in PROFILES]


@pytest.mark.parametrize(("category", "difficulty"), COMBOS)
def test_exactly_the_root_cause_lines_are_gone(category: str, difficulty: str) -> None:
    plain = generate_scenario(category, difficulty, 101)
    silent = generate_scenario(category, difficulty, 101, missing_logs=True)
    removed = Counter(plain.lines) - Counter(silent.lines)
    assert {line.split(" ")[1] for line in removed} == {silent.labels.root_cause_service}
    assert not Counter(silent.lines) - Counter(plain.lines)
    assert silent.labels.root_cause_service not in {line.split(" ")[1] for line in silent.lines}
    assert replace(silent.labels, scenario_id=plain.labels.scenario_id, missing_logs=False) == plain.labels


@pytest.mark.parametrize("vague", [False, True])
@pytest.mark.parametrize(("category", "difficulty"), COMBOS)
def test_the_digest_still_names_it_and_severity_is_unchanged(category: str, difficulty: str, vague: bool) -> None:
    for seed in (101, 102, 103):
        silent = generate_scenario(category, difficulty, seed, vague=vague, missing_logs=True)
        parsed = parse_log("\n".join(silent.lines))
        assert silent.labels.root_cause_service in render(build_digest(parsed))
        assert measure_severity(parsed) == silent.labels.severity


def test_it_cannot_be_combined_with_messy() -> None:
    with pytest.raises(ValueError, match="nothing that points at"):
        generate_scenario("bad_deploy", "easy", 101, messy=True, missing_logs=True)


@pytest.mark.parametrize("options", [{}, {"vague": True}, {"false_lead": True}, {"messy": True}, {"missing_logs": True}])
def test_a_scenario_can_be_rebuilt_from_its_labels(options: dict[str, bool]) -> None:
    scenario = generate_scenario("db_slowdown", "hard", 101, **options)
    assert rebuild(scenario.labels) == scenario
    with pytest.raises(ValueError, match="generator changed"):
        rebuild(replace(scenario.labels, severity="unheard-of"))
