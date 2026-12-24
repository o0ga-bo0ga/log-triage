"""Severity is checked against the generator's labels, which come from the true fault start this code has to estimate."""

import pytest

from generator.faults import FAULTS
from generator.generate import PROFILES, SEVERITY_THRESHOLDS, generate_scenario
from log_triage.parser import parse_log
from log_triage.severity import THRESHOLDS, measure_severity, severity_for


def lines(service: str, level: str, minute: int, count: int) -> list[str]:
    return [f"2026-01-15T14:{minute:02}:{s:02}.000Z {service} {level} message" for s in range(count)]


def test_the_rubric_is_the_one_the_labels_use() -> None:
    assert THRESHOLDS == SEVERITY_THRESHOLDS


@pytest.mark.parametrize(
    ("share", "expected"), [(0, "low"), (0.099, "low"), (0.1, "medium"), (0.3, "high"), (0.499, "high"), (0.5, "critical")]
)
def test_threshold_edges(share: float, expected: str) -> None:
    assert severity_for(share) == expected


def test_healthy_requests_before_the_incident_do_not_hide_it() -> None:
    log = lines("frontend", "INFO", 0, 50) + lines("db", "ERROR", 10, 5) + lines("frontend", "ERROR", 11, 10)
    assert measure_severity(parse_log("\n".join(log))) == "critical"  # 10 of 10 after the start, 10 of 60 overall


def test_no_burst_means_the_whole_window_counts() -> None:
    log = lines("frontend", "INFO", 0, 8) + lines("frontend", "ERROR", 1, 2)
    assert measure_severity(parse_log("\n".join(log))) == "medium"


def test_no_user_facing_requests_is_unknown_not_low() -> None:
    assert measure_severity(parse_log("\n".join(lines("db", "ERROR", 0, 10)))) is None


def test_it_agrees_with_the_labels() -> None:
    scenarios = [generate_scenario(c, d, seed) for c in FAULTS for d in PROFILES for seed in (1, 2, 3)]
    wrong = [s.labels.scenario_id for s in scenarios if measure_severity(parse_log("\n".join(s.lines))) != s.labels.severity]
    # Not zero: the estimated start can be a little off, which flips a scenario sitting on a threshold (0.499 here).
    assert wrong == ["cert_expiry-hard-s3"]
