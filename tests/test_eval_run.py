"""Offline tests for the eval runner: triage() is faked, so saving and resuming are checked without an LLM."""

import json
from pathlib import Path

import pytest

from evals import run as runner
from generator.faults import FAULTS
from log_triage.classifier import ClassifyResult
from log_triage.flow import TriageState
from log_triage.service_map import ServiceMap


class FakeTriage:
    """Fails classification with `errors[call number]` if given, else with a rejected-answer error (a real result)."""

    def __init__(self) -> None:
        self.calls = 0
        self.errors: dict[int, str] = {}

    def __call__(self, log_text: str, service_map: ServiceMap | None = None, escalate: bool = True) -> tuple[None, TriageState]:
        assert not escalate  # these evals measure the classifier alone; evals/senior.py measures the second look
        self.calls += 1
        self.service_map = service_map
        error = self.errors.get(self.calls, "guardrail validation failed")
        result = ClassifyResult(incident=None, error=error, model_id="m", total_tokens=None, attempts=3)
        return None, TriageState(log_text=log_text, classified=result)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTriage:
    fake = FakeTriage()
    monkeypatch.setattr(runner, "triage", fake)
    return fake


def ids(path: Path) -> list[str]:
    return [r.scenario_id for r in runner.load_records(path)]


def test_one_seed_is_every_fault_at_every_difficulty_once() -> None:
    keys = runner.scenario_keys(1)
    assert len(keys) == len(set(keys)) == 24


def test_a_later_first_seed_gives_only_new_scenarios() -> None:
    old, new = runner.scenario_keys(3), runner.scenario_keys(3, first_seed=104)
    assert len(new) == 72 and not set(old) & set(new)


def test_the_first_eight_are_already_balanced() -> None:
    first = runner.scenario_keys(1)[:8]
    assert {k[0] for k in first} == set(FAULTS)
    assert {k[1] for k in first} == {"easy", "ambiguous", "hard"}


def test_a_rerun_skips_what_is_saved(fake: FakeTriage, tmp_path: Path) -> None:
    path = tmp_path / "new_folder" / "r.jsonl"
    keys = runner.scenario_keys(1)
    assert runner.run(path, keys[:2], print)
    assert runner.run(path, keys[:3], print)
    assert fake.calls == 3
    assert ids(path) == [f"{c}-{d}-s{s}" for c, d, s in keys[:3]]


def test_an_outside_failure_stops_the_run_and_is_retried_next_time(fake: FakeTriage, tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    keys = runner.scenario_keys(1)[:3]
    fake.errors[2] = "Error code: 429 - rate limit reached"
    assert not runner.run(path, keys, print)
    assert fake.calls == 2 and len(ids(path)) == 1  # the first result survived
    assert runner.run(path, keys, print)
    assert len(ids(path)) == 3


def test_results_from_different_prompts_are_not_mixed(
    fake: FakeTriage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "r.jsonl"
    keys = runner.scenario_keys(1)[:1]
    runner.run(path, keys, print)
    monkeypatch.setattr(runner, "prompt_version", lambda with_map: "other")
    with pytest.raises(ValueError, match="another model or prompt"):
        runner.run(path, keys, print)


def test_requests_are_spaced_out_but_a_late_one_does_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    now, slept = [100.0], []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(runner.time, "sleep", sleep)
    gap = runner.RequestGap()
    gap(None)  # first request
    now[0] += 2
    gap(None)  # 2 seconds later: 4 more to go
    now[0] += 10
    gap(None)  # the last answer took longer than the gap
    assert slept == [0.0, 4.0, 0.0]


def test_a_file_from_when_the_model_wrote_severity_still_loads(fake: FakeTriage, tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    runner.run(path, runner.scenario_keys(1)[:1], print)
    data = json.loads(path.read_text())
    del data["severity"]
    data["classified"]["incident"] = {
        "status": "insufficient_evidence", "severity": "high", "category": "unknown", "root_cause_candidates": [],
        "confidence": 0, "limitations": "", "summary": "",
    }
    path.write_text(json.dumps(data) + "\n")
    [record] = runner.load_records(path)
    assert record.severity == "high" and record.classified.incident is not None


def test_vague_and_plain_results_are_not_mixed(fake: FakeTriage, tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    keys = runner.scenario_keys(1)[:1]
    runner.run(path, keys, print, vague=True)
    assert ids(path) == ["db_slowdown-easy-s101-vague"]
    with pytest.raises(ValueError, match="other scenario options"):
        runner.run(path, keys, print)


def test_the_map_is_passed_on_recorded_and_not_mixed_with_runs_without_it(fake: FakeTriage, tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    keys = runner.scenario_keys(1)
    runner.run(path, keys[:1], print, with_map=True)
    assert fake.service_map == runner.SERVICE_MAP
    assert runner.load_records(path)[0].service_map
    with pytest.raises(ValueError, match="another model or prompt"):
        runner.run(path, keys[:2], print)
