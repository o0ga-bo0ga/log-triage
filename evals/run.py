"""Eval runner: triage a fixed set of labelled scenarios with the real LLM and save what came out.

It only collects. Scoring reads the saved file separately, so changing how we score never costs another LLM call.

    python -m evals.run evals/results/baseline.jsonl             # 24 scenarios: 8 faults x 3 difficulties
    python -m evals.run evals/results/baseline.jsonl --limit 2   # only the first 2 of them
    python -m evals.run evals/results/vague.jsonl --vague        # the same 24 with vaguer fault messages
    python -m evals.run evals/results/lead.jsonl --false-lead    # the same 24 plus a harmless problem that came first
    python -m evals.run evals/results/map.jsonl --false-lead --map   # ... and tell the classifier who calls whom
    python -m evals.run evals/results/messy.jsonl --messy        # ... and complaints that often name nobody
    python -m evals.run evals/results/missing.jsonl --missing-logs   # the broken service logged nothing at all

One JSON line is written as each scenario finishes. Run the same command again to continue after a crash.
"""

import argparse
import hashlib
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from crewai.hooks import register_before_llm_call_hook
from dotenv import load_dotenv
from pydantic import BaseModel, model_validator

from generator.faults import FAULTS
from generator.generate import PROFILES, Labels, generate_scenario
from generator.topology import DEPENDENCIES
from log_triage import classifier, fix_suggestor
from log_triage.attempts import RETRYABLE
from log_triage.classifier import ClassifyResult
from log_triage.fix_suggestor import SuggestResult
from log_triage.flow import TriageState, triage
from log_triage.llm import model_id
from log_triage.schemas import Severity
from log_triage.service_map import ServiceMap

FIRST_SEED = 101  # the sample logs use seeds 1, 2, 3; evals never do, so prompts are not tuned on the test set

# Evals send requests back to back, which one real triage never does, so only the runner needs a gap. At least this
# long between the starts of two requests means at most 10 a minute, under Gemini's free limit of 15.
MIN_SECONDS_BETWEEN_REQUESTS = 6.0

ScenarioKey = tuple[str, str, int]  # category, difficulty, seed


# The true map of the made-up system, so --map measures the best case. A real one may be incomplete or out of date.
SERVICE_MAP: ServiceMap = {service: list(calls) for service, calls in DEPENDENCIES.items()}


class RequestGap:
    """A crewai "before LLM call" hook that waits until the next request may start. The first never waits."""

    def __init__(self) -> None:
        self.last = float("-inf")

    def __call__(self, _context: object) -> None:  # None lets the call go ahead
        time.sleep(max(0.0, self.last + MIN_SECONDS_BETWEEN_REQUESTS - time.monotonic()))
        self.last = time.monotonic()


class EvalRecord(BaseModel):
    """One scenario's run: the right answer, what the system said, and what it took."""

    scenario_id: str
    labels: Labels
    service_map: bool = False  # was the classifier given the service map?
    severity: Severity | None  # what the report said; None if there was no report or nothing to measure
    classified: ClassifyResult  # incident or failure reason, tokens, attempts
    suggested: SuggestResult | None  # None when the classifier failed, so the suggestor never ran
    caveats: list[str]
    seconds: float  # wall clock, including the gap below and any waiting for the provider's rate limit
    model_id: str
    prompt_version: str
    code_version: str
    finished_at: datetime

    @model_validator(mode="before")
    @classmethod
    def _read_older_files(cls, data: Any) -> Any:
        """Until 2026-12-25 the classifier wrote severity inside the incident. Keeps those baselines scorable."""
        if isinstance(data, dict) and "severity" not in data:
            incident = data["classified"]["incident"]
            data["severity"] = incident.pop("severity") if incident else None
        return data


def scenario_keys(seeds: int, first_seed: int = FIRST_SEED) -> list[ScenarioKey]:
    """Every fault x difficulty for each seed, ordered so that stopping early still leaves a balanced sample:
    the first 8 cover all 8 faults and all 3 difficulties."""
    difficulties = list(PROFILES)
    return [
        (category, difficulties[(i + shift) % len(difficulties)], seed)
        for seed in range(first_seed, first_seed + seeds)
        for shift in range(len(difficulties))
        for i, category in enumerate(FAULTS)
    ]


def prompt_version(with_map: bool = False) -> str:
    """Changes when either agent's task prompt changes. Other changes (agent roles, digest) show in code_version."""
    prompts = (classifier.MAP_SECTION if with_map else "") + classifier.DESCRIPTION + fix_suggestor.DESCRIPTION
    return hashlib.sha256(prompts.encode()).hexdigest()[:8]


def code_version() -> str:
    """The git commit, with "-dirty" if tracked files had uncommitted changes."""
    result = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def load_records(path: Path) -> list[EvalRecord]:
    if not path.exists():
        return []
    return [EvalRecord.model_validate_json(line) for line in path.read_text().splitlines()]


def outside_failure(state: TriageState) -> str | None:
    """The error, if a run failed for a reason that says nothing about the model's quality (rate limit, network, bad
    key). A model that could not produce a valid answer is a real result and returns None here."""
    for result in (state.classified, state.suggested):
        if result is None or result.error is None or result.error == "no structured output":
            continue
        if not any(marker in result.error for marker in RETRYABLE):
            return result.error
    return None


def run(
    path: Path,
    keys: list[ScenarioKey],
    log: Callable[[str], None],
    vague: bool = False,
    false_lead: bool = False,
    with_map: bool = False,
    messy: bool = False,
    missing_logs: bool = False,
) -> bool:
    """Run every scenario not yet in the file. Returns False if it had to stop early."""
    records = load_records(path)
    versions = (model_id(), prompt_version(with_map))
    if any((r.model_id, r.prompt_version) != versions for r in records):
        raise ValueError(f"{path} was made with another model or prompt. Use a new file so results are not mixed.")
    options = (vague, false_lead or messy, messy, missing_logs)
    if any(
        (r.labels.vague, r.labels.false_lead_service is not None, r.labels.messy, r.labels.missing_logs) != options
        for r in records
    ):
        raise ValueError(f"{path} was made with other scenario options (--vague, --false-lead, --messy, --missing-logs). Use a new file.")
    done = {r.scenario_id for r in records}
    code = code_version()
    path.parent.mkdir(parents=True, exist_ok=True)

    for n, key in enumerate(keys, start=1):
        scenario = generate_scenario(*key, vague=vague, false_lead=false_lead, messy=messy, missing_logs=missing_logs)
        scenario_id = scenario.labels.scenario_id
        if scenario_id in done:
            continue
        started = time.monotonic()
        report, state = triage("\n".join(scenario.lines) + "\n", SERVICE_MAP if with_map else None, escalate=False)
        seconds = round(time.monotonic() - started, 1)

        problem = outside_failure(state)
        if problem:  # not saved, so the next run tries it again; the remaining ones would most likely fail too
            log(f"[{n}/{len(keys)}] {scenario_id}: stopped, not the model's fault: {problem}")
            return False
        assert state.classified is not None
        record = EvalRecord(
            scenario_id=scenario_id,
            labels=scenario.labels,
            service_map=with_map,
            severity=report.severity if report else None,
            classified=state.classified,
            suggested=state.suggested,
            caveats=report.caveats if report else [],
            seconds=seconds,
            model_id=versions[0],
            prompt_version=versions[1],
            code_version=code,
            finished_at=datetime.now(timezone.utc),
        )
        with path.open("a") as f:
            f.write(record.model_dump_json() + "\n")
        log(f"[{n}/{len(keys)}] {scenario_id}: saved after {seconds}s")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the triage pipeline on the eval scenarios and save the results.")
    parser.add_argument("results", type=Path, help="JSON lines file to append to")
    parser.add_argument("--seeds", type=int, default=1, help="scenarios per fault x difficulty (1 = 24 runs)")
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED, help="a higher one gives unseen scenarios")
    parser.add_argument("--limit", type=int, help="only the first N scenarios")
    parser.add_argument("--vague", action="store_true", help="vaguer fault messages, otherwise the same scenarios")
    parser.add_argument("--false-lead", action="store_true", help="add a harmless problem before the real fault")
    parser.add_argument("--messy", action="store_true", help="a false lead, and complaints that often name nobody")
    parser.add_argument("--missing-logs", action="store_true", help="leave out the root cause service's own lines")
    parser.add_argument("--map", action="store_true", help="give the classifier the service map")
    args = parser.parse_args()
    load_dotenv()
    register_before_llm_call_hook(RequestGap())
    # Progress goes to stderr because CrewAI fills stdout with its own panels.
    keys = scenario_keys(args.seeds, args.first_seed)[: args.limit]
    finished = run(
        args.results,
        keys,
        lambda line: print(line, file=sys.stderr),
        args.vague,
        args.false_lead,
        args.map,
        args.messy,
        args.missing_logs,
    )
    sys.exit(0 if finished else 1)


if __name__ == "__main__":
    main()
