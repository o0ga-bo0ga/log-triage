"""Score a saved eval run against the labels. Reads the file evals/run.py wrote; makes no LLM calls.

    python -m evals.score evals/results/baseline.jsonl

A run where the model gave no valid answer counts as wrong everywhere: to the reader, no report is not a right one.
"""

import argparse
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import get_args

from pydantic import BaseModel

from evals.run import EvalRecord, load_records
from generator.generate import PROFILES, Labels, generate_scenario
from log_triage.digest import build_digest
from log_triage.parser import parse_log
from log_triage.schemas import Severity

SEVERITIES = get_args(Severity)  # low to critical, so positions can be compared


class Score(BaseModel):
    scenario_id: str
    difficulty: str
    top1: bool  # the first candidate is the true root cause
    top3: bool  # the true root cause is among the candidates
    category: bool
    severity: bool
    severity_near: bool  # right or one level off
    floor: bool  # would the no-LLM rule have found the root cause?


def floor_guess(labels: Labels) -> str | None:
    """The no-LLM rule to beat: blame the service whose WARN/ERROR burst starts first."""
    false_lead = labels.false_lead_service is not None
    scenario = generate_scenario(
        labels.category, labels.difficulty, labels.seed, labels.noise, labels.vague, false_lead, labels.messy
    )
    if scenario.labels != labels:
        raise ValueError(f"{labels.scenario_id}: the generator changed since this run, so its log cannot be rebuilt")
    first = build_digest(parse_log("\n".join(scenario.lines) + "\n")).services[0]  # sorted by onset, earliest first
    return first.service if first.onset else None


def score(record: EvalRecord) -> Score:
    labels, incident = record.labels, record.classified.incident
    services = [c.service for c in incident.root_cause_candidates] if incident else []
    off_by = abs(SEVERITIES.index(record.severity) - SEVERITIES.index(labels.severity)) if record.severity else None
    return Score(
        scenario_id=record.scenario_id,
        difficulty=labels.difficulty,
        top1=services[:1] == [labels.root_cause_service],
        top3=labels.root_cause_service in services,
        category=incident is not None and incident.category == labels.category,
        severity=off_by == 0,
        severity_near=off_by is not None and off_by <= 1,
        floor=floor_guess(labels) == labels.root_cause_service,
    )


METRICS: dict[str, Callable[[Score], bool]] = {
    "root cause, top 1": lambda s: s.top1,
    "  no-LLM floor": lambda s: s.floor,
    "root cause, top 3": lambda s: s.top3,
    "category": lambda s: s.category,
    "severity, exact": lambda s: s.severity,
    "severity, within one": lambda s: s.severity_near,
}


def table(scores: list[Score]) -> str:
    groups = {d: [s for s in scores if s.difficulty == d] for d in PROFILES} | {"all": scores}
    lines = [f"{'':22}" + "".join(f"{name:>11}" for name in groups)]
    for metric, hit in METRICS.items():
        cells = (f"{sum(hit(s) for s in group)}/{len(group)}" for group in groups.values())
        lines.append(f"{metric:22}" + "".join(f"{cell:>11}" for cell in cells))
    return "\n".join(lines)


def _mean(values: list[float]) -> str:
    return f"{sum(values) / len(values):.2f}" if values else "n/a"


def details(records: list[EvalRecord], scores: list[Score]) -> str:
    """How sure the model was, what it cost, and every miss, so a number can be traced to its scenarios."""
    pairs = list(zip(records, scores))
    status = Counter(r.classified.incident.status if r.classified.incident else "no valid answer" for r in records)
    sure = {hit: [r.classified.incident.confidence for r, s in pairs if r.classified.incident and s.top1 == hit]
            for hit in (True, False)}
    tokens = [(r.classified.total_tokens or 0) + (r.suggested.total_tokens or 0 if r.suggested else 0) for r in records]
    lines = [
        "status: " + ", ".join(f"{name} {n}" for name, n in status.most_common()),
        f"mean confidence: {_mean(sure[True])} when the root cause was right, {_mean(sure[False])} when wrong",
        f"needed a retry: classifier {sum(r.classified.attempts > 1 for r in records)}, "
        f"fix suggestor {sum(r.suggested is not None and r.suggested.attempts > 1 for r in records)}",
        f"no fix plan: {sum(r.suggested is None or r.suggested.plan is None for r in records)}",
        f"per scenario: {sum(tokens) // len(tokens)} tokens (successful attempts only), "
        f"{sum(r.seconds for r in records) / len(records):.0f}s",
    ]
    led = [r for r in records if r.labels.false_lead_service and r.classified.incident]
    if led:
        named = [[c.service for c in r.classified.incident.root_cause_candidates] for r in led]
        first = sum(names[:1] == [r.labels.false_lead_service] for names, r in zip(named, led))
        listed = sum(r.labels.false_lead_service in names for names, r in zip(named, led))
        lines.append(f"false lead: blamed first in {first} of {len(led)}, named as a candidate in {listed}")
    lines += ["", "misses (said -> truth):"]
    for r, s in pairs:
        incident, truth = r.classified.incident, r.labels
        if incident is None:
            lines.append(f"  {r.scenario_id}: no valid answer")
            continue
        top = incident.root_cause_candidates[0].service if incident.root_cause_candidates else "none"
        wrong = []
        if not s.top1:
            wrong.append(f"root cause {top} -> {truth.root_cause_service}")
        if not s.category:
            wrong.append(f"category {incident.category} -> {truth.category}")
        if not s.severity:
            wrong.append(f"severity {r.severity or 'unknown'} -> {truth.severity}")
        if wrong:
            lines.append(f"  {r.scenario_id}: " + "; ".join(wrong))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a saved eval run.")
    parser.add_argument("results", type=Path)
    records = load_records(parser.parse_args().results)
    if not records:
        parser.error("no results in that file")
    scores = [score(r) for r in records]
    print(f"{len(records)} scenarios, model {records[0].model_id}, prompt {records[0].prompt_version}\n")
    print(table(scores), details(records, scores), sep="\n\n")


if __name__ == "__main__":
    main()
