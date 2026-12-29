"""Run the senior engineer on the cases a saved eval run would escalate, and compare it with the classifier.

    python -m evals.senior evals/results/gemini-messy.jsonl evals/results/senior.jsonl

A case is escalated when the classifier gave no valid answer or was at most --max-confidence sure. The classifier's
answers come from the saved file, so only the senior costs LLM calls. Saves each case as it finishes; run it again to
continue. What matters is fixed minus broken: a reviewer that spoils good answers is worse than none.
"""

import argparse
import hashlib
import sys
import time
from collections.abc import Callable
from pathlib import Path

from crewai.hooks import register_before_llm_call_hook
from dotenv import load_dotenv
from pydantic import BaseModel

from evals.run import EvalRecord, RequestGap, code_version, load_records
from generator.generate import generate_scenario
from log_triage import senior
from log_triage.attempts import RETRYABLE
from log_triage.llm import model_id
from log_triage.parser import parse_log
from log_triage.senior import ReviewResult, review

MAX_CONFIDENCE = 0.9


class SeniorRecord(BaseModel):
    scenario_id: str
    truth: str
    junior: str | None  # the classifier's pick; None if it gave no valid answer
    result: ReviewResult
    seconds: float
    prompt_version: str
    code_version: str

    @property
    def pick(self) -> str | None:
        """The final answer: the senior's if it decided, otherwise the junior's stays."""
        answer = self.result.review
        return answer.root_cause_service if answer and answer.verdict == "decided" else self.junior


def escalated(records: list[EvalRecord], max_confidence: float) -> list[EvalRecord]:
    return [r for r in records if r.classified.incident is None or r.classified.incident.confidence <= max_confidence]


def prompt_version() -> str:
    return hashlib.sha256((senior.INVESTIGATE + senior.WRITE_UP).encode()).hexdigest()[:8]


def load(path: Path) -> list[SeniorRecord]:
    return [SeniorRecord.model_validate_json(line) for line in path.read_text().splitlines()] if path.exists() else []


def run(path: Path, cases: list[EvalRecord], log: Callable[[str], None]) -> bool:
    """Review every case not yet in the file. Returns False if it had to stop early."""
    versions = (model_id(senior=True), prompt_version())
    saved = load(path)
    if any((r.result.model_id, r.prompt_version) != versions for r in saved):
        raise ValueError(f"{path} was made with another model or prompt. Use a new file so results are not mixed.")
    done = {r.scenario_id for r in saved}
    code = code_version()
    path.parent.mkdir(parents=True, exist_ok=True)
    for n, case in enumerate(cases, start=1):
        labels, incident = case.labels, case.classified.incident
        if case.scenario_id in done:
            continue
        scenario = generate_scenario(
            labels.category, labels.difficulty, labels.seed, labels.noise, labels.vague,
            labels.false_lead_service is not None, labels.messy,
        )  # fmt: skip
        if scenario.labels != labels:
            raise ValueError(f"{case.scenario_id}: the generator changed since this run, so its log cannot be rebuilt")
        started = time.monotonic()
        result = review(incident, parse_log("\n".join(scenario.lines) + "\n"))
        if result.error and not any(marker in result.error for marker in (*RETRYABLE, "no structured output")):
            log(f"[{n}/{len(cases)}] {case.scenario_id}: stopped, not the model's fault: {result.error[:300]}")
            return False
        record = SeniorRecord(
            scenario_id=case.scenario_id,
            truth=labels.root_cause_service,
            junior=incident.root_cause_candidates[0].service if incident and incident.root_cause_candidates else None,
            result=result,
            seconds=round(time.monotonic() - started, 1),
            prompt_version=versions[1],
            code_version=code,
        )
        with path.open("a") as f:
            f.write(record.model_dump_json() + "\n")
        log(f"[{n}/{len(cases)}] {case.scenario_id}: saved after {record.seconds}s")
    return True


def summary(records: list[SeniorRecord]) -> str:
    before = sum(r.junior == r.truth for r in records)
    after = sum(r.pick == r.truth for r in records)
    changed = {
        "fixed": [r for r in records if r.junior != r.truth and r.pick == r.truth],
        "broken": [r for r in records if r.junior == r.truth and r.pick != r.truth],
        "still wrong": [r for r in records if r.junior != r.truth and r.pick != r.truth],
    }
    agreed = [r for r in records if r.result.review and r.result.review.root_cause_service == r.junior]
    unsure = sum(r.result.review is not None and r.result.review.verdict == "cannot_tell" for r in records)
    lines = [
        f"right: {before}/{len(records)} before the senior, {after}/{len(records)} after",
        f"when both agree: right {sum(r.junior == r.truth for r in agreed)} of {len(agreed)}",
        f"cannot tell: {unsure}, no valid answer: {sum(r.result.review is None for r in records)}, "
        f"needed a retry: {sum(r.result.attempts > 1 for r in records)}",
        f"per case: {sum(len(r.result.lookups) for r in records) / len(records):.1f} lookups, "
        f"{sum(r.result.total_tokens or 0 for r in records) // len(records)} tokens, "
        f"{sum(r.seconds for r in records) / len(records):.0f}s",
    ]
    for name, group in changed.items():
        lines += ["", f"{name}: {len(group)}"]
        lines += [f"  {r.scenario_id}: {r.junior} -> {r.pick} (truth {r.truth})" for r in group]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Review the cases a saved eval run would escalate.")
    parser.add_argument("junior", type=Path, help="results file written by evals.run")
    parser.add_argument("results", type=Path, help="JSON lines file to append to")
    parser.add_argument("--max-confidence", type=float, default=MAX_CONFIDENCE)
    parser.add_argument("--limit", type=int, help="only the first N cases")
    args = parser.parse_args()
    load_dotenv()
    register_before_llm_call_hook(RequestGap())
    cases = escalated(load_records(args.junior), args.max_confidence)[: args.limit]
    finished = run(args.results, cases, lambda line: print(line, file=sys.stderr))
    if records := load(args.results):
        print(f"\n{records[0].result.model_id}, prompt {records[0].prompt_version}\n{summary(records)}", file=sys.stderr)
    sys.exit(0 if finished else 1)


if __name__ == "__main__":
    main()
