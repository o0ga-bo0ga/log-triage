"""The triage pipeline as a CrewAI Flow: plain-Python steps and two agent crews, wired by events.

    parse → classify_incident → route ─ "escalated" → ask_senior → route_reviewed ─┐
                                      │                                            │
                                      ├─ "classified"   ◄──────────────────────────┤ → suggest_fix → assemble_report
                                      └─ "unclassified" ◄──────────────────────────┘ → report_failure

kickoff() returns the TriageReport, or None when nobody could produce a valid diagnosis. Everything else (attempts,
tokens, errors) stays on flow.state for whoever needs it, e.g. the eval runner.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from crewai.flow import Flow, listen, router, start
from dotenv import load_dotenv
from pydantic import BaseModel

from log_triage.classifier import ClassifyResult, classify
from log_triage.escalation import needs_second_look, settle
from log_triage.fix_suggestor import SuggestResult, suggest
from log_triage.llm import model_id
from log_triage.parser import parse_log
from log_triage.schemas import ClassifiedIncident, Escalation, ParseResult, ReviewedIncident, Severity, TriageReport
from log_triage.senior import ReviewResult, review
from log_triage.service_map import ServiceMap, load_service_map
from log_triage.severity import USER_FACING_SERVICE, measure_severity
from log_triage.tracing import finish_tracing, start_tracing, traced
from log_triage.validation import check_chain_order, silent_suspect


class TriageState(BaseModel):
    """Everything one triage run produced. Every field has a default, as Flow state requires."""

    log_text: str = ""  # input
    service_map: ServiceMap | None = None  # optional input: which service calls which
    escalate: bool = True  # input: may the senior engineer be asked?
    parsed: ParseResult | None = None
    severity: Severity | None = None
    classified: ClassifyResult | None = None  # the junior's answer
    reviewed: ReviewResult | None = None  # the senior's, if it was asked
    escalation: Escalation | None = None
    incident: ClassifiedIncident | ReviewedIncident | None = None  # the final diagnosis
    suggested: SuggestResult | None = None
    report: TriageReport | None = None


def review_note(escalation: Escalation, incident: ClassifiedIncident) -> str:
    """One sentence on what the second look means for the reader. Never "confirmed": two reviews by similar models can
    share a mistake (measured: when they agreed they were right 13 of 20 times)."""
    pick = incident.root_cause_candidates[0].service if incident.root_cause_candidates else "no service"
    if escalation.outcome == "agreed":
        note = f"A second review agreed on {pick}. That is not proof."
        assert escalation.review is not None
        if escalation.review.category != incident.category:
            note += f" It saw a different kind of fault: {escalation.review.category}."
        return note
    if escalation.outcome == "overruled":
        assert escalation.first_answer is not None
        first = escalation.first_answer.root_cause_candidates[0].service
        return f"A second review blamed {pick} instead of {first}. Check both; the first answer is under escalation."
    if escalation.outcome == "only_answer":
        return f"The first review named no root cause. {pick} comes from the second review alone."
    if escalation.outcome == "cannot_tell":
        return "A second review could not tell where the incident started, so this is only the first review's answer."
    return f"The first review was not sure enough and the second one failed, so nobody checked this ({escalation.error})."


def caveats(state: TriageState) -> list[str]:
    """What the reader should know before trusting the report. Written by code, never by the model."""
    assert state.parsed is not None and state.classified is not None and state.incident is not None
    notes: list[str] = []
    if state.escalation:
        notes.append(review_note(state.escalation, state.incident))
    from_senior = state.escalation is not None and state.escalation.outcome in ("overruled", "only_answer")
    source = state.reviewed if from_senior else state.classified  # whose lines the diagnosis cites
    assert source is not None
    unparsed = len(state.parsed.unparsed)
    if unparsed:
        total = unparsed + len(state.parsed.events)
        reasons = ", ".join(f"{r} {n}" for r, n in sorted(Counter(u.reason for u in state.parsed.unparsed).items()))
        notes.append(f"{unparsed} of {total} log lines could not be parsed and were not analysed ({reasons}).")
    if state.severity is None:
        notes.append(f"Severity unknown: the log has no {USER_FACING_SERVICE} requests to measure user impact from.")
    if source.attempts > 1:
        notes.append(f"The diagnosis needed {source.attempts} attempts before it passed validation.")
    if silent := silent_suspect(state.incident, state.parsed.events):
        notes.append(f"{silent} logged nothing in this window. It is suspected only because other services name it.")
    if source.moved_lines:
        listed = ", ".join(str(n) for n in source.moved_lines)
        notes.append(f"Cited lines moved from symptoms to evidence, because the suspected service logged them: {listed}.")
    suggested = state.suggested
    if suggested is not None and suggested.plan is None:
        notes.append(f"No fix plan: the fix suggestor failed after {suggested.attempts} attempts ({suggested.error}).")
    elif suggested is not None and suggested.plan is not None:
        if suggested.attempts > 1:
            notes.append(f"The fix plan needed {suggested.attempts} attempts before it passed validation.")
        for warning in check_chain_order(suggested.plan, state.parsed.events):
            notes.append(f"Causal order differs from log time at {warning.location}: {warning.message}.")
    return notes


class TriageFlow(Flow[TriageState]):
    @start()
    def parse(self) -> None:
        self.state.parsed = parse_log(self.state.log_text)
        self.state.severity = measure_severity(self.state.parsed)

    @listen(parse)
    def classify_incident(self) -> None:
        assert self.state.parsed is not None
        self.state.classified = classify(self.state.parsed, self.state.service_map)
        self.state.incident = self.state.classified.incident

    # Labels are events, not method names: a label equal to a method name makes crewai loop or refuse to start.
    @router(classify_incident)
    def route(self) -> Literal["escalated", "classified", "unclassified"]:
        if self.state.escalate and needs_second_look(self.state.incident):
            return "escalated"
        return "classified" if self.state.incident is not None else "unclassified"

    @listen("escalated")
    def ask_senior(self) -> None:
        assert self.state.parsed is not None and self.state.classified is not None
        self.state.reviewed = review(self.state.classified.incident, self.state.parsed)
        self.state.incident, self.state.escalation = settle(self.state.classified, self.state.reviewed)

    @router(ask_senior)
    def route_reviewed(self) -> Literal["classified", "unclassified"]:
        return "classified" if self.state.incident is not None else "unclassified"

    @listen("classified")
    def suggest_fix(self) -> None:
        assert self.state.parsed is not None and self.state.incident is not None
        self.state.suggested = suggest(self.state.incident, self.state.parsed)

    @listen(suggest_fix)
    def assemble_report(self) -> TriageReport:
        assert self.state.classified is not None and self.state.incident is not None
        assert self.state.suggested is not None
        self.state.report = TriageReport(
            incident=self.state.incident,
            escalation=self.state.escalation,
            severity=self.state.severity,
            plan=self.state.suggested.plan,
            caveats=caveats(self.state),
            model_id=self.state.classified.model_id,
        )
        return self.state.report

    @listen("unclassified")
    def report_failure(self) -> None:
        return None  # the reasons are on state.classified.error and, if it was asked, state.escalation


def trace_summary(state: TriageState) -> dict[str, object]:
    """What to see at a glance in a list of traces, without opening each one."""
    incident = state.incident
    named = incident.root_cause_candidates if incident else []
    return {
        "root_cause": named[0].service if named else None,
        "category": incident.category if incident else None,
        "status": incident.status if incident else None,
        "severity": state.severity,
        "junior_confidence": state.classified.incident.confidence if state.classified and state.classified.incident else None,
        "second_look": state.escalation.outcome if state.escalation else None,
    }


def triage(
    log_text: str, service_map: ServiceMap | None = None, escalate: bool = True
) -> tuple[TriageReport | None, TriageState]:
    """Run the whole pipeline on one log. Returns the report and the full state of the run. escalate=False never asks
    the senior engineer, so evals can measure the classifier alone."""
    flow = TriageFlow()
    # Not through kickoff(inputs=...): inputs are recorded in the trace, and the whole log does not belong there.
    flow.state.log_text = log_text
    flow.state.service_map = service_map
    flow.state.escalate = escalate
    with traced("triage", model=model_id(), senior_model=model_id(senior=True)) as found:
        report = flow.kickoff()
        found.update(trace_summary(flow.state))
    return report, flow.state


if __name__ == "__main__":
    # Triage one log: python -m log_triage.flow data/sample_logs/<scenario>.log [report.json] [--map services.json] [--no-senior]
    # CrewAI prints its progress panels to stdout, so give a path to get the report as a clean JSON file.
    parser = argparse.ArgumentParser(description="Triage one log file.")
    parser.add_argument("log", type=Path)
    parser.add_argument("report", type=Path, nargs="?", help="write the report here instead of printing it")
    parser.add_argument("--map", type=Path, help='JSON file of who calls whom: {"frontend": ["api-gateway"]}')
    parser.add_argument("--no-senior", action="store_true", help="skip the second look at unsure diagnoses")
    args = parser.parse_args()
    load_dotenv()
    start_tracing()
    service_map = load_service_map(args.map) if args.map else None
    report, state = triage(args.log.read_text(), service_map, escalate=not args.no_senior)
    finish_tracing()
    if report is None:
        print(f"No report: {state.classified.error if state.classified else 'nothing ran'}", file=sys.stderr)
        sys.exit(1)
    if args.report:
        args.report.write_text(report.model_dump_json(indent=2) + "\n")
        print(f"Report written to {args.report}")
    else:
        print(report.model_dump_json(indent=2))
