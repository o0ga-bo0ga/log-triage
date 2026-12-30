"""Checks on an agent's output that need the log itself. Plain Python, no LLM.

An agent's claims are never trusted: a cited line must be a real parsed event, and it must belong to the service the
agent says it does. Every check returns ALL the problems found (never stops at the first), so a retry can show the
model everything that was wrong and evals can count them.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from log_triage.schemas import ClassifiedIncident, FixPlan, LogEvent, SeniorReview

# unknown_service: the service never logged anything and no cited line from another service names it either.
# unseen_service:  the top suspect logged nothing, so "identified" claims too much.
# unknown_line:    the line number is not a parsed event (it does not exist, or the parser rejected it).
# wrong_service:   the line exists but belongs to another service than the one claimed (or, for a symptom line,
#                  it is the candidate's own line, which belongs in evidence_lines).
# out_of_order:    a causal-chain link happened before the link listed ahead of it.
# unexplained_suspect: the senior engineer decided without saying why this suspect is not the cause.
ProblemKind = Literal["unknown_service", "unseen_service", "unknown_line", "wrong_service", "out_of_order", "unexplained_suspect"]


class Problem(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: ProblemKind
    location: str  # where in the agent's output, e.g. "root_cause_candidates[1]"
    message: str  # written so it can be shown to the model on a retry


class _Facts:
    """What the log says, built once from the parsed events."""

    def __init__(self, events: list[LogEvent]) -> None:
        self.by_line = {e.line_number: e for e in events}
        self.services = {e.service for e in events}

    def check(self, location: str, service: str, line_number: int | None = None) -> list[Problem]:
        problems: list[Problem] = []
        if service not in self.services:
            problems.append(Problem(kind="unknown_service", location=location, message=f"service '{service}' does not appear in the log"))
        if line_number is not None:
            event = self.by_line.get(line_number)
            if event is None:
                problems.append(Problem(kind="unknown_line", location=location, message=f"line {line_number} is not a parsed log event"))
            elif event.service != service:
                problems.append(
                    Problem(
                        kind="wrong_service",
                        location=location,
                        message=f"line {line_number} belongs to '{event.service}', not '{service}'",
                    )
                )
        return problems

    def names(self, line_number: int, service: str) -> bool:
        """Does this line exist and mention the service as a whole word?"""
        event = self.by_line.get(line_number)
        return event is not None and bool(re.search(rf"(?<![\w-]){re.escape(service)}(?![\w-])", event.message))

    def check_suspect(self, location: str, service: str, evidence: list[int], symptoms: list[int]) -> list[Problem]:
        problems = self.check(location, service)
        # A crashed service may have logged nothing, or its logs were lost. It is a fair suspect if somebody complains
        # about it by name; without that it may be made up.
        if problems and any(self.names(n, service) for n in symptoms):
            problems = []
        elif problems:
            message = f"service '{service}' does not appear in the log, and no symptom line you cite names it"
            problems = [Problem(kind="unknown_service", location=location, message=message)]
        for line_number in evidence:  # the service's own lines: must exist and belong to it
            problems += [p for p in self.check(location, service, line_number) if p.kind != "unknown_service"]
        for line_number in symptoms:  # lines from OTHER services showing the effect
            problems += [p for p in self.check(location, service, line_number) if p.kind == "unknown_line"]
            event = self.by_line.get(line_number)
            if event is not None and event.service == service:
                message = f"line {line_number} is {service}'s own line: move it to evidence_lines"
                problems.append(Problem(kind="wrong_service", location=location, message=message))
        return problems


def check_incident(incident: ClassifiedIncident, events: list[LogEvent]) -> list[Problem]:
    """Every candidate must be a service the log knows, with real lines behind it, and a top candidate that logged nothing
    can only be a tentative answer: nobody has seen its side."""
    facts = _Facts(events)
    problems: list[Problem] = []
    for i, c in enumerate(incident.root_cause_candidates):
        problems += facts.check_suspect(f"root_cause_candidates[{i}]", c.service, c.evidence_lines, c.symptom_lines)
    if silent := silent_suspect(incident, events):
        if incident.status == "identified":
            message = f"'{silent}' logged nothing, so this can only be 'tentative': say in limitations that its logs are missing"
            problems.append(Problem(kind="unseen_service", location="status", message=message))
    return problems


def silent_suspect(incident: ClassifiedIncident, events: list[LogEvent]) -> str | None:
    """The top candidate, if it has no lines of its own in the log."""
    top = incident.root_cause_candidates[0].service if incident.root_cause_candidates else None
    return top if top is not None and all(e.service != top for e in events) else None


def check_review(review: SeniorReview, suspects: list[str], events: list[LogEvent]) -> list[Problem]:
    """The same citation rules for the senior engineer's pick, real lines behind every rejection, and, once it has
    decided, a reason for each suspect it did not pick: that is what the report shows when it overrules someone."""
    facts = _Facts(events)
    problems: list[Problem] = []
    if review.verdict == "decided":
        problems += facts.check_suspect(
            "root_cause_service", review.root_cause_service, review.evidence_lines, review.symptom_lines
        )
        explained = {review.root_cause_service, *(r.service for r in review.ruled_out)}
        problems += [
            Problem(kind="unexplained_suspect", location="ruled_out", message=f"say why '{s}' is not the root cause")
            for s in suspects
            if s not in explained
        ]
    for i, rejected in enumerate(review.ruled_out):
        for line_number in rejected.lines:
            if line_number not in facts.by_line:
                message = f"line {line_number} is not a parsed log event"
                problems.append(Problem(kind="unknown_line", location=f"ruled_out[{i}]", message=message))
    return problems


def _refile(
    service: str, evidence: list[int], symptoms: list[int], service_of: dict[int, str]
) -> tuple[list[int], list[int], list[int]]:
    """(evidence, symptoms, lines moved), without repeats in evidence and in the order given."""
    own = [n for n in symptoms if service_of.get(n) == service]
    return list(dict.fromkeys([*evidence, *own])), [n for n in symptoms if n not in own], own


def refile_own_lines(incident: ClassifiedIncident, events: list[LogEvent]) -> tuple[ClassifiedIncident, list[int]]:
    """Move symptom lines that a candidate logged itself to its evidence lines. Returns (incident, lines moved).

    Safe to do in code because the log says whose line it is, so there is one right place for it. Every other problem
    (a line that does not exist, another service's line given as evidence) would need a guess, so it goes back to the
    model.
    """
    service_of = {e.line_number: e.service for e in events}
    moved: list[int] = []
    candidates = []
    for c in incident.root_cause_candidates:
        evidence, symptoms, own = _refile(c.service, c.evidence_lines, c.symptom_lines, service_of)
        moved += own
        candidates.append(c.model_copy(update={"evidence_lines": evidence, "symptom_lines": symptoms}))
    return incident.model_copy(update={"root_cause_candidates": candidates}), moved


def refile_review(review: SeniorReview, events: list[LogEvent]) -> tuple[SeniorReview, list[int]]:
    """refile_own_lines for the senior engineer's pick."""
    service_of = {e.line_number: e.service for e in events}
    evidence, symptoms, moved = _refile(
        review.root_cause_service, review.evidence_lines, review.symptom_lines, service_of
    )
    return review.model_copy(update={"evidence_lines": evidence, "symptom_lines": symptoms}), moved


def check_plan(plan: FixPlan, events: list[LogEvent]) -> list[Problem]:
    """Every link in the causal chain must be a real line from the service it names. Links are numbered from 1,
    the same numbering `addresses` uses."""
    facts = _Facts(events)
    problems: list[Problem] = []
    for position, link in enumerate(plan.how_it_happened, start=1):
        problems += facts.check(f"how_it_happened[{position}]", link.service, link.line_number)
    return problems


def check_chain_order(plan: FixPlan, events: list[LogEvent]) -> list[Problem]:
    """Links logged earlier than the link listed ahead of them. A WARNING for the report, never a reason to reject:
    logs record when something was noticed, not when it began, so a sound causal chain can run against log time
    (seen live: a memory leak's first heap warning was logged 8s after the gateway errors it caused)."""
    by_line = {e.line_number: e for e in events}
    warnings: list[Problem] = []
    previous: LogEvent | None = None
    for position, link in enumerate(plan.how_it_happened, start=1):
        event = by_line.get(link.line_number)
        if event is None:
            continue  # check_plan reports it; it has no timestamp to compare
        if previous is not None and event.timestamp < previous.timestamp:
            warnings.append(
                Problem(
                    kind="out_of_order",
                    location=f"how_it_happened[{position}]",
                    message=f"line {event.line_number} ({event.timestamp:%H:%M:%S}) was logged before the link listed "
                    f"ahead of it, line {previous.line_number} ({previous.timestamp:%H:%M:%S})",
                )
            )
        previous = event
    return warnings
