"""How bad an incident is, computed from the log. No LLM: the rubric is counting and dividing, and in the first
baselines two different models got it right in only 4 of 17 and 6 of 24 scenarios.

Severity = the share of user-facing requests that fail once the incident has started.
"""

from log_triage.digest import build_digest
from log_triage.schemas import ParseResult, Severity

USER_FACING_SERVICE = "frontend"  # where users feel an incident; one failed request is one ERROR line there
# First threshold met wins; below all of them is "low".
THRESHOLDS: tuple[tuple[float, Severity], ...] = ((0.50, "critical"), (0.30, "high"), (0.10, "medium"))


def severity_for(failing_share: float) -> Severity:
    for threshold, severity in THRESHOLDS:
        if failing_share >= threshold:
            return severity
    return "low"


def measure_severity(result: ParseResult) -> Severity | None:
    """None when the log has no user-facing requests to count, so the report can say so instead of guessing."""
    # The incident starts at the earliest burst of errors in any service: users feel it a little later. Counting
    # healthy requests from before that would hide the impact. Without any burst the whole window counts.
    start = min((s.onset for s in build_digest(result).services if s.onset), default=None)
    levels = [
        e.level for e in result.events if e.service == USER_FACING_SERVICE and (start is None or e.timestamp >= start)
    ]
    failed, succeeded = levels.count("ERROR"), levels.count("INFO")
    return severity_for(failed / (failed + succeeded)) if failed + succeeded else None
