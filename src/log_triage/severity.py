"""How bad an incident is, computed from the log. No LLM: the rubric is counting and dividing, and in the first
baselines two different models got it right in only 4 of 17 and 6 of 24 scenarios.

Severity = the share of user-facing requests that fail once users have started to feel the incident.
"""

from datetime import datetime

from log_triage.digest import build_digest
from log_triage.schemas import Digest, ParseResult, Severity

USER_FACING_SERVICE = "frontend"  # where users feel an incident; one failed request is one ERROR line there
# First threshold met wins; below all of them is "low".
THRESHOLDS: tuple[tuple[float, Severity], ...] = ((0.50, "critical"), (0.30, "high"), (0.10, "medium"))
MIN_REPEATS = 3  # a new kind of error seen fewer times than this may just be background noise


def severity_for(failing_share: float) -> Severity:
    for threshold, severity in THRESHOLDS:
        if failing_share >= threshold:
            return severity
    return "low"


def _impact_start(digest: Digest) -> datetime | None:
    """When users began to feel it: the first new kind of error in the user-facing service that keeps coming back.

    Not the first trouble anywhere: a harmless problem in another service can come minutes earlier, and the healthy
    requests in between would make the incident look milder. That is only the fallback, for when the failures are not
    a new kind of error (e.g. the log starts mid-incident). None means nothing marks a start, so everything counts.
    """
    failures = [
        p.first_seen
        for s in digest.services
        if s.service == USER_FACING_SERVICE
        for p in s.patterns
        if p.novel and p.level == "ERROR" and p.count >= MIN_REPEATS
    ]
    return min(failures or [s.onset for s in digest.services if s.onset], default=None)


def measure_severity(result: ParseResult) -> Severity | None:
    """None when the log has no user-facing requests to count, so the report can say so instead of guessing."""
    start = _impact_start(build_digest(result))
    levels = [
        e.level for e in result.events if e.service == USER_FACING_SERVICE and (start is None or e.timestamp >= start)
    ]
    failed, succeeded = levels.count("ERROR"), levels.count("INFO")
    return severity_for(failed / (failed + succeeded)) if failed + succeeded else None
