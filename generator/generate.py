"""Synthetic multi-service log + label generator. Plain Python, no LLM, fully seeded.

One scenario = one log file + one labels file. Usage from the repo root:

    python -m generator.generate --category db_slowdown --difficulty hard --seed 1
    python -m generator.generate --all --seeds 3
"""

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from generator.faults import DECOY_ERRORS, ENTRY_ERRORS, FAULTS, TRANSITIVE_ERRORS, VAGUE_FAULTS, Fault
from generator.topology import (
    BASE_ERRORS,
    BASE_WARNS,
    DEPENDENCIES,
    ENTRYPOINT,
    HEALTHY,
    callers_by_depth,
)

WINDOW_START = datetime(2026, 1, 15, 14, 0, 0, tzinfo=timezone.utc)
WINDOW_MINUTES = 30
HOP_DELAY_SECONDS = 3  # each hop up the call chain notices the failure a little later
BASE_WARN_PER_MIN = 0.5
BASE_ERROR_PER_MIN = 0.1
PATHS = ("checkout", "cart", "orders", "products", "account")

# Target share of failing frontend requests, one per severity band. The scenario picks one, and every fault
# rate is scaled so the frontend lands near it. All rates scale together, so the loudness ordering (difficulty)
# is unchanged and severity does not depend on difficulty.
IMPACT_LEVELS = (0.05, 0.2, 0.4, 0.65)

# A false lead (see _false_lead) starts this many minutes before the real fault, with a burst so it counts as an onset.
FALSE_LEAD_MINUTES_BEFORE = (1.0, 3.0)
FALSE_LEAD_BURST = 8  # WARN lines in the first 20 seconds
FALSE_LEAD_WARN_PER_MIN = 4  # after that, about as quiet as the real origin in `hard`

# Messy scenarios (see _messy): how often a direct caller leaves out who failed, and how often someone mentions the
# false lead. Both are our choice, not measured from real logs.
UNNAMED_CHANCE = 0.5  # per calling service, because one service logs in one style
MENTION_CHANCE = 0.5  # per scenario
MENTION_LINES = (2, 4)
MENTION_WARNS = ("slow reply from {origin} ({slow}ms), retry succeeded",)

# Severity rubric: share of frontend requests that fail after the fault starts.
# First threshold met wins; below all of them is "low".
SEVERITY_THRESHOLDS = ((0.50, "critical"), (0.30, "high"), (0.10, "medium"))


@dataclass(frozen=True)
class Profile:
    """How loud each part of the incident is, in ERROR lines per minute (WARN for origin_warn)."""

    origin_error_per_min: int
    origin_warn_per_min: int
    symptom_per_min: int  # per affected caller service
    has_decoy: bool


# easy: the origin is the loudest service.
# ambiguous: an unrelated decoy service is exactly as loud as the origin.
# hard: the origin only logs a few warnings; the loudest services are downstream symptoms.
PROFILES: dict[str, Profile] = {
    "easy": Profile(origin_error_per_min=60, origin_warn_per_min=3, symptom_per_min=20, has_decoy=False),
    "ambiguous": Profile(origin_error_per_min=30, origin_warn_per_min=3, symptom_per_min=12, has_decoy=True),
    "hard": Profile(origin_error_per_min=0, origin_warn_per_min=4, symptom_per_min=30, has_decoy=False),
}


@dataclass(frozen=True)
class Event:
    ts: datetime
    service: str
    level: str
    message: str

    def format(self) -> str:
        ts = self.ts.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return f"{ts} {self.service} {self.level} {self.message}"


@dataclass(frozen=True)
class Labels:
    scenario_id: str
    seed: int
    category: str
    severity: str
    root_cause_service: str
    difficulty: str
    fault_start: str
    window_start: str
    window_end: str
    affected_services: list[str]  # origin first, then callers by distance from the origin
    decoy_service: str | None
    impact_scale: float
    user_error_rate: float  # failing share of frontend requests after fault_start; severity is derived from it
    noise: float  # extra bad lines inserted, as a fraction of the log's size (0 = clean)
    expected_unparsed: dict[str, int]  # parser rejection reason -> number of injected lines
    vague: bool = False  # fault messages in vaguer words (faults.VAGUE_FAULTS)
    false_lead_service: str | None = None  # shows a harmless problem before the real fault (see _false_lead)
    false_lead_category: str | None = None
    messy: bool = False  # complaints are less helpful (see _messy)
    unnamed_by: list[str] = field(default_factory=list)  # direct callers that never say which service failed
    false_lead_mentioned_by: str | None = None  # a service that logs a few harmless warnings naming the false lead
    missing_logs: bool = False  # the root cause service's lines are not in the log; the right status is "tentative"


@dataclass(frozen=True)
class Scenario:
    labels: Labels
    lines: list[str]


def _fields(rng: random.Random, origin: str = "", callee: str = "") -> dict[str, object]:
    return {
        "ms": rng.randint(5, 120),
        "fast": rng.randint(1, 15),
        "slow": rng.randint(1000, 30000),
        "id": rng.randint(10000, 99999),
        "n": rng.randint(1, 99),
        "pct": rng.randint(95, 99),
        "mem": rng.randint(1800, 2040),
        "path": rng.choice(PATHS),
        "ver": f"v2.{rng.randint(1, 30)}.{rng.randint(0, 9)}",
        "status": rng.choice((502, 503, 504)),
        "origin": origin,
        "callee": callee,
    }


def _ms(ts: datetime) -> datetime:
    """Truncate to milliseconds, the precision written to the log, so labels can be recomputed from the file."""
    return ts.replace(microsecond=ts.microsecond // 1000 * 1000)


def _severity(user_error_rate: float) -> str:
    for threshold, severity in SEVERITY_THRESHOLDS:
        if user_error_rate >= threshold:
            return severity
    return "low"


def _user_error_rate(events: list[Event], fault_start: datetime) -> float:
    """Failing share of frontend requests (ERROR / (ERROR + INFO)) from fault_start on."""
    levels = [e.level for e in events if e.service == ENTRYPOINT and e.ts >= fault_start]
    errors = levels.count("ERROR")
    return errors / (errors + levels.count("INFO"))


def _count(rng: random.Random, per_min: float, minutes: float) -> int:
    """Number of lines for a rate over a duration, with +-20% jitter."""
    mean = per_min * minutes
    return rng.randint(int(mean * 0.8), int(mean * 1.2))


def _emit(
    rng: random.Random,
    service: str,
    level: str,
    templates: tuple[str, ...],
    count: int,
    start: datetime,
    end: datetime,
    origin: str = "",
    callee: str = "",
) -> list[Event]:
    span = (end - start).total_seconds()
    return [
        Event(
            ts=_ms(start + timedelta(seconds=rng.uniform(0, span))),
            service=service,
            level=level,
            message=rng.choice(templates).format(**_fields(rng, origin, callee)),
        )
        for _ in range(count)
    ]


def _baseline(rng: random.Random, end: datetime) -> list[Event]:
    events: list[Event] = []
    for service, profile in HEALTHY.items():
        for level, templates, per_min in (
            ("INFO", profile.info, profile.info_per_min),
            ("WARN", BASE_WARNS, BASE_WARN_PER_MIN),
            ("ERROR", BASE_ERRORS, BASE_ERROR_PER_MIN),
        ):
            count = _count(rng, per_min, WINDOW_MINUTES)
            events += _emit(rng, service, level, templates, count, WINDOW_START, end)
    return events


def _fault_events(
    rng: random.Random,
    fault: Fault,
    profile: Profile,
    scale: float,
    origin: str,
    start: datetime,
    end: datetime,
) -> tuple[list[Event], list[str], int]:
    """Events caused by the fault. Returns (events, affected services origin-first, origin error count).

    `scale` multiplies all the profile's rates (see IMPACT_LEVELS).
    """
    minutes = (end - start).total_seconds() / 60
    events: list[Event] = []

    for level, template in fault.lead_in:
        events += _emit(rng, origin, level, (template,), 1, start, start + timedelta(seconds=2), origin)

    warn_count = _count(rng, profile.origin_warn_per_min * scale, minutes)
    events += _emit(rng, origin, "WARN", fault.origin_warn, warn_count, start, end, origin)
    error_count = _count(rng, profile.origin_error_per_min * scale, minutes)
    events += _emit(rng, origin, "ERROR", fault.origin_error, error_count, start, end, origin)

    affected = [origin]
    for depth, services in enumerate(callers_by_depth(origin), start=1):
        upstream = list(affected)  # only services from earlier levels can be a callee
        symptom_start = start + timedelta(seconds=depth * HOP_DELAY_SECONDS)
        symptom_minutes = (end - symptom_start).total_seconds() / 60
        for service in services:
            if depth == 1:
                templates = fault.caller_errors
            elif service == ENTRYPOINT:
                templates = ENTRY_ERRORS
            else:
                templates = TRANSITIVE_ERRORS
            callee = next(d for d in DEPENDENCIES[service] if d in upstream)
            count = _count(rng, profile.symptom_per_min * scale, symptom_minutes)
            events += _emit(rng, service, "ERROR", templates, count, symptom_start, end, origin, callee)
            affected.append(service)

    return events, affected, error_count


def _false_lead(
    faults: dict[str, Fault], true_category: str, uninvolved: list[str], fault_start: datetime, end: datetime, key: str
) -> tuple[list[Event], str, str]:
    """A second service shows the warning signs of a different fault shortly BEFORE the real one, but nothing comes of
    it: it logs no errors and no caller complains about it. Coming first is what makes it tempting; that every failing
    caller points elsewhere is what makes it solvable. Returns (events, service, category).

    Uses its own RNG, so the rest of the scenario is identical with or without the false lead.
    """
    rng = random.Random(f"{key}-false-lead")
    options = [
        (service, fault)
        for fault in faults.values()
        # An expired certificate always hurts callers, so it cannot be harmless.
        if fault.category not in (true_category, "cert_expiry")
        for service in fault.origins
        if service in uninvolved
    ]
    service, fault = rng.choice(options)
    start = _ms(fault_start - timedelta(minutes=rng.uniform(*FALSE_LEAD_MINUTES_BEFORE)))
    events: list[Event] = []
    for level, template in fault.lead_in:
        events += _emit(rng, service, level, (template,), 1, start, start + timedelta(seconds=1), service)
    burst_end = start + timedelta(seconds=20)
    events += _emit(rng, service, "WARN", fault.origin_warn, FALSE_LEAD_BURST, start, burst_end, service)
    count = _count(rng, FALSE_LEAD_WARN_PER_MIN, (end - burst_end).total_seconds() / 60)
    events += _emit(rng, service, "WARN", fault.origin_warn, count, burst_end, end, service)
    return events, service, fault.category


def _messy(
    fault_events: list[Event], origin: str, lead_service: str, lead_start: datetime, end: datetime, key: str
) -> tuple[list[Event], list[Event], list[str], str | None]:
    """Make "who is being complained about" a weaker clue, as in real logs. Some direct callers say "upstream" instead
    of naming the origin, and sometimes a caller of the false lead mentions it, for a problem that solved itself.
    Returns (fault events reworded, extra events, callers that name nobody, the service mentioning the false lead).

    Uses its own RNG, so everything else is identical to the plain false-lead scenario.
    """
    rng = random.Random(f"{key}-messy")
    unnamed = [s for s, calls in DEPENDENCIES.items() if origin in calls and rng.random() < UNNAMED_CHANCE]
    reworded = [
        replace(e, message=e.message.replace(origin, "upstream")) if e.service in unnamed else e for e in fault_events
    ]
    if rng.random() >= MENTION_CHANCE:
        return reworded, [], unnamed, None
    mentioner = rng.choice([s for s, calls in DEPENDENCIES.items() if lead_service in calls])
    count = rng.randint(*MENTION_LINES)
    extra = _emit(rng, mentioner, "WARN", MENTION_WARNS, count, lead_start, end, lead_service)
    return reworded, extra, unnamed, mentioner


NOISE_KINDS = ("stack_trace", "empty", "unknown_level", "bad_timestamp", "json", "truncated")
UNKNOWN_LEVELS = ("WARNING", "FATAL", "DEBUG")


def _add_noise(lines: list[str], noise: float, scenario_id: str) -> tuple[list[str], dict[str, int]]:
    """Insert extra lines a correct parser must reject. Valid lines are never changed or removed, so the parsed
    events must equal the clean log's events. Returns (new lines, rejection reason -> count injected).

    Uses its own RNG, so the clean part of the scenario is identical with or without noise.
    """
    rng = random.Random(f"{scenario_id}-noise")
    error_indexes = [i for i, line in enumerate(lines) if line.split(" ", 3)[2] == "ERROR"]
    inserts: dict[int, list[str]] = {}  # insert after the line at this index
    expected: Counter[str] = Counter()

    for _ in range(round(len(lines) * noise)):
        kind = rng.choice(NOISE_KINDS)
        i = rng.choice(error_indexes) if kind == "stack_trace" else rng.randrange(len(lines))
        timestamp, service, _level, message = lines[i].split(" ", 3)

        if kind == "stack_trace":
            package = service.replace("-", "_")
            new = [
                f"    at com.shop.{package}.Handler.handle(Handler.java:{rng.randint(10, 400)})"
                for _ in range(rng.randint(2, 4))
            ]
            reason = "continuation"
        elif kind == "empty":
            new, reason = [""], "empty"
        elif kind == "unknown_level":
            new, reason = [f"{timestamp} {service} {rng.choice(UNKNOWN_LEVELS)} {message}"], "unknown_level"
        elif kind == "bad_timestamp":
            new, reason = [f"2026-13-45T25:61:00.000Z {service} INFO {message}"], "bad_timestamp"
        elif kind == "json":
            record = {"ts": timestamp, "service": service, "level": "error", "msg": message}
            new, reason = [json.dumps(record)], "malformed"
        else:  # truncated: cut inside the timestamp, as if the write was interrupted
            new, reason = [lines[i][: rng.randint(5, 23)]], "malformed"

        inserts.setdefault(i, []).extend(new)
        expected[reason] += len(new)

    noisy: list[str] = []
    for i, line in enumerate(lines):
        noisy.append(line)
        noisy.extend(inserts.get(i, []))
    return noisy, dict(expected)


def generate_scenario(
    category: str,
    difficulty: str,
    seed: int,
    noise: float = 0.0,
    vague: bool = False,
    false_lead: bool = False,
    messy: bool = False,
    missing_logs: bool = False,
) -> Scenario:
    """Same arguments always yield identical logs and labels. noise > 0 adds unparseable lines (see _add_noise).
    vague=True changes only the wording of the fault's messages: same times, services, levels and counts.
    false_lead=True only adds lines (see _false_lead).
    messy=True is a false-lead scenario with less helpful complaints (see _messy).
    missing_logs=True only removes lines: all of the root cause service's, as if it stopped logging or its logs were lost.
    What is left to find it by is that its callers name it, so it cannot be combined with messy."""
    if messy and missing_logs:
        raise ValueError("messy and missing_logs together could leave nothing that points at the root cause")
    false_lead = false_lead or messy
    faults = VAGUE_FAULTS if vague else FAULTS
    fault = faults[category]
    profile = PROFILES[difficulty]
    rng = random.Random(f"{category}-{difficulty}-{seed}")

    end = WINDOW_START + timedelta(minutes=WINDOW_MINUTES)
    fault_start = _ms(WINDOW_START + timedelta(minutes=WINDOW_MINUTES * rng.uniform(0.35, 0.65)))
    origin = rng.choice(fault.origins)
    target = rng.choice(IMPACT_LEVELS)
    # Frontend errors per minute that give `target` failures next to its healthy traffic, divided by the
    # profile's own frontend error rate = the multiplier for all rates.
    scale = target / (1 - target) * HEALTHY[ENTRYPOINT].info_per_min / profile.symptom_per_min

    events = _baseline(rng, end)
    fault_events, affected, origin_error_count = _fault_events(rng, fault, profile, scale, origin, fault_start, end)

    decoy = None
    if profile.has_decoy:
        decoy = rng.choice([s for s in DEPENDENCIES if s not in affected])
        # Same count as the origin's errors, so the two are exactly tied on loudness.
        events += _emit(rng, decoy, "ERROR", DECOY_ERRORS, origin_error_count, fault_start, end)

    lead_service, lead_category, unnamed, mentioner = None, None, [], None
    if false_lead:
        uninvolved = [s for s in DEPENDENCIES if s not in affected and s != decoy]
        key = f"{category}-{difficulty}-{seed}"
        lead_events, lead_service, lead_category = _false_lead(faults, category, uninvolved, fault_start, end, key)
        events += lead_events
        if messy:
            lead_start = min(e.ts for e in lead_events)
            fault_events, extra, unnamed, mentioner = _messy(fault_events, origin, lead_service, lead_start, end, key)
            events += extra
    events += fault_events

    if missing_logs:
        events = [e for e in events if e.service != origin]
    events.sort(key=lambda e: (e.ts, e.service))
    user_error_rate = round(_user_error_rate(events, fault_start), 3)
    scenario_id = f"{category}-{difficulty}-s{seed}"
    scenario_id += "-vague" * vague + "-false-lead" * false_lead + "-messy" * messy
    scenario_id += "-missing-logs" * missing_logs + ("-noisy" if noise else "")
    lines = [e.format() for e in events]
    expected_unparsed: dict[str, int] = {}
    if noise:
        lines, expected_unparsed = _add_noise(lines, noise, scenario_id)
    labels = Labels(
        scenario_id=scenario_id,
        seed=seed,
        category=category,
        severity=_severity(user_error_rate),
        root_cause_service=origin,
        difficulty=difficulty,
        fault_start=fault_start.isoformat(timespec="milliseconds"),
        window_start=WINDOW_START.isoformat(),
        window_end=end.isoformat(),
        affected_services=affected,
        decoy_service=decoy,
        impact_scale=round(scale, 3),
        user_error_rate=user_error_rate,
        noise=noise,
        expected_unparsed=expected_unparsed,
        vague=vague,
        false_lead_service=lead_service,
        false_lead_category=lead_category,
        messy=messy,
        unnamed_by=unnamed,
        false_lead_mentioned_by=mentioner,
        missing_logs=missing_logs,
    )
    return Scenario(labels=labels, lines=lines)


def rebuild(labels: Labels) -> Scenario:
    """The scenario these labels came from. Evals save only the labels, not the log."""
    scenario = generate_scenario(
        labels.category,
        labels.difficulty,
        labels.seed,
        labels.noise,
        vague=labels.vague,
        false_lead=labels.false_lead_service is not None,
        messy=labels.messy,
        missing_logs=labels.missing_logs,
    )
    if scenario.labels != labels:
        raise ValueError(f"{labels.scenario_id}: the generator changed since this run, so its log cannot be rebuilt")
    return scenario


def write_scenario(scenario: Scenario, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scenario_id = scenario.labels.scenario_id
    (out_dir / f"{scenario_id}.log").write_text("\n".join(scenario.lines) + "\n")
    (out_dir / f"{scenario_id}.labels.json").write_text(json.dumps(asdict(scenario.labels), indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic multi-service logs with labels.")
    parser.add_argument("--category", choices=sorted(FAULTS))
    parser.add_argument("--difficulty", choices=sorted(PROFILES))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--all", action="store_true", help="every category x difficulty")
    parser.add_argument("--seeds", type=int, default=1, help="with --all: seeds 1..N per combination")
    parser.add_argument("--noise", type=float, default=0.0, help="fraction of extra unparseable lines, e.g. 0.01")
    parser.add_argument("--vague", action="store_true", help="fault messages in vaguer words")
    parser.add_argument("--false-lead", action="store_true", help="add a harmless problem before the real fault")
    parser.add_argument("--messy", action="store_true", help="a false lead, and complaints that often name nobody")
    parser.add_argument("--missing-logs", action="store_true", help="leave out the root cause service's own lines")
    parser.add_argument("--out", type=Path, default=Path("data/sample_logs"))
    args = parser.parse_args()

    if args.all:
        combos = [(c, d, s) for c in FAULTS for d in PROFILES for s in range(1, args.seeds + 1)]
    elif args.category and args.difficulty:
        combos = [(args.category, args.difficulty, args.seed)]
    else:
        parser.error("give --category and --difficulty, or --all")

    for category, difficulty, seed in combos:
        scenario = generate_scenario(
            category, difficulty, seed, args.noise, args.vague, args.false_lead, args.messy, args.missing_logs
        )
        write_scenario(scenario, args.out)
        print(f"{scenario.labels.scenario_id}: {len(scenario.lines)} lines, root cause {scenario.labels.root_cause_service}")


if __name__ == "__main__":
    main()
