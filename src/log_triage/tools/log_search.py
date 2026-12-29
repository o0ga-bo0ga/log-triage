"""Read-only tools for looking through one incident's log. For an agent that has to follow a clue.

They only see events that are already parsed and in memory: no file, network or write access, so nothing in a log line
can talk an agent into changing anything. It can still mislead the agent, which is why answers are checked as well.

Every answer says how much was left out. An agent that takes 30 lines for all of them would draw wrong conclusions.
Mistakes in the arguments come back as text, so the agent can correct itself.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from log_triage.schemas import LogEvent

MAX_LINES = 30  # lines shown per call
MAX_LINE_CHARS = 300  # one huge line must not fill the model's context


@dataclass
class Lookups:
    """A budget shared by all the tools of one agent, and a record of what it looked at. When it runs out the tools say
    so, which leaves the agent a normal turn to answer in; crewai's max_iter cuts it off and drops the answer format."""

    limit: int
    made: list[str] = field(default_factory=list)  # e.g. "search_logs(text='main-db')"


def _show(events: list[LogEvent]) -> list[str]:
    """The first MAX_LINES events, each with the line number a citation needs."""
    lines = []
    for e in events[:MAX_LINES]:
        raw = e.raw if len(e.raw) <= MAX_LINE_CHARS else e.raw[:MAX_LINE_CHARS] + "... (cut)"
        lines.append(f"line {e.line_number}: {raw}")
    if len(events) > MAX_LINES:
        lines.append(f"({len(events) - MAX_LINES} later lines not shown)")
    return lines


class _LogTool(BaseTool):
    events: list[LogEvent] = Field(exclude=True, repr=False)
    lookups: Lookups = Field(exclude=True, repr=False)

    def _run(self, **arguments: Any) -> str:
        if len(self.lookups.made) >= self.lookups.limit:
            return f"No lookups left ({self.lookups.limit} used). Give your final answer from what you have seen."
        self.lookups.made.append(f"{self.name}({', '.join(f'{k}={v!r}' for k, v in arguments.items())})")
        return self._look(**arguments)

    def _look(self, **arguments: Any) -> str:
        raise NotImplementedError

    def _unknown_service(self, service: str) -> str | None:
        services = sorted({e.service for e in self.events})
        return None if service in services else f"Error: no service '{service}'. Services: {', '.join(services)}"


class SearchLogsInput(BaseModel):
    text: str = Field(description="Text to look for, e.g. 'main-db' or 'timed out'. Upper and lower case are the same.")
    service: str = Field(default="", description="Only lines logged by this service. Leave empty for all services.")


class SearchLogsTool(_LogTool):
    name: str = "search_logs"
    description: str = (
        "Find log lines whose message contains some text, e.g. every line that mentions a service. Returns how many "
        f"lines match per service and level, then the first {MAX_LINES} with their line numbers."
    )
    args_schema: type[BaseModel] = SearchLogsInput

    def _look(self, text: str, service: str = "") -> str:
        if not text.strip():
            return "Error: text is empty."
        if service and (error := self._unknown_service(service)):
            return error
        found = [
            e for e in self.events if text.lower() in e.message.lower() and (not service or e.service == service)
        ]
        where = f" from {service}" if service else ""
        if not found:
            return f"No lines{where} contain '{text}'."
        counts = Counter((e.service, e.level) for e in found)
        summary = ", ".join(f"{name} {level} {n}" for (name, level), n in counts.most_common())
        return "\n".join([f"{len(found)} lines{where} contain '{text}': {summary}", *_show(found)])


class ServiceLogsInput(BaseModel):
    service: str = Field(description="The service whose lines to read, e.g. 'orders-api'")
    start: str = Field(description="From this time of day in UTC, as HH:MM:SS")
    end: str = Field(description="Up to and including this time of day in UTC, as HH:MM:SS")
    include_info: bool = Field(default=False, description="Also show INFO lines, not only WARN and ERROR")


class ServiceLogsTool(_LogTool):
    name: str = "get_service_logs"
    description: str = (
        "Read what one service logged between two times, e.g. just before the errors began. Shows WARN and ERROR lines "
        f"unless include_info is true, the first {MAX_LINES} at most, with their line numbers."
    )
    args_schema: type[BaseModel] = ServiceLogsInput

    def _look(self, service: str, start: str, end: str, include_info: bool = False) -> str:
        if error := self._unknown_service(service):
            return error
        try:
            first, last = (datetime.strptime(t.strip(), "%H:%M:%S").time() for t in (start, end))
        except ValueError:
            return f"Error: start and end must look like 14:05:30, got '{start}' and '{end}'."
        between = [e for e in self.events if e.service == service and _in_range(e.timestamp, first, last)]
        shown = [e for e in between if include_info or e.level != "INFO"]
        counts = Counter(e.level for e in between)
        summary = ", ".join(f"{level} {counts[level]}" for level in ("ERROR", "WARN", "INFO"))
        hidden = " (INFO lines not shown)" if counts["INFO"] and not include_info else ""
        return "\n".join([f"{service} from {start} to {end}: {summary}{hidden}", *_show(shown)])


def _in_range(timestamp: datetime, first: time, last: time) -> bool:
    """Whole seconds, so 14:05:30 includes 14:05:30.900. A range that ends before it starts runs past midnight."""
    clock = timestamp.time().replace(microsecond=0)
    return first <= clock <= last if first <= last else clock >= first or clock <= last


def log_tools(events: list[LogEvent], lookups: Lookups) -> list[BaseTool]:
    """Both tools over one log, in time order so that "the first lines" means the earliest."""
    ordered = sorted(events, key=lambda e: e.timestamp)
    return [SearchLogsTool(events=ordered, lookups=lookups), ServiceLogsTool(events=ordered, lookups=lookups)]
