"""The read-only log tools, called through run() as an agent would."""

import pytest

from log_triage.parser import parse_log
from log_triage.tools.log_search import MAX_LINE_CHARS, MAX_LINES, Lookups, log_tools

LOG = """\
2026-01-15T14:00:05.900Z api ERROR call to main-db timed out
2026-01-15T14:00:01.000Z main-db INFO healthy
2026-01-15T14:00:02.000Z main-db WARN slow query
2026-01-15T14:00:06.000Z api WARN slow reply from MAIN-DB
"""
SEARCH, READ = log_tools(parse_log(LOG).events, Lookups(limit=100))


def test_search_counts_by_service_and_level_and_gives_line_numbers() -> None:
    summary, *lines = SEARCH.run(text="main-db").splitlines()  # the message only: main-db's own lines do not count
    assert summary == "2 lines contain 'main-db': api ERROR 1, api WARN 1"
    assert lines[0].startswith("line 1: 2026-01-15T14:00:05.900Z api ERROR") and lines[1].startswith("line 4:")


def test_search_can_be_limited_to_one_service() -> None:
    assert SEARCH.run(text="slow", service="main-db").splitlines()[0] == "1 lines from main-db contain 'slow': main-db WARN 1"


def test_finding_nothing_is_a_clear_answer() -> None:
    assert SEARCH.run(text="redis") == "No lines contain 'redis'."


def test_reading_hides_info_but_says_so() -> None:
    args = {"service": "main-db", "start": "14:00:00", "end": "14:00:10"}
    assert READ.run(**args).splitlines() == [
        "main-db from 14:00:00 to 14:00:10: ERROR 0, WARN 1, INFO 1 (INFO lines not shown)",
        "line 3: 2026-01-15T14:00:02.000Z main-db WARN slow query",
    ]
    assert "line 2:" in READ.run(**args, include_info=True)


def test_the_end_second_is_included_and_later_ones_are_not() -> None:
    text = READ.run(service="api", start="14:00:05", end="14:00:05")
    assert "line 1:" in text and "line 4:" not in text


def test_a_range_can_run_past_midnight() -> None:
    log = "2026-01-15T23:59:59.000Z db WARN a\n2026-01-16T00:00:01.000Z db WARN b\n2026-01-16T12:00:00.000Z db WARN c\n"
    text = log_tools(parse_log(log).events, Lookups(limit=1))[1].run(service="db", start="23:59:00", end="00:01:00")
    assert "WARN 2" in text and "line 3:" not in text


@pytest.mark.parametrize(
    ("tool", "args", "message"),
    [
        (SEARCH, {"text": " "}, "text is empty"),
        (SEARCH, {"text": "x", "service": "db"}, "no service 'db'. Services: api, main-db"),
        (READ, {"service": "db", "start": "14:00:00", "end": "14:01:00"}, "no service 'db'"),
        (READ, {"service": "api", "start": "2pm", "end": "14:01:00"}, "must look like 14:05:30"),
    ],
)
def test_a_wrong_argument_is_explained_not_raised(tool, args: dict[str, str], message: str) -> None:  # type: ignore[no-untyped-def]
    text = tool.run(**args)
    assert text.startswith("Error:") and message in text


def test_long_results_are_cut_and_say_so() -> None:
    log = "".join(f"2026-01-15T14:00:{s:02}.000Z db ERROR boom {'x' * 1000}\n" for s in range(MAX_LINES + 5))
    text = log_tools(parse_log(log).events, Lookups(limit=1))[0].run(text="boom")
    assert text.startswith(f"{MAX_LINES + 5} lines") and text.endswith("(5 later lines not shown)")
    assert max(len(line) for line in text.splitlines()) < MAX_LINE_CHARS + 40


def test_the_tools_share_one_budget_and_record_what_was_asked() -> None:
    lookups = Lookups(limit=2)
    search, read = log_tools(parse_log(LOG).events, lookups)
    search.run(text="slow")
    read.run(service="api", start="14:00:00", end="14:01:00")
    assert search.run(text="main-db").startswith("No lookups left (2 used)")
    assert len(lookups.made) == 2 and lookups.made[0].startswith("search_logs(text='slow'")
