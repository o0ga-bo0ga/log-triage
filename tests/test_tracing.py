"""Offline tests for tracing: it is optional, it cannot break a triage, and it says what a run found."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from log_triage import flow, tracing
from log_triage.classifier import ClassifyResult


class FakeClient:
    def __init__(self, accepted: bool = True) -> None:
        self.accepted = accepted
        self.spans: list[dict[str, Any]] = []
        self.flushed = 0

    def auth_check(self) -> bool:
        return self.accepted

    @contextmanager
    def start_as_current_observation(self, **values: Any) -> Any:
        self.spans.append(values)
        yield SimpleNamespace(update=values.update)

    def flush(self) -> None:
        self.flushed += 1


@pytest.fixture(autouse=True)
def off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)


def with_keys(monkeypatch: pytest.MonkeyPatch, get_client: Any) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "p")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "s")
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(get_client=get_client))


def test_without_both_keys_tracing_is_off_and_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "p")
    assert not tracing.start_tracing()
    with tracing.traced("triage") as found:
        found["root_cause"] = "main-db"
    tracing.finish_tracing()


def test_rejected_keys_or_no_connection_do_not_stop_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreachable() -> None:
        raise ConnectionError("no network")

    with_keys(monkeypatch, lambda: FakeClient(accepted=False))
    assert not tracing.start_tracing()
    with_keys(monkeypatch, unreachable)
    assert not tracing.start_tracing()


def test_a_run_becomes_one_trace_that_says_what_it_found(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeClient()
    monkeypatch.setattr(tracing, "_client", client)
    failed = ClassifyResult(incident=None, error="gave up", model_id="m", total_tokens=None, attempts=3)
    monkeypatch.setattr(flow, "classify", lambda parsed, service_map: failed)
    flow.triage("2026-01-15T14:00:00.000Z main-db WARN slow query\n", escalate=False)
    tracing.finish_tracing()
    assert [s["name"] for s in client.spans] == ["triage"] and client.flushed == 1
    assert client.spans[0]["output"]["root_cause"] is None and client.spans[0]["output"]["second_look"] is None


def test_what_was_found_is_recorded_even_when_the_run_crashes(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeClient()
    monkeypatch.setattr(tracing, "_client", client)
    with pytest.raises(ValueError), tracing.traced("triage") as found:
        found["status"] = "started"
        raise ValueError
    assert client.spans[0]["output"] == {"status": "started"}
