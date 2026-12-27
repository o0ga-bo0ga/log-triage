"""Offline tests for the optional service map: loading it, and that it only touches the prompt when given."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from log_triage import classifier
from log_triage.attempts import Attempted
from log_triage.parser import parse_log
from log_triage.service_map import load_service_map, render_service_map

PARSED = parse_log("2026-01-15T14:00:00.000Z main-db WARN slow query\n")


def test_a_map_file_loads_and_renders(tmp_path: Path) -> None:
    path = tmp_path / "map.json"
    path.write_text('{"api": ["main-db", "cache"], "main-db": []}')
    assert render_service_map(load_service_map(path)) == "api calls: main-db, cache\nmain-db calls: nothing"


@pytest.mark.parametrize("text", ['["api"]', '{"api": "main-db"}', "not json"])
def test_a_malformed_map_is_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "map.json"
    path.write_text(text)
    with pytest.raises(ValidationError):
        load_service_map(path)


@pytest.mark.parametrize("service_map", [None, {}, {"api": ["main-db"]}])
def test_the_prompt_changes_only_when_there_is_a_map(
    monkeypatch: pytest.MonkeyPatch, service_map: dict[str, list[str]] | None
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    seen: dict[str, str] = {}

    def fake_kickoff(build_crew, inputs, max_attempts):  # type: ignore[no-untyped-def]
        seen.update(inputs, description=build_crew().tasks[0].description)
        return Attempted(output=None, error="stop here", attempts=1)

    monkeypatch.setattr(classifier, "kickoff_with_retries", fake_kickoff)
    classifier.classify(PARSED, service_map)
    if service_map:
        assert seen["description"] == classifier.MAP_SECTION + classifier.DESCRIPTION
        assert seen["service_map"] == "api calls: main-db"
    else:
        assert seen["description"] == classifier.DESCRIPTION and "service_map" not in seen
