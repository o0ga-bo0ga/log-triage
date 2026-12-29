import socket

import httpx
import pytest
from crewai import Agent, Crew, Task
from crewai.llms.providers.gemini.completion import GeminiCompletion
from google.genai.errors import APIError

from log_triage import llm as llm_module
from log_triage.classifier import build_crew
from log_triage.llm import (
    DEFAULT_MODELS,
    MAX_COMPLETION_TOKENS,
    MAX_RATE_LIMIT_WAIT,
    REQUEST_TRIES,
    RETRY_WAITS,
    LimitReached,
    build_llm,
    model_id,
    provider,
    retry_wait,
)

PROVIDERS = sorted(DEFAULT_MODELS)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake keys (building an LLM makes no network call) and no other settings, whatever this machine has."""
    for name in ("LLM_PROVIDER", "GEMINI_MODEL", "GROQ_MODEL", "GEMINI_SENIOR_MODEL", "GROQ_SENIOR_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


def test_gemini_is_the_default_and_empty_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    assert provider() == "gemini"
    monkeypatch.setenv("LLM_PROVIDER", "")
    assert provider() == "gemini"


def test_an_unknown_provider_is_named_in_the_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemni")
    with pytest.raises(RuntimeError, match="'gemni', expected one of: gemini, groq"):
        build_llm()


@pytest.mark.parametrize("name", PROVIDERS)
def test_each_provider_has_its_own_model_setting(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv("LLM_PROVIDER", name)
    monkeypatch.setenv(f"{name.upper()}_MODEL", "")
    assert model_id() == DEFAULT_MODELS[name]
    monkeypatch.setenv(f"{name.upper()}_MODEL", "some-model")
    assert model_id() == "some-model"


@pytest.mark.parametrize("name", PROVIDERS)
@pytest.mark.parametrize("value", [None, ""])
def test_a_missing_key_fails_early_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str | None
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", name)
    variable = f"{name.upper()}_API_KEY"
    if value is None:
        monkeypatch.delenv(variable)
    else:
        monkeypatch.setenv(variable, value)
    with pytest.raises(RuntimeError, match=f"{variable} is not set"):
        build_llm()


@pytest.mark.parametrize("name", PROVIDERS)
def test_every_call_builds_a_new_llm_object(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv("LLM_PROVIDER", name)
    assert build_llm() is not build_llm()  # shared objects would double-count tokens


def test_groq_gets_exactly_one_openai_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    assert build_llm().model == "qwen/qwen3.8-27b"  # custom_openai strips the one prefix build_llm adds


def test_the_output_cap_and_reasoning_effort_reach_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    llm = build_llm(reasoning_effort="low")
    assert llm.max_completion_tokens == MAX_COMPLETION_TOKENS and llm.reasoning_effort == "low"
    assert build_llm().reasoning_effort is None  # provider default


def test_the_output_cap_and_thinking_level_reach_gemini() -> None:
    llm = build_llm(reasoning_effort="low")
    assert llm.model == "gemini-3.5-flash-lite" and llm.max_output_tokens == MAX_COMPLETION_TOKENS
    assert llm.thinking_config.thinking_level.value == "LOW"
    assert llm.client_params["http_options"].retry_options is None  # only our own policy retries
    assert build_llm().thinking_config.thinking_level is None  # provider default


def test_the_time_limit_reaches_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert build_llm().timeout == llm_module.REQUEST_TIMEOUT_SECONDS and build_llm().max_retries == REQUEST_TRIES - 1


def test_a_gemini_request_that_never_gets_an_answer_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real request to a local server that accepts the connection and then stays silent."""
    monkeypatch.setattr(llm_module, "REQUEST_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(llm_module, "RETRY_WAITS", (0, 0))
    with socket.create_server(("127.0.0.1", 0)) as silent:
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{silent.getsockname()[1]}")
        agent = Agent(role="r", goal="g", backstory="b", llm=build_llm())
        with pytest.raises(Exception, match="timed out"):
            Crew(agents=[agent], tasks=[Task(description="d", expected_output="e", agent=agent)]).kickoff()


@pytest.mark.parametrize("name", PROVIDERS)
def test_the_senior_can_have_its_own_model(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv("LLM_PROVIDER", name)
    monkeypatch.setenv(f"{name.upper()}_SENIOR_MODEL", "")
    assert model_id(senior=True) == model_id()  # empty counts as unset
    monkeypatch.setenv(f"{name.upper()}_SENIOR_MODEL", "stronger")
    assert model_id(senior=True) == "stronger" and model_id() == DEFAULT_MODELS[name]


def api_error(code: int, message: str = "") -> APIError:
    return APIError(code, {"error": {"code": code, "message": message, "status": "S"}})


@pytest.mark.parametrize(
    ("error", "wait"),
    [
        (httpx.ReadTimeout("timed out"), RETRY_WAITS[0]),
        (api_error(503, "high demand"), RETRY_WAITS[0]),
        (api_error(504, "Deadline expired"), RETRY_WAITS[0]),
        (api_error(429, "Requests per minute exceeded. Please retry in 12.5s."), 13.5),
        (api_error(429, "Requests per minute exceeded."), MAX_RATE_LIMIT_WAIT),
        (api_error(429, "requests per day limit exceeded. Please retry in 18h17m33.07s."), None),
        (api_error(400, "bad request"), None),
        (api_error(403, "bad key"), None),
        (ValueError("Failed to validate structured output"), None),  # attempts.py handles it, with feedback
    ],
)
def test_only_failures_that_waiting_can_fix_are_retried(error: Exception, wait: float | None) -> None:
    assert retry_wait(error, failures=1) == wait


@pytest.mark.parametrize(("error", "sent"), [(api_error(503), REQUEST_TRIES), (api_error(429, "per day"), 1), (api_error(429, "per minute"), REQUEST_TRIES)])
def test_a_failing_request_through_an_agent_is_sent_only_this_often(
    monkeypatch: pytest.MonkeyPatch, error: APIError, sent: int
) -> None:
    """Counts what really goes out, so a second layer of retries in crewai would show."""
    calls = []

    def fail(*args: object, **kwargs: object) -> None:
        calls.append(1)
        raise error

    monkeypatch.setattr(llm_module, "RETRY_WAITS", (0, 0))
    monkeypatch.setattr(llm_module, "MAX_RATE_LIMIT_WAIT", 0)
    monkeypatch.setattr(GeminiCompletion, "_handle_completion", fail)
    [task] = build_crew([]).tasks
    with pytest.raises((APIError, LimitReached)):
        Crew(agents=[task.agent], tasks=[task]).kickoff(inputs={"digest": "d", "feedback": ""})
    assert len(calls) == sent
