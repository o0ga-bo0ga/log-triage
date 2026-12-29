import socket

import pytest
from crewai import Agent, Crew, Task

from log_triage import llm as llm_module
from log_triage.llm import DEFAULT_MODELS, GEMINI_ATTEMPTS, MAX_COMPLETION_TOKENS, build_llm, model_id, provider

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


def test_the_output_cap_thinking_level_and_retries_reach_gemini() -> None:
    llm = build_llm(reasoning_effort="low")
    assert llm.model == "gemini-3.5-flash-lite" and llm.max_output_tokens == MAX_COMPLETION_TOKENS
    assert llm.thinking_config.thinking_level.value == "LOW"
    assert llm.client_params["http_options"].retry_options.attempts == GEMINI_ATTEMPTS
    assert build_llm().thinking_config.thinking_level is None  # provider default


def test_the_time_limit_reaches_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert build_llm().timeout == llm_module.REQUEST_TIMEOUT_SECONDS


def test_a_gemini_request_that_never_gets_an_answer_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real request to a local server that accepts the connection and then stays silent."""
    monkeypatch.setattr(llm_module, "REQUEST_TIMEOUT_SECONDS", 0.2)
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
