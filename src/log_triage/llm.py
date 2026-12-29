"""The one place that knows how to build the LLM every agent uses, and the only one that knows providers differ.

LLM_PROVIDER in .env picks the provider: "gemini" (default, ADR 0003) or "groq" (ADR 0002).
"""

import os

from crewai import LLM

# Used when GEMINI_MODEL / GROQ_MODEL is unset. Bare model IDs, no provider prefix. Availability varies per account.
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "groq": "openai/gpt-oss-20b"}
DEFAULT_PROVIDER = "gemini"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Room for a reasoning model's hidden thinking plus the answer; both providers count thinking against this cap.
# gpt-oss-20b spent 4,601 of 5,350 output tokens reasoning on one fix plan; Groq's lower default cap cut the JSON
# off mid-answer (json_validate_failed).
MAX_COMPLETION_TOKENS = 8192
# Gemini's client does not retry unless told to. Waits of 1, 2, 4 ... 32 seconds outlast a per-minute rate limit.
GEMINI_ATTEMPTS = 7
# Without a limit, one request that never got an answer kept a run waiting for over 4 minutes. A normal one takes
# seconds. crewai's agent tries a timed-out request twice more, so a dead provider is reported after about 6 minutes.
REQUEST_TIMEOUT_SECONDS = 120


def provider() -> str:
    """An empty LLM_PROVIDER= in .env counts as unset, like every other variable here."""
    name = os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER
    if name not in DEFAULT_MODELS:
        raise RuntimeError(f"LLM_PROVIDER is '{name}', expected one of: {', '.join(DEFAULT_MODELS)}")
    return name


def model_id(senior: bool = False) -> str:
    """The model in use, as the provider names it. The senior engineer can have its own (GEMINI_SENIOR_MODEL or
    GROQ_SENIOR_MODEL); without one it uses the same as everyone else."""
    name = provider()
    own = os.getenv(f"{name.upper()}_SENIOR_MODEL") if senior else None
    return own or os.getenv(f"{name.upper()}_MODEL") or DEFAULT_MODELS[name]


def _api_key(variable: str) -> str:
    key = os.getenv(variable)
    if not key:  # no sensible default exists, so stop here rather than with a 401 halfway through a run
        raise RuntimeError(f"{variable} is not set. Copy .env.example to .env and put your key in it.")
    return key


def build_llm(temperature: float = 0, reasoning_effort: str | None = None, senior: bool = False) -> LLM:
    """A NEW LLM object on every call. crewai adds up token usage per LLM object over its whole life, so two agents
    sharing one would count every call twice and spoil the cost numbers.

    reasoning_effort ("low", "medium", "high") only matters for reasoning models; None keeps the provider default.
    """
    if provider() == "gemini":
        return _build_gemini(model_id(senior), temperature, reasoning_effort)
    return _build_groq(model_id(senior), temperature, reasoning_effort)


def _build_gemini(model: str, temperature: float, reasoning_effort: str | None) -> LLM:
    from google.genai import types  # here, so a groq run does not need the Gemini package

    return LLM(
        model=f"gemini/{model}",  # crewai's native Gemini provider
        api_key=_api_key("GEMINI_API_KEY"),
        temperature=temperature,
        max_output_tokens=MAX_COMPLETION_TOKENS,
        # Gemini's name for reasoning effort. crewai does not translate reasoning_effort for this provider.
        thinking_config=types.ThinkingConfig(thinking_level=reasoning_effort),
        client_params={
            "http_options": types.HttpOptions(
                timeout=int(REQUEST_TIMEOUT_SECONDS * 1000),  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=GEMINI_ATTEMPTS),
            )
        },
    )


def _build_groq(model: str, temperature: float, reasoning_effort: str | None) -> LLM:
    # Groq speaks the OpenAI API, so we use CrewAI's native OpenAI provider with a custom base URL (ADR 0002).
    # The "groq/..." LiteLLM route in crewai 1.15.30 sends a `cache_breakpoint` field that Groq rejects.
    # custom_openai=True strips one leading "openai/" from the model, so we always add exactly one.
    return LLM(
        model=f"openai/{model}",
        base_url=GROQ_BASE_URL,
        custom_openai=True,
        api_key=_api_key("GROQ_API_KEY"),
        temperature=temperature,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        reasoning_effort=reasoning_effort,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
