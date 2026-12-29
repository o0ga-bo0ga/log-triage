"""The one place that knows how to build the LLM every agent uses, and the only one that knows providers differ.

LLM_PROVIDER in .env picks the provider: "gemini" (default, ADR 0003) or "groq" (ADR 0002).
"""

import logging
import os
import re
import time
from typing import Any

import httpx
from crewai import LLM
from crewai.llms.providers.gemini.completion import GeminiCompletion
from google.genai import types
from google.genai.errors import APIError

logger = logging.getLogger(__name__)

# Used when GEMINI_MODEL / GROQ_MODEL is unset. Bare model IDs, no provider prefix. Availability varies per account.
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "groq": "openai/gpt-oss-20b"}
DEFAULT_PROVIDER = "gemini"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Room for a reasoning model's hidden thinking plus the answer; both providers count thinking against this cap.
# gpt-oss-20b spent 4,601 of 5,350 output tokens reasoning on one fix plan; Groq's lower default cap cut the JSON
# off mid-answer (json_validate_failed).
MAX_COMPLETION_TOKENS = 8192
# Without a limit, one request that never got an answer kept a run waiting for over 4 minutes.
REQUEST_TIMEOUT_SECONDS = 120
# How often a failed request is sent in all, and this is the ONLY place that retries it. Every agent sets
# max_retry_limit=0, because crewai's own 3 tries multiplied with the client's 7: one slow model used up a daily limit
# of 20 requests on a single case. The waits are for a busy or broken provider; a rate limit says how long to wait.
REQUEST_TRIES = 3
RETRY_WAITS = (10.0, 30.0)  # seconds, after the first and the second failure
MAX_RATE_LIMIT_WAIT = 65.0  # a per-minute limit is over by then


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


def retry_wait(error: Exception, failures: int) -> float | None:
    """Seconds to wait before sending a failed Gemini request again, or None if that cannot help."""
    if isinstance(error, httpx.TransportError):  # includes timeouts
        return RETRY_WAITS[failures - 1]
    if not isinstance(error, APIError):
        return None
    if error.code == 429:
        if re.search(r"per ?day", str(error), re.IGNORECASE):
            return None  # the daily limit is used up, so every retry today will fail too
        told = re.search(r"retry in ([\d.]+)s", str(error))
        return min(float(told[1]) + 1, MAX_RATE_LIMIT_WAIT) if told else MAX_RATE_LIMIT_WAIT
    return RETRY_WAITS[failures - 1] if error.code == 408 or error.code >= 500 else None


class LimitReached(RuntimeError):
    """Gemini keeps refusing because of a usage limit. Not Google's own error on purpose: crewai wraps every call in one
    more retry loop for rate limits, which recognises that error (even as a cause) and would send it all again."""


class RetryingGemini(GeminiCompletion):
    """crewai's Gemini provider with the retry policy above. Google's client can retry too, but it cannot tell a daily
    limit from a per-minute one and never retries a timeout."""

    def call(self, *args: Any, **kwargs: Any) -> Any:
        for failures in range(1, REQUEST_TRIES + 1):
            try:
                return super().call(*args, **kwargs)
            except Exception as e:
                wait = retry_wait(e, failures) if failures < REQUEST_TRIES else None
                over_limit = isinstance(e, APIError) and e.code == 429
                if wait is None and not over_limit:
                    raise
                reason = str(e)
            if wait is None:
                break
            logger.warning("Gemini request failed, trying again in %.0fs: %.200s", wait, reason)
            time.sleep(wait)
        # Outside the except block, so that Google's error is not attached to this one (see LimitReached).
        raise LimitReached(f"Gemini refused {self.model}, usage limit reached: {reason[:500]}")


def _build_gemini(model: str, temperature: float, reasoning_effort: str | None) -> LLM:
    return RetryingGemini(
        model=model,
        api_key=_api_key("GEMINI_API_KEY"),
        temperature=temperature,
        max_output_tokens=MAX_COMPLETION_TOKENS,
        # Gemini's name for reasoning effort. crewai does not translate reasoning_effort for this provider.
        thinking_config=types.ThinkingConfig(thinking_level=reasoning_effort),
        client_params={"http_options": types.HttpOptions(timeout=int(REQUEST_TIMEOUT_SECONDS * 1000))},  # milliseconds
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
        max_retries=REQUEST_TRIES - 1,  # the OpenAI client does the retrying here
    )
