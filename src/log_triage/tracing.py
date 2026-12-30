"""Optional tracing with Langfuse: every step, agent, tool call and LLM request of a run, with times and tokens.

Off unless both Langfuse keys are set. When it is on, the prompts, the answers and the log lines in them are sent to
the Langfuse server in LANGFUSE_BASE_URL. Tracing is a way to watch a run, never a reason for one to fail: if Langfuse
cannot be reached the triage goes on without it.

CrewAI's events become OpenTelemetry spans through OpenInference, which is not tied to Langfuse, so changing to
another tool should only change this file.
"""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

_client: Any = None  # the Langfuse client while tracing is on


def start_tracing() -> bool:
    """Call once, after loading .env and before the first triage. Returns whether tracing is on."""
    global _client
    if _client is not None:
        return True
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return False
    try:
        # Imported here, so that a run without tracing neither needs nor loads them.
        from langfuse import get_client
        from openinference.instrumentation.crewai import CrewAIInstrumentor

        client = get_client()
        if not client.auth_check():
            raise RuntimeError("the keys were not accepted")
        CrewAIInstrumentor().instrument(use_event_listener=True)
    except Exception as e:  # whatever goes wrong here, the triage matters more
        logger.warning("Running without tracing, %s: %.200s", type(e).__name__, e)
        return False
    _client = client
    return True


@contextmanager
def traced(name: str, **details: Any) -> Iterator[dict[str, Any]]:
    """Group everything that happens inside into one trace. Put what is known only at the end in the yielded dict.
    Does nothing while tracing is off."""
    found: dict[str, Any] = {}
    if _client is None:
        yield found
        return
    with _client.start_as_current_observation(as_type="span", name=name, metadata=details) as span:
        try:
            yield found
        finally:
            span.update(output=found)


def finish_tracing() -> None:
    """Send what is still waiting. Spans go out in the background, so a program that just ends would lose the last."""
    if _client is not None:
        _client.flush()
