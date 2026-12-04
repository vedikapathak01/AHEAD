"""Thin wrapper around the Claude API used by the LLM agents.

Every agent has a deterministic fallback, so AHEAD runs end-to-end without an
API key. When a key is present, agents call ``structured()`` which returns a
validated Pydantic object, or ``None`` if the call fails for any reason (the
caller then falls back to rules and records why).
"""
import logging
import os
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from .config import LLM_EFFORT, LLM_MODEL

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

SYSTEM_PROMPT = (
    "You are an epidemiologist assisting AHEAD, a system that generates and tests "
    "hypotheses on NHANES 2021-2023 cross-sectional survey data. Ground every answer "
    "in the variable catalog you are given; never invent variables. Be concise and "
    "scientifically careful: cross-sectional data cannot establish temporality or causation."
)

_client = None
last_error: Optional[str] = None


def available() -> bool:
    if os.getenv("AHEAD_DISABLE_LLM") == "1":
        return False
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def _get_client():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic()
    return _client


def structured(prompt: str, schema: Type[T], max_tokens: int = 16000) -> Optional[T]:
    """Ask Claude for a response matching ``schema``. Returns None on any failure."""
    global last_error
    if not available():
        return None
    import anthropic

    try:
        response = _get_client().messages.parse(
            model=LLM_MODEL,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
            output_config={"effort": LLM_EFFORT},
            # If a safety classifier declines, let the API retry on a fallback model.
            extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
            extra_body={"fallbacks": "default"},
        )
    except anthropic.AuthenticationError as e:
        last_error = f"Authentication failed: {e}"
    except anthropic.RateLimitError as e:
        last_error = f"Rate limited: {e}"
    except anthropic.APIStatusError as e:
        last_error = f"API error {e.status_code}: {e.message}"
    except anthropic.APIConnectionError as e:
        last_error = f"Connection error: {e}"
    except Exception as e:  # schema validation and anything unexpected
        last_error = f"{type(e).__name__}: {e}"
    else:
        if response.stop_reason == "refusal":
            last_error = "Model declined the request"
            return None
        if response.stop_reason == "max_tokens":
            last_error = "Response hit max_tokens"
            return None
        if response.parsed_output is None:
            last_error = "No structured output returned"
        return response.parsed_output
    log.warning("LLM call failed: %s", last_error)
    return None
