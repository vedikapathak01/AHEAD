"""Thin wrapper around the AI used by the LLM agents: Claude, or Google Gemini's free tier.

Claude is used if ANTHROPIC_API_KEY is set, otherwise Gemini if GEMINI_API_KEY is set.

Every agent has a deterministic fallback, so AHEAD runs end-to-end without an
API key. When a key is present, agents call ``structured()`` which returns a
validated Pydantic object, or ``None`` if the call fails for any reason (the
caller then falls back to rules and records why).
"""
import copy
import hashlib
import json
import logging
import os
import threading
import time
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from .config import AI_CACHE_PATH, GEMINI_MODELS, LLM_EFFORT, LLM_MODEL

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
calls_ok = calls_failed = 0  # so a run can report whether Claude really answered


def provider() -> str:
    """'claude', 'gemini' or '' when no usable key is configured."""
    if os.getenv("AHEAD_DISABLE_LLM") == "1":
        return ""
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        try:
            import anthropic  # noqa: F401
            return "claude"
        except ImportError:
            pass
    return "gemini" if _gemini_key() else ""


def available() -> bool:
    return bool(provider())


def name() -> str:
    return "Google Gemini" if provider() == "gemini" else "Claude"


def model() -> str:
    return (_gemini_used or GEMINI_MODELS[0]) if provider() == "gemini" else LLM_MODEL


# --- Google Gemini (free tier) ----------------------------------------------------

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
GEMINI_TIMEOUT, GEMINI_TOTAL = 12, 30  # seconds per attempt, and per question to the AI
_gemini_variant = 0               # request format that worked last
_gemini_skip = {}                 # model -> time until which it is skipped
_gemini_used = ""                 # the model that answered last
_gemini_cache = None              # same prompt -> same answer, kept on disk: faster, repeatable, saves free quota
_cache_lock = threading.Lock()


def _cache() -> dict:
    global _gemini_cache
    if _gemini_cache is None:
        try:
            _gemini_cache = json.loads(AI_CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _gemini_cache = {}
    return _gemini_cache


def _remember(key: str, answer: str) -> None:
    with _cache_lock:
        _cache()[key] = answer
        try:
            AI_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            AI_CACHE_PATH.write_text(json.dumps(_gemini_cache), encoding="utf-8")
        except OSError as e:
            log.warning("Could not save Gemini answers: %s", e)


def _gemini_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def _inline_refs(schema: dict) -> dict:
    """Pydantic puts nested models under $defs; Gemini's docs do not list $ref, so write them out in place."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            target = copy.deepcopy(defs[node["$ref"].split("/")[-1]])
            target.update({k: v for k, v in node.items() if k != "$ref"})
            return walk(target)
        return {k: walk(v) for k, v in node.items() if k != "$defs"}

    return walk(schema)


def _ask_gemini(prompt: str, schema: Type[T]) -> Optional[T]:
    global last_error, _gemini_used, _gemini_variant
    import httpx

    key = hashlib.sha256(f"{schema.__name__}\n{prompt}".encode()).hexdigest()
    if key in _cache():
        try:
            return schema.model_validate_json(_cache()[key])
        except ValueError:
            pass  # saved by an older version
    json_schema = _inline_refs(schema.model_json_schema())
    as_json = {"responseMimeType": "application/json", "responseJsonSchema": json_schema}
    brief = {"thinkingConfig": {"thinkingLevel": "low"}}  # long thinking makes the app feel stuck
    variants = [{**as_json, **brief}, as_json]  # some models do not accept a thinking level
    headers = {"x-goog-api-key": _gemini_key(), "Content-Type": "application/json"}
    start = time.monotonic()
    models = [m for m in GEMINI_MODELS if _gemini_skip.get(m, 0) < start] or GEMINI_MODELS[:1]
    for model_id in models:
        for i in sorted(range(len(variants)), key=lambda i: i != _gemini_variant):
            left = GEMINI_TOTAL - (time.monotonic() - start)
            if left < 3:
                log.warning("LLM call failed: %s", last_error)
                return None
            body = {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": variants[i]}
            try:
                r = httpx.post(GEMINI_URL.format(model_id), headers=headers, json=body, timeout=min(GEMINI_TIMEOUT, left))
            except httpx.TimeoutException:
                last_error = f"{model_id} took too long to answer"
                _gemini_skip[model_id] = time.monotonic() + 300  # do not wait for it again for five minutes
                break
            except httpx.HTTPError as e:
                last_error = f"Could not reach Google Gemini: {type(e).__name__}"
                return None
            if r.status_code == 200:
                try:
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    out = schema.model_validate_json("".join(p.get("text", "") for p in parts if not p.get("thought")))
                except Exception as e:  # blocked, empty or malformed answer
                    last_error = f"{model_id} gave an unusable answer ({type(e).__name__})"
                    continue
                _gemini_used, _gemini_variant = model_id, i
                _remember(key, out.model_dump_json())
                return out
            try:
                detail = r.json()["error"]["message"]
            except Exception:
                detail = r.text
            last_error = f"{model_id} error {r.status_code}: {detail[:200]}"
            if r.status_code in (401, 403) or "api key" in detail.lower():
                log.warning("LLM call failed: %s", last_error)
                return None  # a bad key fails for every model
            if r.status_code != 400:
                if r.status_code == 429:
                    _gemini_skip[model_id] = time.monotonic() + 30
                break  # limit reached, model missing or busy: try the next model
    log.warning("LLM call failed: %s", last_error)
    return None


# --- Claude -----------------------------------------------------------------------

def _get_client():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic()
    return _client


def structured(prompt: str, schema: Type[T], max_tokens: int = 16000) -> Optional[T]:
    """Ask the AI for a response matching ``schema``. Returns None on any failure."""
    global calls_ok, calls_failed
    if not available():
        return None
    out = _ask(prompt, schema, max_tokens)
    if out is None:
        calls_failed += 1
    else:
        calls_ok += 1
    return out


def _ask(prompt: str, schema: Type[T], max_tokens: int) -> Optional[T]:
    global last_error
    if provider() == "gemini":
        return _ask_gemini(prompt, schema)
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
