"""Single-entrypoint Gemini LLM client with disk cache, rate limits, and retries.

Why it exists: enforces free-tier discipline, Pydantic validation, and logging.
Pipeline stage: shared LLM layer called by baseline RAG and all Phase 3-7 steps.
"""

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from app.config import Settings

logger = logging.getLogger(__name__)

_LLM_LOCK = threading.Lock()
_LAST_LLM_CALL_AT = 0.0


class LLMError(Exception):
    """Base exception for LLM configuration, API, or schema failures."""


class LLMConfigurationError(LLMError):
    """Raised when GEMINI_API_KEY is missing for an uncached live LLM call."""


class LLMRateLimitError(LLMError):
    """Raised when Gemini keeps returning HTTP 429 after exponential backoff."""


class LLMResponseError(LLMError):
    """Raised when an LLM response is empty or fails Pydantic validation."""


@dataclass(frozen=True)
class LLMUsage:
    """Token and timing metadata recorded for every LLM call."""

    model: str
    cached: bool
    prompt_tokens: int
    output_tokens: int
    total_tokens: int
    latency_seconds: float


def _throttle_llm(
    min_interval_seconds: float,
    *,
    clock_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
) -> None:
    global _LAST_LLM_CALL_AT
    if min_interval_seconds <= 0:
        return
    with _LLM_LOCK:
        now = clock_fn()
        elapsed = now - _LAST_LLM_CALL_AT
        if _LAST_LLM_CALL_AT > 0 and elapsed < min_interval_seconds:
            sleep_fn(min_interval_seconds - elapsed)
        _LAST_LLM_CALL_AT = clock_fn()


def _cache_path_for(
    cache_dir: Path | None,
    *,
    model: str,
    prompt: str,
    system_instruction: str | None,
    schema: type[BaseModel],
    temperature: float,
) -> Path | None:
    if cache_dir is None:
        return None
    payload = {
        "model": model,
        "system_instruction": system_instruction or "",
        "prompt": prompt,
        "schema": schema.model_json_schema(),
        "temperature": temperature,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return cache_dir / f"{digest}.json"


def _parse_response[T: BaseModel](response: Any, schema: type[T]) -> T:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    if isinstance(parsed, dict):
        try:
            return schema.model_validate(parsed)
        except ValidationError as exc:
            raise LLMResponseError(f"LLM parsed dict failed validation: {exc}") from exc

    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise LLMResponseError("LLM returned empty text response.")
    try:
        return schema.model_validate_json(raw_text)
    except ValidationError as exc:
        raise LLMResponseError(
            f"LLM JSON response failed {schema.__name__} validation: {exc}"
        ) from exc


def generate_structured[T: BaseModel](
    *,
    model: str,
    prompt: str,
    schema: type[T],
    settings: Settings,
    system_instruction: str | None = None,
    temperature: float = 0.0,
    client: Any | None = None,
    cache_dir: Path | None = None,
    min_interval_seconds: float | None = None,
    max_retries: int = 3,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, LLMUsage]:
    """Call Gemini with structured output, disk caching, rate limiting, and backoff.

    Args:
        model: Gemini model identifier (for example, settings.llm_model_smart).
        prompt: User/task prompt sent to the model.
        schema: Pydantic BaseModel class defining the required JSON response schema.
        settings: Application configuration containing GEMINI_API_KEY and defaults.
        system_instruction: Optional system instruction separate from untrusted data.
        temperature: Sampling temperature (default 0.0 for reproducibility).
        client: Optional google-genai Client or fake client for tests.
        cache_dir: Optional override for disk cache directory.
        min_interval_seconds: Optional override for minimum spacing between API calls.
        max_retries: Maximum retries on HTTP 429 or transient 5xx API errors.
        clock_fn: Monotonic clock function.
        sleep_fn: Sleep function.

    Returns:
        Tuple of (validated Pydantic object, LLMUsage metrics).

    Raises:
        LLMConfigurationError: If GEMINI_API_KEY is missing on an uncached live call.
        LLMRateLimitError: If Gemini returns 429 after exhausting retries.
        LLMResponseError: If output is empty or fails Pydantic validation.
        LLMError: On non-retryable Gemini API errors.
    """
    active_cache_dir = (
        cache_dir if cache_dir is not None else settings.data_dir / "cache" / "llm"
    )
    cache_path = _cache_path_for(
        active_cache_dir,
        model=model,
        prompt=prompt,
        system_instruction=system_instruction,
        schema=schema,
        temperature=temperature,
    )

    if cache_path is not None and cache_path.exists():
        cached_blob = json.loads(cache_path.read_text(encoding="utf-8"))
        validated = schema.model_validate(cached_blob["response"])
        usage = LLMUsage(
            model=model,
            cached=True,
            prompt_tokens=int(cached_blob.get("prompt_tokens", 0)),
            output_tokens=int(cached_blob.get("output_tokens", 0)),
            total_tokens=int(cached_blob.get("total_tokens", 0)),
            latency_seconds=0.0,
        )
        logger.info(
            "LLM call model=%s cached=True prompt_tokens=%d output_tokens=%d "
            "total_tokens=%d seconds=0.000",
            model,
            usage.prompt_tokens,
            usage.output_tokens,
            usage.total_tokens,
        )
        return validated, usage

    if client is None and not settings.gemini_api_key.strip():
        raise LLMConfigurationError("GEMINI_API_KEY is not configured in .env.")

    active_client = client or genai.Client(api_key=settings.gemini_api_key.strip())
    interval = (
        settings.llm_min_interval_seconds
        if min_interval_seconds is None
        else min_interval_seconds
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
        temperature=temperature,
        system_instruction=system_instruction,
    )

    started_at = clock_fn()
    response = _call_with_retry(
        active_client,
        model=model,
        prompt=prompt,
        config=config,
        interval=interval,
        max_retries=max_retries,
        clock_fn=clock_fn,
        sleep_fn=sleep_fn,
    )
    elapsed = max(0.0, clock_fn() - started_at)
    parsed = _parse_response(response, schema)

    usage_meta = getattr(response, "usage_metadata", None)
    prompt_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
    total_tokens = int(
        getattr(usage_meta, "total_token_count", 0) or (prompt_tokens + output_tokens)
    )
    usage = LLMUsage(
        model=model,
        cached=False,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        latency_seconds=elapsed,
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "model": model,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "response": parsed.model_dump(mode="json"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    logger.info(
        "LLM call model=%s cached=False prompt_tokens=%d output_tokens=%d "
        "total_tokens=%d seconds=%.3f",
        model,
        prompt_tokens,
        output_tokens,
        total_tokens,
        elapsed,
    )
    return parsed, usage


def _call_with_retry(
    client: Any,
    *,
    model: str,
    prompt: str,
    config: types.GenerateContentConfig,
    interval: float,
    max_retries: int,
    clock_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
) -> Any:
    for attempt in range(max_retries + 1):
        _throttle_llm(interval, clock_fn=clock_fn, sleep_fn=sleep_fn)
        try:
            return client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
        except errors.APIError as exc:
            if exc.code in (429, 500, 502, 503, 504):
                if attempt < max_retries:
                    wait_seconds = 4.0 * (2**attempt)
                    logger.warning(
                        "Gemini API %s on attempt %d/%d; retrying in %.1fs",
                        exc.code,
                        attempt + 1,
                        max_retries + 1,
                        wait_seconds,
                    )
                    sleep_fn(wait_seconds)
                    continue
                if exc.code == 429:
                    raise LLMRateLimitError(
                        f"Gemini API rate limit (429) persisted after retries: {exc}"
                    ) from exc
            raise LLMError(f"Gemini API error ({exc.code}): {exc.message}") from exc

    raise LLMRateLimitError("Exhausted Gemini API retries.")
