"""Tests for the single-entrypoint Gemini LLM wrapper in app/llm.py."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors
from pydantic import BaseModel

from app.config import Settings
from app.llm import (
    LLMConfigurationError,
    LLMError,
    LLMRateLimitError,
    LLMResponseError,
    generate_structured,
)


class SampleSchema(BaseModel):
    answer: str
    score: int


class FakeModels:
    """Fake google-genai models namespace returning queued outputs or errors."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def generate_content(self, **_kwargs: object) -> object:
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeGenAIClient:
    """Minimal fake matching google.genai.Client.models.generate_content."""

    def __init__(self, responses: list[object]) -> None:
        self.models = FakeModels(responses)


def _fake_response(
    payload: dict[str, object] | str,
    *,
    prompt_tokens: int = 120,
    output_tokens: int = 40,
) -> SimpleNamespace:
    text = (
        payload
        if isinstance(payload, str)
        else SampleSchema(**payload).model_dump_json()
    )
    return SimpleNamespace(
        text=text,
        parsed=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=prompt_tokens + output_tokens,
        ),
    )


def test_generate_structured_caches_by_model_prompt_and_schema(tmp_path: Path) -> None:
    """generate_structured caches validated JSON responses on disk."""
    settings = Settings(_env_file=None, data_dir=tmp_path, gemini_api_key="test-key")
    fake_client = FakeGenAIClient(
        [
            _fake_response({"answer": "first", "score": 9}),
            _fake_response({"answer": "different prompt", "score": 5}),
        ]
    )

    first_val, first_usage = generate_structured(
        model="gemini-3.8-flash",
        prompt="Summarize GNN IDS",
        schema=SampleSchema,
        settings=settings,
        client=fake_client,
        min_interval_seconds=0.0,
    )
    second_val, second_usage = generate_structured(
        model="gemini-3.8-flash",
        prompt="Summarize GNN IDS",
        schema=SampleSchema,
        settings=settings,
        client=fake_client,
        min_interval_seconds=0.0,
    )
    third_val, _ = generate_structured(
        model="gemini-3.8-flash",
        prompt="Different prompt",
        schema=SampleSchema,
        settings=settings,
        client=fake_client,
        min_interval_seconds=0.0,
    )

    assert fake_client.models.calls == 2
    assert first_val == SampleSchema(answer="first", score=9)
    assert first_usage.cached is False
    assert first_usage.total_tokens == 160
    assert second_val == first_val
    assert second_usage.cached is True
    assert third_val.answer == "different prompt"


def test_generate_structured_retries_429_and_raises_when_exhausted(
    tmp_path: Path,
) -> None:
    """generate_structured backs off on 429 and raises LLMRateLimitError if stuck."""
    settings = Settings(_env_file=None, data_dir=tmp_path, gemini_api_key="test-key")
    rate_err = errors.APIError(
        429,
        {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    sleep_calls: list[float] = []

    succeeding_client = FakeGenAIClient(
        [rate_err, _fake_response({"answer": "ok after retry", "score": 7})]
    )
    result, _ = generate_structured(
        model="gemini-3.5-flash-lite",
        prompt="retry prompt",
        schema=SampleSchema,
        settings=settings,
        client=succeeding_client,
        cache_dir=tmp_path / "c1",
        min_interval_seconds=0.0,
        max_retries=2,
        sleep_fn=sleep_calls.append,
    )
    assert result.answer == "ok after retry"
    assert sleep_calls == [4.0]

    failing_client = FakeGenAIClient([rate_err, rate_err])
    with pytest.raises(LLMRateLimitError):
        generate_structured(
            model="gemini-3.5-flash-lite",
            prompt="always 429",
            schema=SampleSchema,
            settings=settings,
            client=failing_client,
            cache_dir=tmp_path / "c2",
            min_interval_seconds=0.0,
            max_retries=1,
            sleep_fn=lambda _s: None,
        )


def test_generate_structured_rejects_missing_key_and_invalid_json(
    tmp_path: Path,
) -> None:
    """Missing API key and invalid JSON fail explicitly with typed exceptions."""
    no_key_settings = Settings(_env_file=None, data_dir=tmp_path, gemini_api_key="")
    with pytest.raises(LLMConfigurationError):
        generate_structured(
            model="gemini-3.8-flash",
            prompt="needs key",
            schema=SampleSchema,
            settings=no_key_settings,
            cache_dir=tmp_path / "c3",
        )

    settings = Settings(_env_file=None, data_dir=tmp_path, gemini_api_key="test-key")
    bad_json_client = FakeGenAIClient([_fake_response("{invalid json")])
    with pytest.raises(LLMResponseError):
        generate_structured(
            model="gemini-3.8-flash",
            prompt="bad json",
            schema=SampleSchema,
            settings=settings,
            client=bad_json_client,
            cache_dir=tmp_path / "c4",
            min_interval_seconds=0.0,
        )

    bad_req_err = errors.APIError(
        400,
        {"error": {"message": "Bad request", "status": "INVALID_ARGUMENT"}},
    )
    bad_req_client = FakeGenAIClient([bad_req_err])
    with pytest.raises(LLMError):
        generate_structured(
            model="gemini-3.8-flash",
            prompt="bad request",
            schema=SampleSchema,
            settings=settings,
            client=bad_req_client,
            cache_dir=tmp_path / "c5",
            min_interval_seconds=0.0,
        )
