"""Zero-API unit tests for Gemini REST payload, thoughtSignature echo, busy retry, and RPD stop."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from research_agent.config import recommended_call_interval
from research_agent.llm_client import GeminiClient, QuotaExhaustedError


class _DummyResponse:
    def __init__(self, status_code: int, json_data: dict[str, Any] | None = None, text: str = "", headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self._json_data = json_data or {}
        self.text = text
        self.headers = headers or {}

    def json(self) -> dict[str, Any]:
        return self._json_data


def test_rest_payload_preserves_thought_signature() -> None:
    raw_parts = [
        {"functionCall": {"name": "hybrid_search", "args": {"dense_query": "q"}}, "thoughtSignature": "sig_abc123"}
    ]
    payload = GeminiClient.build_rest_payload(
        system_prompt="sys",
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "raw_parts": raw_parts},
            {"role": "tool", "tool_name": "hybrid_search", "content": '{"documents_found": 1}'},
        ],
        tool_schemas=[{"name": "hybrid_search", "description": "search", "parameters": {"type": "object", "properties": {}}}],
    )
    model_parts = payload["contents"][1]["parts"]
    assert model_parts[0]["thoughtSignature"] == "sig_abc123"
    assert payload["contents"][2]["parts"][0]["functionResponse"]["name"] == "hybrid_search"


def test_busy_503_retries_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("research_agent.llm_client.time.sleep", lambda _s: None)
    mock_session = MagicMock()
    mock_session.post.side_effect = [
        _DummyResponse(503, text='{"error": {"message": "The model is currently overloaded"}}'),
        _DummyResponse(429, text='{"error": {"message": "Rate limit exceeded, try again"}}', headers={"Retry-After": "1"}),
        _DummyResponse(
            200,
            json_data={
                "candidates": [{"content": {"parts": [{"text": "Verified answer"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            },
        ),
    ]
    client = GeminiClient("test_key_123456", min_call_interval_sec=0.0, max_retries=4, session=mock_session)
    resp = client.generate(model="gemini-3.5-flash-lite", system_prompt="sys", messages=[{"role": "user", "content": "hi"}])
    assert resp.text == "Verified answer"
    assert resp.usage.total_tokens == 15
    assert client.calls_made == 3


def test_daily_quota_429_stops_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("research_agent.llm_client.time.sleep", lambda _s: None)
    mock_session = MagicMock()
    mock_session.post.return_value = _DummyResponse(
        429,
        text='{"error": {"message": "Quota exceeded for quota metric GenerateRequestsPerDay"}}',
    )
    client = GeminiClient("test_key_123456", min_call_interval_sec=0.0, max_retries=5, session=mock_session)
    with pytest.raises(QuotaExhaustedError):
        client.generate(model="gemini-3.8-flash", system_prompt="sys", messages=[{"role": "user", "content": "hi"}])
    assert client.calls_made == 1


def test_model_aware_pacing() -> None:
    assert recommended_call_interval("gemini-3.5-flash-lite", 4.5) == 4.5
    assert recommended_call_interval("gemini-3.8-flash", 4.5) >= 13.0
    assert recommended_call_interval("gemini-4-hydrogen", 4.5) >= 13.0


def test_tpm_per_minute_429_retries_instead_of_aborting(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("research_agent.llm_client.time.sleep", lambda s: sleeps.append(s))
    mock_session = MagicMock()
    tpm_body = (
        '{"error": {"code": 429, "message": "You exceeded your current quota... '
        'Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, '
        'limit: 250000, model: gemini-3.5-flash-lite (PerMinute). Please retry in 22.4s."}}'
    )
    mock_session.post.side_effect = [
        _DummyResponse(429, text=tpm_body),
        _DummyResponse(
            200,
            json_data={
                "candidates": [{"content": {"parts": [{"text": "Recovered after TPM wait"}]}}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 4, "totalTokenCount": 16},
            },
        ),
    ]
    client = GeminiClient("test_key_123456", min_call_interval_sec=0.0, max_retries=4, session=mock_session)
    resp = client.generate(model="gemini-3.5-flash-lite", system_prompt="sys", messages=[{"role": "user", "content": "hi"}])
    assert resp.text == "Recovered after TPM wait"
    assert client.calls_made == 2
    assert any(s >= 22.4 for s in sleeps)
