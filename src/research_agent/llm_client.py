"""LLM client abstraction using Google AI Studio REST via requests, busy retry, and budget guards."""

from __future__ import annotations

import json
import random
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import requests


class QuotaExhaustedError(RuntimeError):
    """Raised immediately when an API key exhausts its daily RPD or project quota."""


class BudgetExceededError(RuntimeError):
    """Raised when the run reaches the configured --max-calls ceiling."""


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    candidates_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)
    raw_model_parts: list[dict[str, Any]] = field(default_factory=list)


class LLMClient(Protocol):
    """Protocol implemented by GeminiClient and MockLLMClient."""

    calls_made: int

    def generate(
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


def _is_daily_quota_error(status_code: int, body_text: str) -> bool:
    """Return True ONLY for true daily RPD exhaustion or zero-quota tiers, NOT 250K TPM / RPM 429s."""
    msg = (body_text or "").lower()
    if status_code not in (429, 403) and "quota" not in msg:
        return False
    if "limit: 0" in msg:
        return True
    # Explicit per-minute limits (RPM or 250K TPM) are transient and recoverable after sleeping
    if any(m in msg for m in ("perminute", "per_minute", "tokensperminute", "requestsperminute")):
        return False
    daily_markers = (
        "perday",
        "per_day",
        "requestsperday",
        "generate_requests_per_day",
    )
    return any(m in msg for m in daily_markers)


def _extract_retry_delay_sec(body_text: str, headers: Any) -> float | None:
    """Extract Retry-After header or Google JSON 'Please retry in X.Xs' / retryDelay."""
    import re

    retry_after = headers.get("Retry-After") if headers else None
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            pass
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)\s*s", body_text or "", re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body_text or "", re.IGNORECASE)
    if m2:
        return float(m2.group(1))
    return None


def _is_transient_busy_error(status_code: int, body_text: str) -> bool:
    if status_code in (500, 502, 503, 504):
        return True
    if status_code == 429 and not _is_daily_quota_error(status_code, body_text):
        return True
    msg = (body_text or "").lower()
    return any(k in msg for k in ("overloaded", "unavailable", "high demand", "try again", "rate limit"))


class GeminiClient:
    """Google AI Studio REST client via requests (Windows-proxy safe) with busy-retry & budget caps."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        *,
        min_call_interval_sec: float = 4.5,
        max_calls: int | None = None,
        max_retries: int = 6,
        timeout_sec: float = 90.0,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key or "your_google_ai_studio_key" in api_key:
            raise ValueError("Missing valid GEMINI_API_KEY in .env.")
        self._api_key = api_key
        self._min_interval = max(0.0, float(min_call_interval_sec))
        self._max_calls = max_calls
        self._max_retries = max_retries
        self._timeout_sec = timeout_sec
        self._session = session or requests.Session()
        self._lock = threading.Lock()
        self._last_call_ts = 0.0
        self.calls_made = 0

    def _wait_for_pacing_and_budget(self) -> None:
        with self._lock:
            if self._max_calls is not None and self.calls_made >= self._max_calls:
                raise BudgetExceededError(f"Reached --max-calls limit ({self._max_calls}).")
            if self._min_interval > 0 and self._last_call_ts > 0:
                elapsed = time.monotonic() - self._last_call_ts
                if elapsed < self._min_interval:
                    time.sleep(self._min_interval - elapsed)
            self._last_call_ts = time.monotonic()
            self.calls_made += 1

    @staticmethod
    def build_rest_payload(
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Serialize conversation into official v1beta REST JSON preserving raw_parts / thoughtSignature."""
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.get("content", "")}]})
            elif role == "assistant":
                raw_parts = msg.get("raw_parts")
                if raw_parts:
                    contents.append({"role": "model", "parts": raw_parts})
                else:
                    parts: list[dict[str, Any]] = []
                    if msg.get("content"):
                        parts.append({"text": msg["content"]})
                    for tc in msg.get("tool_calls", []):
                        parts.append(
                            {
                                "functionCall": {
                                    "name": tc["name"],
                                    "args": tc.get("arguments", {}),
                                }
                            }
                        )
                    if parts:
                        contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                tool_name = msg.get("tool_name", "tool")
                try:
                    parsed = json.loads(msg.get("content", ""))
                    payload = parsed if isinstance(parsed, dict) else {"result": parsed}
                except Exception:
                    payload = {"result": msg.get("content", "")}
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": tool_name,
                                    "response": payload,
                                }
                            }
                        ],
                    }
                )

        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if tool_schemas:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": s["name"],
                            "description": s.get("description", ""),
                            "parameters": s.get("parameters", {"type": "object", "properties": {}}),
                        }
                        for s in tool_schemas
                    ]
                }
            ]
        return body

    def generate(
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        clean_model = model.removeprefix("models/")
        url = f"{self.BASE_URL}/{clean_model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload = self.build_rest_payload(
            system_prompt=system_prompt,
            messages=messages,
            tool_schemas=tool_schemas,
            temperature=temperature,
        )

        last_err = ""
        for attempt in range(self._max_retries + 1):
            self._wait_for_pacing_and_budget()
            try:
                resp = self._session.post(url, headers=headers, json=payload, timeout=self._timeout_sec)
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self._max_retries:
                    delay = min(60.0, 5.0 * (2**attempt)) + random.uniform(0.5, 2.5)
                    print(f"[RETRY {attempt + 1}/{self._max_retries}] Network error ({type(exc).__name__}), sleeping {delay:.1f}s...")
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Gemini network request failed after retries: {last_err}") from exc

            if resp.status_code == 200:
                return self._parse_rest_response(resp.json())

            body_text = resp.text
            last_err = f"HTTP {resp.status_code}: {body_text[:900]}"
            if _is_daily_quota_error(resp.status_code, body_text):
                raise QuotaExhaustedError(f"Gemini daily/project quota exhausted ({clean_model}): {body_text[:900]}")

            if _is_transient_busy_error(resp.status_code, body_text) and attempt < self._max_retries:
                parsed_delay = _extract_retry_delay_sec(body_text, resp.headers)
                if parsed_delay is not None:
                    delay = min(75.0, max(2.0, parsed_delay)) + random.uniform(1.0, 2.5)
                else:
                    delay = min(65.0, 6.0 * (2**attempt)) + random.uniform(0.5, 2.5)
                print(f"[RETRY {attempt + 1}/{self._max_retries}] HTTP {resp.status_code} busy/TPM/RPM on {clean_model}, sleeping {delay:.1f}s...")
                time.sleep(delay)
                continue

            raise RuntimeError(f"Gemini REST error ({clean_model}): {last_err}")

        raise RuntimeError(f"Gemini call failed after {self._max_retries} retries: {last_err}")

    @staticmethod
    def _parse_rest_response(data: dict[str, Any]) -> LLMResponse:
        text_chunks: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        raw_parts: list[dict[str, Any]] = []

        candidates = data.get("candidates") or []
        if candidates:
            content = candidates[0].get("content") or {}
            raw_parts = list(content.get("parts") or [])
            for part in raw_parts:
                if part.get("text"):
                    text_chunks.append(part["text"])
                fc = part.get("functionCall")
                if isinstance(fc, dict) and fc.get("name"):
                    tool_calls.append(
                        ToolCallRequest(
                            id=f"call_{uuid.uuid4().hex[:10]}",
                            name=str(fc["name"]),
                            arguments=dict(fc.get("args") or {}),
                        )
                    )

        um = data.get("usageMetadata") or {}
        usage = LLMUsage(
            prompt_tokens=int(um.get("promptTokenCount", 0) or 0),
            candidates_tokens=int(um.get("candidatesTokenCount", 0) or 0),
            thoughts_tokens=int(um.get("thoughtsTokenCount", 0) or 0),
            total_tokens=int(um.get("totalTokenCount", 0) or 0),
        )
        return LLMResponse(
            text="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            usage=usage,
            raw_model_parts=raw_parts,
        )


class MockLLMClient:
    """Deterministic zero-cost LLM client for unit and E0-E5 integration tests."""

    def __init__(self, handler: Callable[[str, list[dict[str, Any]], list[dict[str, Any]] | None], LLMResponse]) -> None:
        self._handler = handler
        self.calls_made = 0
        self.call_log: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls_made += 1
        self.call_log.append(
            {
                "model": model,
                "system_prompt": system_prompt,
                "messages": messages,
                "tool_names": [t["name"] for t in (tool_schemas or [])],
            }
        )
        return self._handler(system_prompt, messages, tool_schemas)
