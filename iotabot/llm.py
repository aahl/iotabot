"""OpenAI-compatible async LLM client with single-layer retry and streaming."""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol

import httpx

from iotabot.config import ProviderConfig
from iotabot.errors import ModelError


@dataclass
class ToolCallSpec:
    """One complete tool call requested by the model."""

    id: str
    name: str
    arguments_json: str

    def parse_arguments(self) -> dict[str, Any]:
        if not self.arguments_json.strip():
            return {}
        parsed = json.loads(self.arguments_json)
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object")
        return parsed


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reliable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "reliable": self.reliable,
        }


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCallSpec] = field(default_factory=list)
    finish_reason: str | None = None
    usage: LLMUsage = field(default_factory=LLMUsage)
    streamed_any_text: bool = False


class LLMClientProtocol(Protocol):
    async def complete(
        self,
        *,
        provider: ProviderConfig,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_retry: Callable[[int, float, str], Awaitable[None]] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> LLMResponse: ...


def _is_context_overflow_error(status_code: int | None, body: str) -> bool:
    if status_code not in (400, 413, 422):
        return False
    lower = body.lower()
    markers = (
        "context_length_exceeded",
        "maximum context length",
        "context window",
        "too many tokens",
        "prompt is too long",
        "exceeds the context",
    )
    return any(m in lower for m in markers)


def _is_retryable_status(status_code: int) -> bool:
    return status_code in (408, 429, 500, 502, 503, 504)


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw)
        return max(0.0, val)
    except ValueError:
        return None


def _compute_backoff(attempt: int, retry_after: float | None) -> float:
    if retry_after is not None:
        return min(retry_after, 60.0)
    base = min(0.5 * (2**attempt), 30.0)
    return base + random.uniform(0.0, 0.25 * base)


class OpenAICompatibleClient:
    """Async OpenAI-compatible HTTP client with single-layer retry and SSE streaming."""

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=None)
        return self._owned_client

    async def aclose(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    async def complete(
        self,
        *,
        provider: ProviderConfig,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        on_retry: Callable[[int, float, str], Awaitable[None]] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> LLMResponse:
        url = provider.base_url.rstrip("/") + "/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json", **provider.headers}
        if provider.api_key:
            headers.setdefault("Authorization", f"Bearer {provider.api_key}")

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        max_attempts = 1 + max(0, provider.max_retries)
        last_error: ModelError | None = None

        for attempt in range(max_attempts):
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError()

            streamed_any = False
            try:
                if stream:
                    return await self._do_stream(
                        url=url,
                        headers=headers,
                        payload=payload,
                        timeout=provider.timeout,
                        on_text_delta=on_text_delta,
                        cancel_event=cancel_event,
                    )
                return await self._do_non_stream(
                    url=url,
                    headers=headers,
                    payload=payload,
                    timeout=provider.timeout,
                )
            except _StreamInterruptedError as exc:
                # Never retry once content has already been streamed to the channel
                raise ModelError(
                    f"Stream interrupted after partial output: {exc}",
                    retryable=False,
                    partial_output=True,
                ) from exc
            except ModelError as exc:
                last_error = exc
                if not exc.retryable or streamed_any or attempt + 1 >= max_attempts:
                    raise
                delay = _compute_backoff(attempt, exc.retry_after)
                if on_retry is not None:
                    await on_retry(attempt + 1, delay, str(exc))
                await asyncio.sleep(delay)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = ModelError(f"Transport error: {exc}", retryable=True)
                if attempt + 1 >= max_attempts:
                    raise last_error from exc
                delay = _compute_backoff(attempt, None)
                if on_retry is not None:
                    await on_retry(attempt + 1, delay, str(exc))
                await asyncio.sleep(delay)

        raise last_error or ModelError("Model request failed")

    async def _do_non_stream(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> LLMResponse:
        client = self._get_client()
        resp = await client.post(url, headers=headers, json=payload, timeout=timeout or None)
        if resp.status_code >= 400:
            body = resp.text
            raise ModelError(
                f"Upstream HTTP {resp.status_code}: {body[:500]}",
                status_code=resp.status_code,
                retryable=_is_retryable_status(resp.status_code),
                context_overflow=_is_context_overflow_error(resp.status_code, body),
                retry_after=_parse_retry_after(resp.headers),
            )
        data = resp.json()
        return _parse_completion_json(data)

    async def _do_stream(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
        on_text_delta: Callable[[str], Awaitable[None]] | None,
        cancel_event: asyncio.Event | None,
    ) -> LLMResponse:
        client = self._get_client()
        content_parts: list[str] = []
        tc_builders: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage = LLMUsage()
        streamed_any = False

        try:
            async with client.stream(
                "POST", url, headers=headers, json=payload, timeout=timeout or None
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise ModelError(
                        f"Upstream HTTP {resp.status_code}: {body[:500]}",
                        status_code=resp.status_code,
                        retryable=_is_retryable_status(resp.status_code),
                        context_overflow=_is_context_overflow_error(resp.status_code, body),
                        retry_after=_parse_retry_after(resp.headers),
                    )

                async for line in resp.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError()
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[len("data:") :].strip()
                    if raw == "[DONE]":
                        break
                    chunk = json.loads(raw)
                    if chunk.get("usage"):
                        u = chunk["usage"]
                        usage = LLMUsage(
                            prompt_tokens=int(u.get("prompt_tokens") or 0),
                            completion_tokens=int(u.get("completion_tokens") or 0),
                            total_tokens=int(u.get("total_tokens") or 0),
                            reliable=True,
                        )
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    text = delta.get("content")
                    if text:
                        content_parts.append(text)
                        streamed_any = True
                        if on_text_delta is not None:
                            await on_text_delta(text)
                    for tc_delta in delta.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        entry = tc_builders.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc_delta.get("id"):
                            entry["id"] = tc_delta["id"]
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["arguments"] += fn["arguments"]
        except asyncio.CancelledError:
            raise
        except ModelError:
            if streamed_any:
                raise _StreamInterruptedError("upstream error mid-stream")
            raise
        except (httpx.TimeoutException, httpx.TransportError, json.JSONDecodeError) as exc:
            if streamed_any:
                raise _StreamInterruptedError(str(exc)) from exc
            raise

        # Only accept complete tool calls with valid JSON arguments
        tool_calls: list[ToolCallSpec] = []
        for idx in sorted(tc_builders.keys()):
            entry = tc_builders[idx]
            if not entry["id"] or not entry["name"]:
                raise _StreamInterruptedError("incomplete tool call received from stream")
            args_str = entry["arguments"] or "{}"
            try:
                json.loads(args_str)
            except json.JSONDecodeError as exc:
                raise _StreamInterruptedError(f"incomplete tool call JSON: {exc}") from exc
            tool_calls.append(ToolCallSpec(id=entry["id"], name=entry["name"], arguments_json=args_str))

        return LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            streamed_any_text=streamed_any,
        )


class _StreamInterruptedError(Exception):
    pass


def _parse_completion_json(data: dict[str, Any]) -> LLMResponse:
    choices = data.get("choices") or []
    if not choices:
        raise ModelError("Upstream returned no choices", retryable=False)
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    finish_reason = choice.get("finish_reason")
    tool_calls: list[ToolCallSpec] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        tool_calls.append(
            ToolCallSpec(
                id=str(tc.get("id") or ""),
                name=str(fn.get("name") or ""),
                arguments_json=str(fn.get("arguments") or "{}"),
            )
        )
    u = data.get("usage") or {}
    usage = LLMUsage(
        prompt_tokens=int(u.get("prompt_tokens") or 0),
        completion_tokens=int(u.get("completion_tokens") or 0),
        total_tokens=int(u.get("total_tokens") or 0),
        reliable=bool(u and (u.get("prompt_tokens") or u.get("total_tokens"))),
    )
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        usage=usage,
    )
