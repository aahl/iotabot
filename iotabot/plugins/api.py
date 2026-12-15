"""Built-in OpenAI-compatible HTTP API channel plugin."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse

from iotabot.plugin_manager import PluginContext
from iotabot.runtime import ChannelRuntime

_UNSUPPORTED_PARAMS = frozenset(
    {
        "tools",
        "tool_choice",
        "functions",
        "function_call",
        "response_format",
        "parallel_tool_calls",
    }
)


def _openai_error(message: str, *, status_code: int = 400, err_type: str = "invalid_request_error", code: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": None,
                "code": code,
            }
        },
    )


class APIChannel:
    """One configured type: api channel instance."""

    def __init__(self, runtime: ChannelRuntime, registry_map: dict[str, "APIChannel"]) -> None:
        self.runtime = runtime
        self.name = runtime.channel_name
        self.model_name = str(runtime.settings.get("model_name") or "iotabot")
        self.api_keys = list(runtime.config.api_keys or []) if runtime.config else []
        for k in self.api_keys:
            registry_map[k] = self


def register(plugin: PluginContext) -> None:
    """Register the 'api' channel type and OpenAI-compatible HTTP endpoints once."""
    key_to_channel: dict[str, APIChannel] = {}

    def _factory(ch_rt: ChannelRuntime) -> APIChannel:
        return APIChannel(ch_rt, key_to_channel)

    plugin.channel("api", _factory)

    def _authenticate(request: Request) -> APIChannel | None:
        auth = request.headers.get("authorization") or ""
        if not auth.lower().startswith("bearer "):
            return None
        token = auth[7:].strip()
        if not token:
            return None
        return key_to_channel.get(token)

    async def get_models(request: Request) -> JSONResponse:
        ch = _authenticate(request)
        if ch is None:
            return _openai_error("Invalid or missing API key.", status_code=401, err_type="authentication_error")
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": ch.model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "iotabot",
                    }
                ],
            }
        )

    async def chat_completions(request: Request):
        ch = _authenticate(request)
        if ch is None:
            return _openai_error("Invalid or missing API key.", status_code=401, err_type="authentication_error")

        try:
            body = await request.json()
        except Exception:
            return _openai_error("Request body must be valid JSON.", status_code=400)

        if not isinstance(body, dict):
            return _openai_error("Request body must be a JSON object.", status_code=400)

        # Reject unsupported parameters explicitly
        for param in _UNSUPPORTED_PARAMS:
            if param in body and body[param] is not None:
                return _openai_error(
                    f"Parameter '{param}' is not supported by IotaBot API.",
                    status_code=400,
                    code="unsupported_parameter",
                )

        req_model = body.get("model")
        if req_model != ch.model_name:
            return _openai_error(
                f"Unknown model '{req_model}'. Expected '{ch.model_name}'.",
                status_code=400,
                code="model_not_found",
            )

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error("'messages' must be a non-empty list.", status_code=400)

        # Normalize client messages; client system messages are kept as context, not overriding operational rules
        normalized: list[dict[str, Any]] = []
        for idx, m in enumerate(messages):
            if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
                return _openai_error(
                    f"Invalid message at index {idx}: role must be system, user, or assistant.",
                    status_code=400,
                )
            content = m.get("content", "")
            if isinstance(content, list):
                # Flatten OpenAI multi-part text content
                parts = [
                    str(p.get("text", ""))
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                content = "\n".join(parts)
            role = m["role"]
            if role == "system":
                normalized.append(
                    {"role": "user", "content": f"[Client request context]\n{content}"}
                )
            else:
                normalized.append({"role": role, "content": str(content)})

        stream = bool(body.get("stream", False))
        temperature = body.get("temperature")
        if temperature is not None:
            try:
                temperature = float(temperature)
            except (TypeError, ValueError):
                return _openai_error("'temperature' must be a number.", status_code=400)

        max_tokens = body.get("max_tokens")
        if max_tokens is not None:
            try:
                max_tokens = int(max_tokens)
                if max_tokens <= 0:
                    raise ValueError()
            except (TypeError, ValueError):
                return _openai_error("'max_tokens' must be a positive integer.", status_code=400)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        cancel_event = asyncio.Event()

        if not stream:
            res = await ch.runtime.complete(
                messages=normalized,
                session_id=None,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
                cancel_event=cancel_event,
            )
            if res.status == "error":
                return _openai_error(res.error or "Model execution failed.", status_code=500, err_type="server_error")
            if res.status == "cancelled":
                return _openai_error("Request was cancelled.", status_code=499, err_type="cancelled")
            return JSONResponse(
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": ch.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": res.text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": res.usage.get("prompt_tokens", 0),
                        "completion_tokens": res.usage.get("completion_tokens", 0),
                        "total_tokens": res.usage.get("total_tokens", 0),
                    },
                }
            )

        async def _sse_generator() -> AsyncIterator[str]:
            sent_role = False
            try:
                async for ev in ch.runtime.chat(
                    messages=normalized,
                    session_id=None,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    cancel_event=cancel_event,
                ):
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    etype = ev.get("type")
                    if etype == "text_delta":
                        delta: dict[str, Any] = {"content": ev.get("text", "")}
                        if not sent_role:
                            delta["role"] = "assistant"
                            sent_role = True
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": ch.model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    elif etype == "completed":
                        if not sent_role and ev.get("text"):
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": ch.model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "content": ev["text"]},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        final_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": ch.model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                    elif etype in ("error", "cancelled"):
                        err_chunk = {
                            "error": {
                                "message": ev.get("error") or ev.get("reason") or "Interrupted",
                                "type": "server_error" if etype == "error" else "cancelled",
                            }
                        }
                        yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                cancel_event.set()
                raise

        return StreamingResponse(_sse_generator(), media_type="text/event-stream")

    plugin.http_route("/v1/models", get_models, methods=["GET"])
    plugin.http_route("/v1/chat/completions", chat_completions, methods=["POST"])
