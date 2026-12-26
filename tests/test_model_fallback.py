"""Main model failure falls back to fast model, then retries main after cooldown."""

from __future__ import annotations

import time
from typing import Any

from iotabot.config import load_config_from_dict
from iotabot.errors import ModelError
from iotabot.llm import LLMResponse
from iotabot.runtime import Runtime


class ScriptedLLM:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        provider,
        model,
        messages,
        tools=None,
        temperature=None,
        max_tokens=None,
        stream=False,
        on_text_delta=None,
        on_retry=None,
        cancel_event=None,
    ) -> LLMResponse:
        rec = {"model": model, "messages": list(messages), "tools": tools}
        self.calls.append(rec)
        resp = await self.handler(rec)
        if stream and on_text_delta and resp.content:
            await on_text_delta(resp.content)
        return resp


def _config():
    return load_config_from_dict(
        {
            "providers": {"p": {"base_url": "http://x"}},
            "agent": {"model": "p/main", "fast_model": "p/fast"},
            "storage": {"path": ":memory:"},
            "channels": {"c": {"type": "api", "api_keys": ["k"]}},
        },
        env={},
    )


async def test_main_failure_falls_back_to_fast_and_retries_after_ten_minutes():
    state = {"main_fail": True}

    async def handler(rec):
        if rec["model"] == "main" and state["main_fail"]:
            raise ModelError("upstream down", retryable=True)
        return LLMResponse(content=f"reply:{rec['model']}")

    llm = ScriptedLLM(handler)
    rt = Runtime(_config(), llm_client=llm)
    await rt.start()
    try:
        res = await rt.complete("c", content="one", session_id="s1")
        assert res.status == "completed" and res.text == "reply:fast"
        assert [c["model"] for c in llm.calls] == ["main", "fast"]
        assert rt._main_fallback_active("p/main")

        # Within the cooldown window, main is not tried at all.
        llm.calls.clear()
        res = await rt.complete("c", content="two", session_id="s2")
        assert res.status == "completed" and res.text == "reply:fast"
        assert [c["model"] for c in llm.calls] == ["fast"]

        # After ten minutes, main is attempted again; success clears fallback.
        llm.calls.clear()
        state["main_fail"] = False
        rt._main_fallback_until["p/main"] = time.monotonic() - 1
        res = await rt.complete("c", content="three", session_id="s3")
        assert res.status == "completed" and res.text == "reply:main"
        assert [c["model"] for c in llm.calls] == ["main"]
        assert "p/main" not in rt._main_fallback_until

        # If main still fails after the cooldown, fall back again and restart the window.
        llm.calls.clear()
        state["main_fail"] = True
        rt._main_fallback_until["p/main"] = time.monotonic() - 1
        res = await rt.complete("c", content="four", session_id="s4")
        assert res.status == "completed" and res.text == "reply:fast"
        assert [c["model"] for c in llm.calls] == ["main", "fast"]
        assert rt._main_fallback_active("p/main")
    finally:
        await rt.stop()


async def test_partial_stream_failure_does_not_fallback():
    async def handler(rec):
        if rec["model"] == "main":
            raise ModelError(
                "Stream interrupted after partial output: timeout",
                retryable=False,
                partial_output=True,
            )
        return LLMResponse(content="fast reply")

    llm = ScriptedLLM(handler)
    rt = Runtime(_config(), llm_client=llm)
    await rt.start()
    try:
        res = await rt.complete("c", content="hi", session_id="s1")
        assert res.status == "error"
        assert [c["model"] for c in llm.calls] == ["main"]
        assert "p/main" not in rt._main_fallback_until
    finally:
        await rt.stop()
