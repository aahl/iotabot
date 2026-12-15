import httpx
import pytest

from iotabot.config import ContextConfig, ModelLimitConfig, ProviderConfig
from iotabot.context import (
    apply_keep_tool_turns,
    compact_context,
    compute_input_budget,
    truncate_tool_result,
)
from iotabot.errors import ContextLimitError, ModelError
from iotabot.llm import OpenAICompatibleClient


def test_truncate_tool_result():
    text = "HEAD_" + ("x" * 20000) + "_TAIL"
    truncated = truncate_tool_result(text, max_tokens=200)
    assert "HEAD_" in truncated
    assert "_TAIL" in truncated
    assert "TRUNCATED" in truncated
    assert "pagination" in truncated


def test_keep_tool_turns():
    msgs = [
        {"role": "user", "content": "q1", "_turn": 1},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}}],
            "_turn": 1,
        },
        {"role": "tool", "tool_call_id": "c1", "content": "r1", "_turn": 1},
        {"role": "assistant", "content": "a1", "_turn": 1},
        {"role": "user", "content": "q2", "_turn": 2},
        {"role": "assistant", "content": "a2", "_turn": 2},
        {"role": "user", "content": "q3", "_turn": 3},
        {"role": "assistant", "content": "a3", "_turn": 3},
    ]
    kept = apply_keep_tool_turns(msgs, keep_tool_turns=2)
    # Turn 1 tool group pruned, user/assistant messages remain
    assert all(m.get("role") != "tool" for m in kept)
    assert len(kept) == 6


async def test_compaction_steps_and_direct_hint():
    ctx_cfg = ContextConfig(max_tokens=1500, compact_threshold=0.8, compact_target=0.5)
    budget = compute_input_budget(ModelLimitConfig(context_window=8000, max_output_tokens=1000), ctx_cfg)

    msgs = []
    for turn in range(1, 7):
        msgs.append({"role": "user", "content": f"Turn {turn}: " + ("word " * 120), "_turn": turn})
        msgs.append({"role": "assistant", "content": f"Ans {turn}: " + ("reply " * 120), "_turn": turn})

    async def fake_summarizer(sys_prompt: str, user_text: str) -> str:
        return "Concise merged summary of earlier turns."

    res = await compact_context(
        system_messages=[{"role": "system", "content": "sys"}],
        summary="",
        messages=msgs,
        tools=None,
        budget=budget,
        context_cfg=ctx_cfg,
        summarize_fn=fake_summarizer,
    )
    assert res.did_compact is True
    assert "history_summary" in res.steps_applied
    assert "Concise merged summary" in res.summary
    assert res.tokens_after < res.tokens_before

    # Direct mode huge tools should fail with Dynamic hint
    huge_tools = [{"type": "function", "function": {"name": f"t_{i}", "description": "x" * 300}} for i in range(40)]
    with pytest.raises(ContextLimitError, match="Dynamic mode"):
        await compact_context(
            system_messages=[{"role": "system", "content": "sys"}],
            summary="",
            messages=[{"role": "user", "content": "hi", "_turn": 1, "_active": True}],
            tools=huge_tools,
            budget=budget,
            context_cfg=ctx_cfg,
            summarize_fn=fake_summarizer,
            is_direct_mode=True,
        )


async def test_llm_client_retries_503_and_stops_on_401():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="busy", headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatibleClient(http_client=http)
        prov = ProviderConfig(base_url="https://api.test/v1", api_key="k", max_retries=2)
        retries = []

        async def on_retry(attempt, delay, reason):
            retries.append(attempt)

        resp = await client.complete(
            provider=prov,
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            on_retry=on_retry,
        )
        assert resp.content == "hello"
        assert resp.usage.reliable is True
        assert retries == [1]

    # 401 should never retry
    calls_401 = 0

    def handler_401(request: httpx.Request) -> httpx.Response:
        nonlocal calls_401
        calls_401 += 1
        return httpx.Response(401, text="invalid key")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_401)) as http:
        client = OpenAICompatibleClient(http_client=http)
        prov = ProviderConfig(base_url="https://api.test/v1", api_key="bad", max_retries=3)
        with pytest.raises(ModelError) as exc_info:
            await client.complete(provider=prov, model="m", messages=[{"role": "user", "content": "hi"}])
        assert exc_info.value.status_code == 401
        assert calls_401 == 1
