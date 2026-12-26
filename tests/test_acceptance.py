"""Acceptance tests covering key end-to-end scenarios from docs/specs/2026-12-15-iotabot-design.md."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from iotabot.batcher import Batcher
from iotabot.config import BatchConfig, load_config_from_dict
from iotabot.errors import AuthorizationError, ConfigError, ModelError
from iotabot.llm import LLMResponse, LLMUsage, ToolCallSpec
from iotabot.plugin_manager import PluginManager
from iotabot.plugins.telegram import TelegramChannel
from iotabot.runtime import Runtime
from iotabot.tools import RegisteredTool, ToolScope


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


class DummyTGAPI:
    def __init__(self, bot_id: int, username: str):
        self.bot_id = bot_id
        self.username = username
        self.sent: list[dict[str, Any]] = []
        self.deleted: list[tuple[int | str, int]] = []

    async def get_me(self):
        return {"id": self.bot_id, "username": self.username}

    async def get_updates(self, *, offset=None, timeout=25):
        return []

    async def send_message(self, *, chat_id, text, message_thread_id=None, reply_to_message_id=None, disable_notification=False):
        self.sent.append({"chat_id": chat_id, "text": text, "thread_id": message_thread_id})
        return {"message_id": len(self.sent) + 1}

    async def delete_message(self, *, chat_id, message_id):
        self.deleted.append((chat_id, message_id))
        return True

    async def get_chat_member(self, *, chat_id, user_id):
        if user_id == self.bot_id:
            return {"status": "administrator", "can_delete_messages": True}
        return {"status": "member"}

    async def aclose(self):
        pass


async def test_scenario_2_two_telegram_instances_isolated():
    """Two Telegram instances share one registered type but keep cursors, sessions, and permissions separate."""
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": {
            "tg_a": {"type": "telegram", "token": "tA", "include": ["channel.send_message"]},
            "tg_b": {"type": "telegram", "token": "tB", "include": []},
        },
    }
    cfg = load_config_from_dict(raw, env={})
    rt = Runtime(cfg, llm_client=ScriptedLLM(lambda rec: asyncio.sleep(0, result=LLMResponse(content="ok"))))
    await rt.start()
    try:
        pm = PluginManager(rt)
        pm.discover_and_register()
        assert "tg_a" in pm.channels and "tg_b" in pm.channels
        await pm.channels["tg_a"].runtime.state.set("update_offset", 10)
        await pm.channels["tg_b"].runtime.state.set("update_offset", 99)
        assert await pm.channels["tg_a"].runtime.state.get("update_offset") == 10
        assert await pm.channels["tg_b"].runtime.state.get("update_offset") == 99

        # Separate permissions
        assert ("tg_a", "send_message") in rt.registry.resolve_for_caller("tg_a")
        assert ("tg_b", "send_message") not in rt.registry.resolve_for_caller("tg_b")
    finally:
        await rt.stop()


async def test_scenario_4_max_wait_fires_even_when_debounce_resets():
    """Busy active group hits max_wait even if debounce keeps resetting, preserving order."""
    flushed: list[list[str]] = []

    async def on_flush(key, items):
        flushed.append(list(items))

    b: Batcher[str] = Batcher(BatchConfig(debounce=0.15, max_wait=0.2, max_messages=100), on_flush)
    b.add("g", "m1")
    await asyncio.sleep(0.08)
    b.add("g", "m2")  # resets debounce, must NOT reset max_wait
    await asyncio.sleep(0.08)
    b.add("g", "m3")  # resets debounce again
    await asyncio.sleep(0.1)  # max_wait (0.2s from m1) fires
    await b.wait_idle()
    assert flushed == [["m1", "m2", "m3"]]


async def test_scenario_8_review_disagreement_or_failure_never_deletes():
    """A deletion in scope where independent review disagrees or fails executes no deletion."""
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main", "fast_model": "p/fast"},
        "storage": {"path": ":memory:"},
        "channels": {
            "comm": {
                "type": "telegram",
                "token": "fake",
                "group_mode": "active",
                "auto_reply": False,
                "include": ["channel.delete_message"],
                "system_prompt": "Delete scams only.",
            }
        },
    }
    cfg = load_config_from_dict(raw, env={})
    fast_mode = {"fail": False}

    async def llm_handler(rec):
        if rec["model"] == "fast":
            if fast_mode["fail"]:
                raise RuntimeError("fast model timeout")
            return LLMResponse(content='{"delete": false, "reason": "ambiguous"}')
        if not any(m.get("role") == "tool" for m in rec["messages"]):
            return LLMResponse(
                tool_calls=[ToolCallSpec(id="d1", name="comm__delete_message", arguments_json='{"message_id": 55}')]
            )
        return LLMResponse(content="done")

    rt = Runtime(cfg, llm_client=ScriptedLLM(llm_handler))
    await rt.start()
    try:
        api = DummyTGAPI(100, "bot")
        ch = TelegramChannel(rt.channel_runtime("comm"), api_client=api)
        ch.bot_id = 100
        ch.bot_username = "bot"

        # Case 1: fast model disagrees
        await ch.handle_update(
            {
                "update_id": 1,
                "message": {
                    "message_id": 55,
                    "chat": {"id": -1, "type": "supergroup"},
                    "from": {"id": 222, "is_bot": False},
                    "text": "check my github repo",
                    "date": 100,
                },
            }
        )
        await ch._batcher.wait_idle()
        assert api.deleted == []

        # Case 2: fast model fails/errors -> still no deletion, no fallback to main model
        fast_mode["fail"] = True
        await ch.handle_update(
            {
                "update_id": 2,
                "message": {
                    "message_id": 55,
                    "chat": {"id": -1, "type": "supergroup"},
                    "from": {"id": 222, "is_bot": False},
                    "text": "another msg",
                    "date": 101,
                },
            }
        )
        await ch._batcher.wait_idle()
        assert api.deleted == []
    finally:
        await rt.stop()


async def test_scenario_9_exclusion_enforced_across_all_paths():
    """Excluding an MCP tool blocks direct, tool_list, semantic routing, tool_call, and runtime.call_tool."""
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": {
            "limited": {
                "type": "api",
                "api_keys": ["k"],
                "exclude": ["gh.secret_tool"],
            }
        },
    }
    cfg = load_config_from_dict(raw, env={})
    rt = Runtime(cfg, llm_client=ScriptedLLM(lambda rec: asyncio.sleep(0, result=LLMResponse(content="ok"))))
    await rt.start()
    try:
        rt.registry.register_source("gh", owner="mcp:gh")
        for tname in ("list_issues", "secret_tool"):
            rt.registry.register_tool(
                RegisteredTool(
                    source="gh",
                    name=tname,
                    description=f"Tool {tname}",
                    input_schema={"type": "object"},
                    handler=lambda a, c: asyncio.sleep(0, result="ok"),
                    scope=ToolScope.GLOBAL_MCP,
                    mode="dynamic",
                )
            )

        resolved = rt.registry.resolve_for_caller("limited")
        assert ("gh", "secret_tool") not in resolved
        _, _, dyn_map = rt.registry.build_model_tools(resolved)

        # tool_list & semantic routing cannot see secret_tool
        listed = await rt.registry.handle_tool_list(dynamic_map=dyn_map, arguments={"query": "secret"})
        assert all(t["name"] != "secret_tool" for t in listed["tools"])

        # runtime.call_tool rejects secret_tool
        with pytest.raises(AuthorizationError):
            await rt.call_tool("limited", server="gh", name="secret_tool", arguments={})
    finally:
        await rt.stop()


async def test_scenario_12_overflow_compaction_does_not_replay_completed_write():
    """Compaction / overflow retry after a completed write preserves the outcome without replaying the write."""
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": {"c": {"type": "api", "api_keys": ["k"]}},
    }
    cfg = load_config_from_dict(raw, env={})
    write_count = 0
    llm_step = {"n": 0}

    async def llm_handler(rec):
        llm_step["n"] += 1
        if llm_step["n"] == 1:
            return LLMResponse(
                tool_calls=[ToolCallSpec(id="w1", name="ops__write_record", arguments_json='{"val": 1}')]
            )
        if llm_step["n"] == 2:
            # Simulate explicit context overflow on the turn right after the write
            raise ModelError("maximum context length exceeded", status_code=400, context_overflow=True)
        return LLMResponse(content="Write already completed once.")

    rt = Runtime(cfg, llm_client=ScriptedLLM(llm_handler))
    await rt.start()
    try:
        rt.registry.register_source("ops", owner="test")

        async def do_write(args, ctx):
            nonlocal write_count
            write_count += 1
            return "written_id=42"

        rt.registry.register_tool(
            RegisteredTool(
                source="ops",
                name="write_record",
                description="Write once",
                input_schema={"type": "object", "properties": {"val": {"type": "integer"}}},
                handler=do_write,
                scope=ToolScope.GLOBAL_PLUGIN,
            )
        )
        res = await rt.complete("c", content="please write", session_id="s1")
        assert res.status == "completed"
        assert write_count == 1  # NEVER replayed
    finally:
        await rt.stop()


async def test_scenario_15_restart_restores_session_and_cursor(tmp_path: Path):
    """Service restart with SQLite restores unexpired session context and channel cursors."""
    db_path = str(tmp_path / "persist.db")
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": db_path},
        "channels": {"tg": {"type": "telegram", "token": "t"}},
    }
    cfg = load_config_from_dict(raw, env={})

    # First process run
    rt1 = Runtime(cfg, llm_client=ScriptedLLM(lambda rec: asyncio.sleep(0, result=LLMResponse(content="remembered"))))
    await rt1.start()
    await rt1.storage.channel_kv("tg").set("update_offset", 777)
    await rt1.complete("tg", content="my name is Alice", session_id="chat-1")
    await rt1.stop()

    # Second process run (simulated restart)
    seen_history: list[dict[str, Any]] = []

    async def llm2(rec):
        seen_history.extend(rec["messages"])
        return LLMResponse(content="Welcome back")

    rt2 = Runtime(cfg, llm_client=ScriptedLLM(llm2))
    await rt2.start()
    try:
        assert await rt2.storage.channel_kv("tg").get("update_offset") == 777
        await rt2.complete("tg", content="who am I?", session_id="chat-1")
        assert any("my name is Alice" in str(m.get("content", "")) for m in seen_history)
    finally:
        await rt2.stop()


async def test_scenario_17_auto_reply_false_max_iterations_sends_notice():
    """Direct interaction hitting max_iterations under auto_reply: false still sends concise programmatic notice."""
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main", "max_iterations": 1},
        "storage": {"path": ":memory:"},
        "channels": {
            "comm": {
                "type": "telegram",
                "token": "fake",
                "group_mode": "passive",
                "auto_reply": False,
                "include": ["demo.*"],
            }
        },
    }
    cfg = load_config_from_dict(raw, env={})

    async def llm_handler(rec):
        if rec["tools"]:
            return LLMResponse(tool_calls=[ToolCallSpec(id="c1", name="demo__ping", arguments_json="{}")])
        return LLMResponse(content="Final summary text suppressed")

    rt = Runtime(cfg, llm_client=ScriptedLLM(llm_handler))
    await rt.start()
    try:
        rt.registry.register_source("demo", owner="test")
        rt.registry.register_tool(
            RegisteredTool(
                source="demo",
                name="ping",
                description="ping",
                input_schema={"type": "object"},
                handler=lambda a, c: asyncio.sleep(0, result="pong"),
                scope=ToolScope.GLOBAL_PLUGIN,
            )
        )
        api = DummyTGAPI(100, "bot")
        ch = TelegramChannel(rt.channel_runtime("comm"), api_client=api)
        ch.bot_id = 100
        ch.bot_username = "bot"

        await ch.handle_update(
            {
                "update_id": 1,
                "message": {
                    "message_id": 1,
                    "chat": {"id": -1, "type": "supergroup"},
                    "from": {"id": 500, "is_bot": False},
                    "text": "@bot do work",
                    "date": 100,
                },
            }
        )
        assert len(api.sent) == 1
        assert "iteration limit" in api.sent[0]["text"].lower()
    finally:
        await rt.stop()


async def test_per_conversation_system_prompt_override_replaces_global_prompt():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": {"chat": {"type": "api", "api_keys": ["k"]}},
    }
    cfg = load_config_from_dict(raw, env={})
    llm = ScriptedLLM(lambda rec: asyncio.sleep(0, result=LLMResponse(content="ok")))
    rt = Runtime(cfg, llm_client=llm)
    await rt.start()
    try:
        await rt.complete("chat", content="hi", system_prompt="FAMILY OVERRIDE", system_prompt_append="APPENDED")
        first_system = next(m["content"] for m in llm.calls[-1]["messages"] if m["role"] == "system")
        assert "FAMILY OVERRIDE" in first_system and "APPENDED" in first_system
        assert "IotaBot" not in first_system

        await rt.complete("chat", content="hi", system_prompt_append="ONLY APPEND")
        first_system = next(m["content"] for m in llm.calls[-1]["messages"] if m["role"] == "system")
        assert "IotaBot" in first_system and "ONLY APPEND" in first_system
    finally:
        await rt.stop()
