import asyncio
import json
from pathlib import Path
import pytest

from iotabot.batcher import Batcher
from iotabot.config import BatchConfig, load_config_from_dict
from iotabot.errors import ConfigError
from iotabot.llm import LLMResponse, LLMUsage, ToolCallSpec
from iotabot.plugin_manager import PluginManager
from iotabot.runtime import Runtime
from iotabot.tools import RegisteredTool, ToolScope


class ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]):
        self._responses = list(responses)
        self.calls: list[dict] = []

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
        self.calls.append({"model": model, "messages": list(messages), "tools": tools})
        resp = self._responses.pop(0)
        if stream and on_text_delta and resp.content:
            await on_text_delta(resp.content)
        return resp


async def test_batcher_debounce_max_wait_and_explicit_flush():
    flushed: list[tuple[str, list[str]]] = []

    async def on_flush(key, items):
        flushed.append((key, list(items)))

    b: Batcher[str] = Batcher(BatchConfig(debounce=0.2, max_wait=0.5, max_messages=3), on_flush)
    b.add("proj_a", "e1")
    b.add("proj_b", "b1")
    # Explicit flush for proj_a must not flush proj_b
    b.flush("proj_a", "critical")
    await asyncio.sleep(0.02)
    assert flushed == [("proj_a", ["e1", "critical"])]
    assert b.pending_count("proj_b") == 1

    # max_messages triggers immediately
    b.add("proj_b", "b2")
    b.add("proj_b", "b3")
    await asyncio.sleep(0.02)
    assert flushed[-1] == ("proj_b", ["b1", "b2", "b3"])
    await b.wait_idle()


async def test_runtime_tool_timeout_order_and_max_iterations():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main", "max_iterations": 1, "tool_timeout": "5s"},
        "storage": {"path": ":memory:"},
        "channels": {"c": {"type": "api", "api_keys": ["k"]}},
    }
    cfg = load_config_from_dict(raw, env={})
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCallSpec(id="t1", name="demo__slow", arguments_json="{}"),
                    ToolCallSpec(id="t2", name="demo__fast", arguments_json="{}"),
                ],
                usage=LLMUsage(10, 5, 15, True),
            ),
            # Iteration limit reached -> final call without tools
            LLMResponse(content="Summary: fast succeeded, slow timed out.", usage=LLMUsage(20, 10, 30, True)),
        ]
    )
    rt = Runtime(cfg, llm_client=llm)
    await rt.start()
    try:
        rt.registry.register_source("demo", owner="test")

        async def slow_h(args, ctx):
            await asyncio.sleep(2.0)
            return "late"

        async def fast_h(args, ctx):
            return "fast_ok"

        rt.registry.register_tool(
            RegisteredTool(
                source="demo",
                name="slow",
                description="slow",
                input_schema={"type": "object"},
                handler=slow_h,
                scope=ToolScope.GLOBAL_PLUGIN,
                tool_timeout=0.05,
            )
        )
        rt.registry.register_tool(
            RegisteredTool(
                source="demo",
                name="fast",
                description="fast",
                input_schema={"type": "object"},
                handler=fast_h,
                scope=ToolScope.GLOBAL_PLUGIN,
            )
        )

        res = await rt.complete("c", content="run both", session_id="s1")
        assert res.status == "completed"
        assert res.hit_max_iterations is True
        assert res.iterations == 1
        # Second model call must have no tools and tool results in original request order (t1 then t2)
        second_call = llm.calls[1]
        assert second_call["tools"] is None
        tool_msgs = [m for m in second_call["messages"] if m.get("role") == "tool"]
        assert [m["tool_call_id"] for m in tool_msgs] == ["t1", "t2"]
        t1_body = json.loads(tool_msgs[0]["content"])
        assert t1_body["error"] == "timeout"
        assert t1_body["outcome_unknown"] is True
        assert tool_msgs[1]["content"] == "fast_ok"
    finally:
        await rt.stop()


async def test_plugin_discovery_skip_disabled_and_rollback(tmp_path: Path):
    ext_dir = tmp_path / "plugins"
    ext_dir.mkdir()

    # 1. Good unconfigured tool-only plugin
    (ext_dir / "good_tool.py").write_text(
        """
def register(plugin):
    async def ping(args, ctx):
        return "pong"
    plugin.tool("ping", ping, description="Ping tool")
""",
        encoding="utf-8",
    )

    # 2. Disabled plugin that would raise on import if ever imported
    (ext_dir / "disabled_plug.py").write_text(
        "raise RuntimeError('MUST NEVER BE IMPORTED')\n",
        encoding="utf-8",
    )

    # 3. Broken external plugin that registers a tool then fails partway through
    (ext_dir / "broken_plug.py").write_text(
        """
def register(plugin):
    async def noop(args, ctx):
        return "no"
    plugin.tool("partial", noop, description="Partial")
    raise RuntimeError("boom partway")
""",
        encoding="utf-8",
    )

    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "plugins": {"disabled_plug": {"enabled": False}},
    }
    cfg = load_config_from_dict(raw, base_dir=tmp_path, env={})
    rt = Runtime(cfg)
    await rt.start()
    try:
        pm = PluginManager(rt, builtin_dir=tmp_path / "no_builtins", external_dir=ext_dir)
        pm.discover_and_register()
        assert "good_tool" in pm.loaded_plugins
        assert "disabled_plug" not in pm.loaded_plugins
        assert "disabled_plug" not in pm.failed_plugins
        assert "broken_plug" in pm.failed_plugins

        # good_tool.ping is available; broken_plug.partial was rolled back
        resolved = rt.registry.resolve_for_caller("any_caller")
        assert ("good_tool", "ping") in resolved
        assert ("broken_plug", "partial") not in resolved
    finally:
        await rt.stop()


async def test_plugin_manager_uses_iotabot_plugins_dir_env(tmp_path: Path, monkeypatch):
    custom_dir = tmp_path / "custom_plugins"
    custom_dir.mkdir()
    (custom_dir / "env_plug.py").write_text(
        """
def register(plugin):
    async def hi(args, ctx):
        return "hi"
    plugin.tool("hi", hi, description="Hi")
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("IOTABOT_PLUGINS_DIR", str(custom_dir))
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
    }
    cfg = load_config_from_dict(raw, base_dir=tmp_path, env={})
    rt = Runtime(cfg)
    await rt.start()
    try:
        pm = PluginManager(rt, builtin_dir=tmp_path / "no_builtins")
        assert pm.external_dir == custom_dir.resolve()
        pm.discover_and_register()
        assert "env_plug" in pm.loaded_plugins
    finally:
        await rt.stop()

