import asyncio
import pytest

from iotabot.config import load_config_from_dict
from iotabot.errors import ConfigError, ToolError
from iotabot.mcp_client import _ManagedMCPConnection
from iotabot.tools import (
    RegisteredTool,
    ToolCallContext,
    ToolRegistry,
    ToolScope,
)


def _make_cfg():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/m", "tool_timeout": "5s"},
        "channels": {
            "api_a": {
                "type": "api",
                "api_keys": ["k1"],
                "include": ["gh.*"],
                "exclude": ["gh.delete_*"],
                "extra_tools": ["tg.send_message", "tg.delete_message"],
                "tools": {
                    "tg.send_message": {
                        "description_append": "Always double check.",
                        "defaults": {"chat_id": "${TG_CHAT_ID}"},
                    }
                },
            },
            "tg": {
                "type": "telegram",
                "include": ["channel.send_message", "channel.delete_message"],
            },
            "tg_wild": {
                "type": "telegram",
                "include": ["channel.*"],
            },
        },
    }
    return load_config_from_dict(raw, env={"TG_CHAT_ID": "-100999"})


async def test_authorization_order_defaults_and_sanitization():
    cfg = _make_cfg()
    reg = ToolRegistry(cfg)
    reg.register_source("gh", owner="mcp:gh", description="GitHub MCP")
    reg.register_source("tg", owner="ch:tg", description="Telegram")
    reg.register_source("tg_wild", owner="ch:tg_wild", description="Telegram Wild")

    received = {}

    async def ok_handler(args, ctx):
        received.update(args)
        return "ok"

    reg.register_tool(
        RegisteredTool(
            source="gh",
            name="list_issues",
            description="List issues",
            input_schema={"type": "object", "properties": {"state": {"type": "string"}}},
            handler=ok_handler,
            scope=ToolScope.GLOBAL_MCP,
            mode="dynamic",
        )
    )
    reg.register_tool(
        RegisteredTool(
            source="gh",
            name="delete_repo",
            description="Delete repo",
            input_schema={"type": "object"},
            handler=ok_handler,
            scope=ToolScope.GLOBAL_MCP,
            mode="dynamic",
        )
    )
    reg.register_tool(
        RegisteredTool(
            source="tg",
            name="send_message",
            description="Send TG msg",
            input_schema={
                "type": "object",
                "properties": {"chat_id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["chat_id", "text"],
            },
            handler=ok_handler,
            scope=ToolScope.CHANNEL_OWN,
            owner_channel="tg",
            mode="direct",
        )
    )
    reg.register_tool(
        RegisteredTool(
            source="tg",
            name="delete_message",
            description="Moderation delete",
            input_schema={"type": "object", "properties": {"message_id": {"type": "integer"}}},
            handler=ok_handler,
            scope=ToolScope.CHANNEL_MODERATION,
            owner_channel="tg",
            can_share_extra=False,
            mode="direct",
        )
    )
    reg.register_tool(
        RegisteredTool(
            source="tg_wild",
            name="delete_message",
            description="Moderation delete",
            input_schema={"type": "object"},
            handler=ok_handler,
            scope=ToolScope.CHANNEL_MODERATION,
            owner_channel="tg_wild",
            can_share_extra=False,
            mode="direct",
        )
    )

    # api_a gets gh.list_issues (dynamic) and tg.send_message (extra_tools, direct),
    # NOT gh.delete_repo (excluded) and NOT tg.delete_message (moderation cannot be shared).
    resolved_a = reg.resolve_for_caller("api_a")
    assert set(resolved_a.keys()) == {("gh", "list_issues"), ("tg", "send_message")}

    # tg_wild has include: [channel.*] which MUST NOT enable moderation tools
    resolved_wild = reg.resolve_for_caller("tg_wild")
    assert ("tg_wild", "delete_message") not in resolved_wild

    # tg has exact include: [channel.delete_message] which enables moderation tool
    resolved_tg = reg.resolve_for_caller("tg")
    assert ("tg", "delete_message") in resolved_tg

    # Default coercion (string "-100999" -> int -100999), hidden from model required list, redacted in event args
    r_send = resolved_a[("tg", "send_message")]
    assert "chat_id" not in (r_send.model_schema.get("required") or [])
    assert "Always double check." in r_send.effective_description
    res, sanitized = await reg.execute_resolved(
        r_send, {"text": "hello"}, ToolCallContext(channel_name="api_a")
    )
    assert res == "ok"
    assert received == {"chat_id": -100999, "text": "hello"}
    assert "chat_id" not in sanitized  # env-injected default excluded from event args
    assert sanitized == {"text": "hello"}

    # Dynamic tool_list + keyword fallback when semantic router fails
    openai_tools, direct_map, dyn_map = reg.build_model_tools(resolved_a)
    tool_names = [t["function"]["name"] for t in openai_tools]
    assert "tg__send_message" in tool_names
    assert "tool_list" in tool_names and "tool_call" in tool_names

    async def failing_router(q, cands):
        raise RuntimeError("fast model down")

    listed = await reg.handle_tool_list(
        dynamic_map=dyn_map,
        arguments={"query": "issues", "include_schema": True},
        semantic_route_fn=failing_router,
    )
    assert len(listed["tools"]) == 1
    assert listed["tools"][0]["name"] == "list_issues"
    assert "inputSchema" in listed["tools"][0]


async def test_tool_timeout_marks_outcome_unknown():
    cfg = _make_cfg()
    reg = ToolRegistry(cfg)
    reg.register_source("slow", owner="p:slow")

    async def slow_handler(args, ctx):
        await asyncio.sleep(5.0)
        return "done"

    reg.register_tool(
        RegisteredTool(
            source="slow",
            name="op",
            description="Slow",
            input_schema={"type": "object"},
            handler=slow_handler,
            scope=ToolScope.GLOBAL_PLUGIN,
            tool_timeout=0.05,
        )
    )
    resolved = reg.resolve_for_caller("unrestricted")
    r_op = resolved[("slow", "op")]
    with pytest.raises(ToolError) as exc_info:
        await reg.execute_resolved(r_op, {}, ToolCallContext(channel_name="unrestricted"))
    assert exc_info.value.code == "timeout"
    assert exc_info.value.outcome_unknown is True


async def test_non_public_plugin_tools_require_include_and_conversation_filters_apply():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/m", "tool_timeout": "5s"},
        "channels": {
            "wechat": {"type": "api", "api_keys": ["k1"]},
            "strict": {"type": "api", "api_keys": ["k2"], "include": ["pub.*"]},
        },
    }
    cfg = load_config_from_dict(raw, env={})
    reg = ToolRegistry(cfg)
    reg.register_source("pub", owner="plugin:pub")
    reg.register_source("secret", owner="plugin:secret")

    async def handler(args, ctx):
        return "ok"

    reg.register_tool(RegisteredTool(
        source="pub", name="open", description="Public", input_schema={"type": "object"},
        handler=handler, scope=ToolScope.GLOBAL_PLUGIN, public=True,
    ))
    reg.register_tool(RegisteredTool(
        source="secret", name="hidden", description="Hidden", input_schema={"type": "object"},
        handler=handler, scope=ToolScope.GLOBAL_PLUGIN, public=False,
    ))

    # Non-public tool is not exposed by default.
    assert set(reg.resolve_for_caller("wechat")) == {("pub", "open")}

    # A conversation include enables it only for that conversation.
    family = {"channel": "wechat", "chat": "family", "tool_include": ["secret.*"]}
    assert set(reg.resolve_for_caller("wechat", interaction=family)) == {("pub", "open"), ("secret", "hidden")}
    other = {"channel": "wechat", "chat": "other"}
    assert set(reg.resolve_for_caller("wechat", interaction=other)) == {("pub", "open")}

    # Conversation exclude removes matching tools; exclude wins over include.
    excluded = {"channel": "wechat", "tool_include": ["secret.*"], "tool_exclude": ["pub.*"]}
    assert set(reg.resolve_for_caller("wechat", interaction=excluded)) == {("secret", "hidden")}

    # Channel include whitelist still gates everything: conversation include cannot bypass it.
    assert set(reg.resolve_for_caller("strict", interaction=family)) == {("pub", "open")}
    assert set(reg.resolve_for_caller("strict")) == {("pub", "open")}


async def test_per_tool_mode_override_global_and_channel():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/m"},
        "mcp": {
            "mode": "dynamic",
            "servers": {
                "gh": {
                    "transport": "http",
                    "url": "http://mcp.local",
                    "tools": {
                        "list_issues": {"mode": "direct"},
                    },
                }
            },
        },
        "channels": {
            "default_ch": {"type": "api", "api_keys": ["k1"]},
            "override_ch": {
                "type": "api",
                "api_keys": ["k2"],
                "tools": {
                    "gh.get_issue": {"mode": "direct"},
                    "gh.list_issues": {"mode": "dynamic"},
                },
            },
            "strict_ch": {
                "type": "api",
                "api_keys": ["k3"],
                "include": ["gh.list_issues"],
                "tools": {
                    # Must not grant access to an unauthorized tool
                    "gh.get_issue": {"mode": "direct"},
                },
            },
        },
    }
    cfg = load_config_from_dict(raw, env={})
    reg = ToolRegistry(cfg)
    reg.register_source("gh", owner="mcp:gh", description="GitHub MCP")

    class _FakeMCPTool:
        def __init__(self, name: str, description: str) -> None:
            self.name = name
            self.description = description
            self.inputSchema = {"type": "object", "properties": {}}

    class _FakeSession:
        async def list_tools(self):
            class _Resp:
                tools = [
                    _FakeMCPTool("list_issues", "List issues"),
                    _FakeMCPTool("get_issue", "Get issue"),
                ]

            return _Resp()

    conn = _ManagedMCPConnection("gh", cfg.mcp.servers["gh"], cfg, reg)
    await conn._discover_and_register_tools(_FakeSession())  # type: ignore[arg-type]

    # Global per-tool override: gh.list_issues is direct, gh.get_issue stays dynamic
    _, direct_def, dyn_def = reg.build_model_tools(reg.resolve_for_caller("default_ch"))
    assert set(direct_def.keys()) == {"gh__list_issues"}
    assert set(dyn_def.keys()) == {("gh", "get_issue")}

    # Channel per-tool override flips both directions for override_ch only
    _, direct_ov, dyn_ov = reg.build_model_tools(reg.resolve_for_caller("override_ch"))
    assert set(direct_ov.keys()) == {"gh__get_issue"}
    assert set(dyn_ov.keys()) == {("gh", "list_issues")}

    # Tool override never grants access to excluded/unincluded tools
    _, direct_st, dyn_st = reg.build_model_tools(reg.resolve_for_caller("strict_ch"))
    assert set(direct_st.keys()) == {"gh__list_issues"}
    assert dyn_st == {}

    # Invalid mode fails config validation
    bad_raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/m"},
        "mcp": {
            "servers": {
                "gh": {
                    "transport": "http",
                    "url": "http://mcp.local",
                    "tools": {"list_issues": {"mode": "invalid"}},
                }
            }
        },
    }
    with pytest.raises(ConfigError):
        load_config_from_dict(bad_raw, env={})
