import asyncio
import json
from typing import Any
import pytest
from starlette.testclient import TestClient

from iotabot.acp_bridge import ACPBridge
from iotabot.config import load_config_from_dict
from iotabot.http_server import build_asgi_app
from iotabot.llm import LLMResponse, LLMUsage, ToolCallSpec
from iotabot.plugin_manager import PluginManager
from iotabot.plugins.acp import ACPChannel, ACPConnectionSession
from iotabot.runtime import Runtime


class FakeLLM:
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
        rec = {"model": model, "messages": messages, "tools": tools}
        self.calls.append(rec)
        resp = await self.handler(rec)
        if stream and on_text_delta and resp.content:
            await on_text_delta(resp.content)
        return resp


async def test_acp_remote_bridge_strips_mcp_and_renegotiates_two_keys():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:", "context_mode": "current"},
        "channels": {
            "editor": {
                "type": "acp",
                "api_keys": ["acp-key-1", "acp-key-2"],
                "client_mcp": True,
                "client_mcp_mode": "direct",
                "client_fs": True,
                "client_terminal": True,
            }
        },
    }
    cfg = load_config_from_dict(raw, env={})

    step = {"n": 0}

    async def llm_handler(rec):
        step["n"] += 1
        if step["n"] == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCallSpec(id="c1", name="acp__read_file", arguments_json='{"path": "/proj/a.py"}')
                ]
            )
        # Second call returns the file content read from the client
        tool_msgs = [m for m in rec["messages"] if m.get("role") == "tool"]
        return LLMResponse(content=f"Read: {tool_msgs[-1]['content']}")

    rt = Runtime(cfg, llm_client=FakeLLM(llm_handler))
    await rt.start()
    try:
        pm = PluginManager(rt)
        pm.discover_and_register()
        ch: ACPChannel = pm.channels["editor"]

        # Test Bridge strips mcpServers before forwarding to remote server
        bridge = ACPBridge()
        forwarded_to_remote: list[dict[str, Any]] = []

        async def capture_remote(m):
            forwarded_to_remote.append(m)

        await bridge.process_editor_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": 1, "clientCapabilities": {"fs": {"readTextFile": True}}},
            },
            capture_remote,
        )
        assert forwarded_to_remote[-1]["params"]["_meta"]["iotabot_bridge_mcp"] is True

        await bridge.process_editor_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {
                    "cwd": "/proj",
                    "mcpServers": [{"name": "local_db", "command": "secret-cmd", "env": {"SECRET": "123"}}],
                },
            },
            capture_remote,
        )
        # mcpServers MUST NOT be sent to remote server
        assert "mcpServers" not in forwarded_to_remote[-1]["params"]

        # Test ACPConnectionSession #1 with fs.readTextFile capability
        out_msgs_1: list[dict[str, Any]] = []

        async def send_1(m):
            out_msgs_1.append(m)
            # Simulate editor handling fs/read_text_file
            if m.get("method") == "fs/read_text_file":
                asyncio.create_task(
                    conn1.handle_message(
                        {"jsonrpc": "2.0", "id": m["id"], "result": {"content": "print('hello')"}}
                    )
                )

        conn1 = ACPConnectionSession(ch, send_1, is_remote=True)
        await conn1.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": 1,
                    "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": False}, "terminal": False},
                },
            }
        )
        init_res = out_msgs_1[-1]["result"]
        # storage.context_mode == 'current' MUST NOT advertise loadSession
        assert init_res["agentCapabilities"]["loadSession"] is False

        await conn1.handle_message({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {}})
        sid = out_msgs_1[-1]["result"]["sessionId"]

        # Prompt triggers acp__read_file executed on client
        await conn1.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "read file"}]},
            }
        )
        await asyncio.sleep(0.05)
        prompt_res = [m for m in out_msgs_1 if m.get("id") == 3][0]
        assert prompt_res["result"]["stopReason"] == "end_turn"
        updates = [m["params"]["update"] for m in out_msgs_1 if m.get("method") == "session/update"]
        assert any(u.get("sessionUpdate") == "agent_message_chunk" and "print('hello')" in u["content"]["text"] for u in updates)
        await conn1.close()

        # Connection #2 (same ACP instance, e.g. second key) resumes session with different capabilities
        out_msgs_2: list[dict[str, Any]] = []
        conn2 = ACPConnectionSession(ch, lambda m: asyncio.sleep(0, result=out_msgs_2.append(m)), is_remote=True)
        await conn2.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "initialize",
                "params": {"protocolVersion": 1, "clientCapabilities": {"fs": {"readTextFile": False}}},
            }
        )
        await conn2.handle_message(
            {"jsonrpc": "2.0", "id": 11, "method": "session/resume", "params": {"sessionId": sid}}
        )
        assert out_msgs_2[-1]["result"]["sessionId"] == sid
        # Renegotiated: read_file is no longer registered because conn2 didn't advertise fs.readTextFile
        resolved = rt.registry.resolve_for_caller("editor", session_id=sid)
        assert ("acp", "read_file") not in resolved
        await conn2.close()
    finally:
        await rt.stop()


def test_acp_websocket_auth_rejects_invalid_key():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": {
            "editor": {"type": "acp", "api_keys": ["valid-key-1", "valid-key-2"]},
        },
    }
    cfg = load_config_from_dict(raw, env={})
    rt = Runtime(cfg)
    asyncio.run(rt.start())
    try:
        pm = PluginManager(rt)
        pm.discover_and_register()
        app = build_asgi_app(pm)
        client = TestClient(app)

        # Invalid key closes handshake before reaching runtime
        with pytest.raises(Exception):
            with client.websocket_connect("/acp", headers={"Authorization": "Bearer wrong-key"}) as ws:
                ws.receive_text()

        # Both keys on the same instance succeed
        for k in ("valid-key-1", "valid-key-2"):
            with client.websocket_connect("/acp", headers={"Authorization": f"Bearer {k}"}) as ws:
                ws.send_text(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
                reply = json.loads(ws.receive_text())
                assert reply["id"] == 1
                assert reply["result"]["agentInfo"]["name"] == "iotabot"
    finally:
        asyncio.run(rt.stop())
