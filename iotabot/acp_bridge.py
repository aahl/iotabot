"""Local ACP Bridge forwarding stdio JSON-RPC to a remote WS /acp endpoint.

Keeps client-supplied MCP connection settings strictly local and proxies
them over private _iotabot/mcp/* extensions negotiated with the remote server.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from typing import Any, Awaitable, Callable

import websockets

from iotabot.plugins.acp import _LocalClientMCP

logger = logging.getLogger(__name__)


class ACPBridge:
    """Bidirectional stdio <-> WebSocket ACP proxy with local client MCP management."""

    def __init__(self) -> None:
        self._pending_session_mcps: dict[str, list[dict[str, Any]]] = {}  # req_id -> raw mcpServers
        self._session_mcps: dict[str, _LocalClientMCP] = {}  # session_id -> local MCP manager
        self._session_tool_catalog: dict[str, list[dict[str, Any]]] = {}

    async def process_editor_message(
        self,
        msg: dict[str, Any],
        send_to_remote: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        """Transform outgoing editor->server messages, stripping client MCP configs."""
        method = msg.get("method")
        req_id = msg.get("id")

        if method == "initialize":
            cloned = dict(msg)
            params = dict(cloned.get("params") or {})
            meta = dict(params.get("_meta") or {})
            meta["iotabot_bridge_mcp"] = True
            params["_meta"] = meta
            cloned["params"] = params
            await send_to_remote(cloned)
            return

        if method in ("session/new", "session/resume", "session/load"):
            cloned = dict(msg)
            params = dict(cloned.get("params") or {})
            mcp_servers = params.pop("mcpServers", None)
            if isinstance(mcp_servers, list) and mcp_servers and req_id is not None:
                # Keep client MCP configs local; NEVER forward commands/env/credentials remotely
                self._pending_session_mcps[str(req_id)] = mcp_servers
                sid = params.get("sessionId")
                if sid:
                    await self._attach_local_mcp(str(sid), mcp_servers)
            cloned["params"] = params
            await send_to_remote(cloned)
            return

        if method == "session/close":
            sid = str((msg.get("params") or {}).get("sessionId") or "")
            if sid:
                await self._close_session_mcp(sid)

        await send_to_remote(msg)

    async def process_remote_message(
        self,
        msg: dict[str, Any],
        send_to_editor: Callable[[dict[str, Any]], Awaitable[None]],
        send_to_remote: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        """Handle private Bridge extensions from remote server and forward standard ACP to editor."""
        method = msg.get("method")
        req_id = msg.get("id")

        # Private extension requests from server -> Bridge (never forwarded to editor)
        if method == "_iotabot/mcp/list_tools":
            params = msg.get("params") or {}
            sid = str(params.get("sessionId") or "")
            # If session/new hasn't returned yet, attach any pending MCP servers now
            if sid not in self._session_mcps and self._pending_session_mcps:
                # Attach the earliest pending mcpServers list for this session
                first_key = next(iter(self._pending_session_mcps))
                servers = self._pending_session_mcps.pop(first_key)
                await self._attach_local_mcp(sid, servers)
            tools = self._session_tool_catalog.get(sid, [])
            await send_to_remote({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}})
            return

        if method == "_iotabot/mcp/call_tool":
            params = msg.get("params") or {}
            sid = str(params.get("sessionId") or "")
            srv = str(params.get("server") or "")
            tname = str(params.get("name") or "")
            args = params.get("arguments") or {}
            lm = self._session_mcps.get(sid)
            if lm is None:
                await send_to_remote(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32000, "message": f"No local client MCP for session '{sid}'"},
                    }
                )
                return
            try:
                res = await lm.call_tool(srv, tname, args)
                await send_to_remote({"jsonrpc": "2.0", "id": req_id, "result": res})
            except Exception as exc:
                await send_to_remote(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32000, "message": str(exc)},
                    }
                )
            return

        # Track sessionId from session/new response if mcpServers were pending
        if "method" not in msg and req_id is not None and str(req_id) in self._pending_session_mcps:
            servers = self._pending_session_mcps.pop(str(req_id))
            result = msg.get("result") or {}
            sid = result.get("sessionId")
            if sid:
                await self._attach_local_mcp(str(sid), servers)

        # Forward standard ACP message untouched to editor
        await send_to_editor(msg)

    async def _attach_local_mcp(self, session_id: str, servers: list[dict[str, Any]]) -> None:
        await self._close_session_mcp(session_id)
        lm = _LocalClientMCP()
        discovered = await lm.connect_servers(servers)
        self._session_mcps[session_id] = lm
        self._session_tool_catalog[session_id] = [
            {
                "server": srv_name,
                "name": tool.name,
                "description": tool.description or "",
                "inputSchema": (
                    getattr(tool, "input_schema", None)
                    or getattr(tool, "inputSchema", None)
                    or {"type": "object", "properties": {}}
                ),
            }
            for srv_name, tool in discovered
        ]

    async def _close_session_mcp(self, session_id: str) -> None:
        lm = self._session_mcps.pop(session_id, None)
        self._session_tool_catalog.pop(session_id, None)
        if lm is not None:
            await lm.close_all()

    async def close(self) -> None:
        for sid in list(self._session_mcps.keys()):
            await self._close_session_mcp(sid)


async def run_acp_bridge(url: str, *, api_key: str | None = None) -> None:
    """Connect local stdio to remote WS /acp using IOTABOT_ACP_KEY."""
    key = api_key if api_key is not None else os.environ.get("IOTABOT_ACP_KEY", "")
    if not key:
        raise RuntimeError("IOTABOT_ACP_KEY environment variable is required for remote ACP Bridge")

    headers = {"Authorization": f"Bearer {key}"}
    bridge = ACPBridge()
    write_lock = asyncio.Lock()

    async def _send_editor(msg: dict[str, Any]) -> None:
        line = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        async with write_lock:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()

    async with websockets.connect(url, additional_headers=headers) as ws:
        ws_lock = asyncio.Lock()

        async def _send_remote(msg: dict[str, Any]) -> None:
            payload = json.dumps(msg, ensure_ascii=False)
            async with ws_lock:
                await ws.send(payload)

        async def _stdio_to_ws() -> None:
            loop = asyncio.get_running_loop()
            while True:
                raw_line = await loop.run_in_executor(None, sys.stdin.readline)
                if not raw_line:
                    break
                text = raw_line.strip()
                if not text:
                    continue
                await bridge.process_editor_message(json.loads(text), _send_remote)

        async def _ws_to_stdio() -> None:
            async for raw_text in ws:
                if not isinstance(raw_text, str) or not raw_text.strip():
                    continue
                await bridge.process_remote_message(json.loads(raw_text), _send_editor, _send_remote)

        t1 = asyncio.create_task(_stdio_to_ws())
        t2 = asyncio.create_task(_ws_to_stdio())
        try:
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for d in done:
                if d.exception():
                    raise d.exception()  # type: ignore[misc]
        finally:
            await bridge.close()
