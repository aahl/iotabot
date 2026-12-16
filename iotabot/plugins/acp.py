"""Built-in Agent Client Protocol (ACP) channel plugin for standalone stdio and remote WS."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from starlette.websockets import WebSocket, WebSocketDisconnect

from iotabot import __version__
from iotabot.errors import ToolError
from iotabot.plugin_manager import PluginContext
from iotabot.runtime import ChannelRuntime
from iotabot.tools import RegisteredTool, ToolCallContext, ToolScope

logger = logging.getLogger(__name__)

SendJsonRpcFn = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class ClientCapabilities:
    fs_read: bool = False
    fs_write: bool = False
    terminal: bool = False
    bridge_mcp: bool = False


class _LocalClientMCP:
    """Manages client-supplied MCP connections in standalone stdio mode."""

    def __init__(self) -> None:
        self._stacks: dict[str, AsyncExitStack] = {}
        self._sessions: dict[str, ClientSession] = {}

    async def connect_servers(self, servers: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        discovered: list[tuple[str, Any]] = []
        for idx, srv in enumerate(servers):
            name = str(srv.get("name") or f"client_mcp_{idx}")
            stack = AsyncExitStack()
            try:
                if srv.get("command"):
                    params = StdioServerParameters(
                        command=str(srv["command"]),
                        args=[str(a) for a in (srv.get("args") or [])],
                        env={str(k): str(v) for k, v in (srv.get("env") or {}).items()} if srv.get("env") else None,
                    )
                    streams = await stack.enter_async_context(stdio_client(params))
                elif srv.get("url"):
                    headers = {str(k): str(v) for k, v in (srv.get("headers") or {}).items()}
                    http_client = create_mcp_http_client(headers=headers)
                    await stack.enter_async_context(http_client)
                    streams = await stack.enter_async_context(
                        streamable_http_client(str(srv["url"]), http_client=http_client)
                    )
                else:
                    await stack.aclose()
                    continue

                session = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
                await session.initialize()
                listed = await session.list_tools()
                self._stacks[name] = stack
                self._sessions[name] = session
                for tool in getattr(listed, "tools", None) or []:
                    discovered.append((name, tool))
            except Exception as exc:
                logger.warning("Standalone client MCP '%s' failed to connect: %s", name, exc)
                await stack.aclose()
        return discovered

    async def call_tool(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> str:
        session = self._sessions.get(server_name)
        if session is None:
            raise ToolError(f"Client MCP '{server_name}' is not connected", code="tool_unavailable")
        res = await session.call_tool(tool_name, arguments=arguments)
        parts = [getattr(c, "text", str(c)) for c in (getattr(res, "content", None) or [])]
        text = "\n".join(parts)
        is_err = getattr(res, "is_error", None)
        if is_err is None:
            is_err = getattr(res, "isError", False)
        if is_err:
            raise ToolError(text or f"Client MCP tool '{tool_name}' failed", code="execution_error")
        return text

    async def close_all(self) -> None:
        for stack in list(self._stacks.values()):
            try:
                await stack.aclose()
            except Exception:
                pass
        self._stacks.clear()
        self._sessions.clear()


class ACPConnectionSession:
    """Handles one bidirectional ACP JSON-RPC connection (stdio or WebSocket)."""

    def __init__(
        self,
        channel: "ACPChannel",
        send_fn: SendJsonRpcFn,
        *,
        is_remote: bool,
    ) -> None:
        self.channel = channel
        self.runtime = channel.runtime
        self._send = send_fn
        self._is_remote = is_remote

        self.capabilities = ClientCapabilities()
        self._pending_client_calls: dict[str, asyncio.Future[Any]] = {}
        self._active_sessions: set[str] = set()
        self._local_mcps: dict[str, _LocalClientMCP] = {}
        self._prompt_tasks: dict[str, asyncio.Task[None]] = {}

    async def handle_message(self, msg: dict[str, Any]) -> None:
        """Dispatch an incoming JSON-RPC request, response, or notification."""
        # 1. Response to a reverse request sent by agent to client/bridge
        if "method" not in msg and "id" in msg:
            req_id = str(msg["id"])
            fut = self._pending_client_calls.pop(req_id, None)
            if fut is not None and not fut.done():
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    fut.set_exception(
                        ToolError(
                            str(err.get("message") if isinstance(err, dict) else err),
                            code="execution_error",
                        )
                    )
                else:
                    fut.set_result(msg.get("result"))
            return

        method = str(msg.get("method") or "")
        params = msg.get("params") or {}
        req_id = msg.get("id")

        # Notification (no id)
        if req_id is None:
            if method == "session/cancel":
                sid = str(params.get("sessionId") or "")
                if sid:
                    await self.runtime.cancel(sid)
            return

        # Request expecting a JSON-RPC response
        try:
            if method == "initialize":
                result = await self._handle_initialize(params)
            elif method == "session/new":
                result = await self._handle_session_new(params)
            elif method == "session/resume":
                result = await self._handle_session_resume(params)
            elif method == "session/load":
                result = await self._handle_session_load(params)
            elif method == "session/prompt":
                # Run prompt concurrently so session/cancel and reverse tool calls can flow
                task = asyncio.create_task(self._handle_session_prompt_request(req_id, params))
                sid = str(params.get("sessionId") or "")
                if sid:
                    self._prompt_tasks[sid] = task
                return
            elif method == "session/close":
                result = await self._handle_session_close(params)
            elif method == "session/cancel":
                sid = str(params.get("sessionId") or "")
                if sid:
                    await self.runtime.cancel(sid)
                result = {}
            else:
                await self._send_error(req_id, -32601, f"Method not found: {method}")
                return
            await self._send({"jsonrpc": "2.0", "id": req_id, "result": result})
        except Exception as exc:
            logger.exception("ACP method '%s' failed: %s", method, exc)
            await self._send_error(req_id, -32000, str(exc))

    async def _send_error(self, req_id: Any, code: int, message: str) -> None:
        await self._send({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})

    async def _call_client(self, method: str, params: dict[str, Any], timeout: float = 60.0) -> Any:
        req_id = f"agent-{uuid.uuid4().hex[:12]}"
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending_client_calls[req_id] = fut
        await self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        try:
            if timeout and timeout > 0:
                return await asyncio.wait_for(fut, timeout=timeout)
            return await fut
        finally:
            self._pending_client_calls.pop(req_id, None)

    async def _handle_initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        cc = params.get("clientCapabilities") or {}
        fs_cap = cc.get("fs") or {}
        meta = params.get("_meta") or {}
        self.capabilities = ClientCapabilities(
            fs_read=bool(fs_cap.get("readTextFile", False)),
            fs_write=bool(fs_cap.get("writeTextFile", False)),
            terminal=bool(cc.get("terminal", False)),
            bridge_mcp=bool(meta.get("iotabot_bridge_mcp", False)),
        )

        # Only advertise loadSession when storage.context_mode == 'full'
        can_load = self.runtime.storage.context_mode == "full"
        return {
            "protocolVersion": params.get("protocolVersion", 1),
            "agentInfo": {"name": "iotabot", "version": __version__},
            "agentCapabilities": {
                "loadSession": can_load,
                "sessionCapabilities": {"resume": {}},
                "promptCapabilities": {"embeddedContext": True},
            },
        }

    async def _handle_session_new(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = f"acp-{uuid.uuid4().hex[:12]}"
        self._active_sessions.add(session_id)
        # Persist initial empty session record so resume can locate it later
        rec = await self.runtime.storage.load_session(self.channel.name, session_id)
        await self.runtime.storage.save_session(rec)
        await self._setup_session_client_tools(session_id, params)
        return {"sessionId": session_id}

    async def _handle_session_resume(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = str(params.get("sessionId") or "")
        if not session_id:
            raise ValueError("sessionId is required for session/resume")
        exists = await self.runtime.storage.session_exists(self.channel.name, session_id)
        if not exists:
            raise ValueError(f"Session '{session_id}' not found in channel '{self.channel.name}'")
        self._active_sessions.add(session_id)
        # Always renegotiate and re-register client tools on the current connection
        await self._setup_session_client_tools(session_id, params)
        return {"sessionId": session_id}

    async def _handle_session_load(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.runtime.storage.context_mode != "full":
            raise ValueError("session/load is unavailable when storage.context_mode is 'current'")
        session_id = str(params.get("sessionId") or "")
        if not session_id:
            raise ValueError("sessionId is required for session/load")
        entries, is_complete = await self.runtime.storage.get_archive(self.channel.name, session_id)
        if not is_complete:
            raise ValueError(
                f"Cannot replay session '{session_id}': complete archive is unavailable or partially expired"
            )
        self._active_sessions.add(session_id)
        await self._setup_session_client_tools(session_id, params)
        for entry in entries:
            role = entry.get("role")
            content = str(entry.get("content") or "")
            if role == "user":
                await self._send_session_update(
                    session_id,
                    {"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": content}},
                )
            elif role == "assistant" and content:
                await self._send_session_update(
                    session_id,
                    {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": content}},
                )
        return {"sessionId": session_id}

    async def _handle_session_close(self, params: dict[str, Any]) -> dict[str, Any]:
        session_id = str(params.get("sessionId") or "")
        if session_id:
            await self._cleanup_session(session_id)
        return {}

    async def _handle_session_prompt_request(self, req_id: Any, params: dict[str, Any]) -> None:
        session_id = str(params.get("sessionId") or "")
        if not session_id:
            await self._send_error(req_id, -32602, "sessionId is required")
            return
        prompt_blocks = params.get("prompt") or []
        text_parts: list[str] = []
        if isinstance(prompt_blocks, str):
            text_parts.append(prompt_blocks)
        elif isinstance(prompt_blocks, list):
            for blk in prompt_blocks:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    text_parts.append(str(blk.get("text", "")))
                elif isinstance(blk, str):
                    text_parts.append(blk)
        user_text = "\n".join(text_parts)

        stop_reason = "end_turn"
        try:
            async for ev in self.runtime.chat(
                content=user_text,
                session_id=session_id,
                stream=True,
            ):
                etype = ev.get("type")
                if etype == "text_delta":
                    await self._send_session_update(
                        session_id,
                        {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": ev.get("text", "")},
                        },
                    )
                elif etype == "tool_started":
                    await self._send_session_update(
                        session_id,
                        {
                            "sessionUpdate": "tool_call",
                            "toolCallId": ev.get("tool_call_id"),
                            "title": f"{ev.get('source')}.{ev.get('name')}",
                            "status": "in_progress",
                        },
                    )
                elif etype == "tool_finished":
                    await self._send_session_update(
                        session_id,
                        {
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": ev.get("tool_call_id"),
                            "status": "completed" if ev.get("success") else "failed",
                        },
                    )
                elif etype == "cancelled":
                    stop_reason = "cancelled"
                elif etype == "error":
                    await self._send_error(req_id, -32000, str(ev.get("error") or "Agent error"))
                    return
            await self._send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": stop_reason}})
        except asyncio.CancelledError:
            await self._send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
        except Exception as exc:
            await self._send_error(req_id, -32000, str(exc))
        finally:
            self._prompt_tasks.pop(session_id, None)

    async def _send_session_update(self, session_id: str, update: dict[str, Any]) -> None:
        await self._send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {"sessionId": session_id, "update": update},
            }
        )

    async def _setup_session_client_tools(self, session_id: str, params: dict[str, Any]) -> None:
        """Register session-scoped client native tools and client MCP tools."""
        # Always drop any stale handles for this session before re-registering
        self.runtime.registry.remove_acp_session_tools(self.channel.name, session_id)
        old_mcp = self._local_mcps.pop(session_id, None)
        if old_mcp is not None:
            await old_mcp.close_all()

        # 1. Native client filesystem adapters (only when config enabled AND client advertised)
        if self.channel.client_fs and self.capabilities.fs_read:
            async def _read_file(args: dict[str, Any], ctx: ToolCallContext) -> str:
                req: dict[str, Any] = {"sessionId": session_id, "path": str(args["path"])}
                if args.get("line") is not None:
                    req["line"] = int(args["line"])
                if args.get("limit") is not None:
                    req["limit"] = int(args["limit"])
                res = await self._call_client("fs/read_text_file", req)
                return str((res or {}).get("content", ""))

            self.runtime.registry.register_tool(
                RegisteredTool(
                    source="acp",
                    name="read_file",
                    description="Read a text file from the ACP client workspace.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "line": {"type": "integer"},
                            "limit": {"type": "integer"},
                        },
                        "required": ["path"],
                    },
                    handler=_read_file,
                    scope=ToolScope.ACP_SESSION,
                    owner_channel=self.channel.name,
                    owner_session=session_id,
                    can_share_extra=False,
                    mode="direct",
                )
            )

        if self.channel.client_fs and self.capabilities.fs_write:
            async def _write_file(args: dict[str, Any], ctx: ToolCallContext) -> str:
                await self._call_client(
                    "fs/write_text_file",
                    {
                        "sessionId": session_id,
                        "path": str(args["path"]),
                        "content": str(args["content"]),
                    },
                )
                return "ok"

            self.runtime.registry.register_tool(
                RegisteredTool(
                    source="acp",
                    name="write_file",
                    description="Write a text file in the ACP client workspace.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                    },
                    handler=_write_file,
                    scope=ToolScope.ACP_SESSION,
                    owner_channel=self.channel.name,
                    owner_session=session_id,
                    can_share_extra=False,
                    mode="direct",
                )
            )

        # 2. Native client terminal adapter
        if self.channel.client_terminal and self.capabilities.terminal:
            async def _run_command(args: dict[str, Any], ctx: ToolCallContext) -> dict[str, Any]:
                cmd = str(args["command"])
                cmd_args = [str(a) for a in (args.get("args") or [])]
                create_params: dict[str, Any] = {
                    "sessionId": session_id,
                    "command": cmd,
                    "args": cmd_args,
                }
                if args.get("cwd"):
                    create_params["cwd"] = str(args["cwd"])
                created = await self._call_client("terminal/create", create_params)
                term_id = str((created or {}).get("terminalId") or "")
                if not term_id:
                    raise ToolError("ACP client returned no terminalId", code="execution_error")

                timeout_s = float(args.get("timeout", 30.0))
                try:
                    exit_info = await self._call_client(
                        "terminal/wait_for_exit",
                        {"sessionId": session_id, "terminalId": term_id},
                        timeout=timeout_s,
                    )
                    output_info = await self._call_client(
                        "terminal/output",
                        {"sessionId": session_id, "terminalId": term_id},
                    )
                    return {
                        "exitCode": (exit_info or {}).get("exitCode"),
                        "output": (output_info or {}).get("output", ""),
                    }
                except asyncio.TimeoutError as exc:
                    try:
                        await self._call_client(
                            "terminal/kill",
                            {"sessionId": session_id, "terminalId": term_id},
                            timeout=5.0,
                        )
                    except Exception:
                        pass
                    raise ToolError(
                        f"Client terminal command timed out after {timeout_s}s",
                        code="timeout",
                        outcome_unknown=True,
                    ) from exc
                finally:
                    try:
                        await self._call_client(
                            "terminal/release",
                            {"sessionId": session_id, "terminalId": term_id},
                            timeout=5.0,
                        )
                    except Exception:
                        pass

            self.runtime.registry.register_tool(
                RegisteredTool(
                    source="acp",
                    name="run_command",
                    description="Run a shell command in the ACP client terminal.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "args": {"type": "array", "items": {"type": "string"}},
                            "cwd": {"type": "string"},
                            "timeout": {"type": "number"},
                        },
                        "required": ["command"],
                    },
                    handler=_run_command,
                    scope=ToolScope.ACP_SESSION,
                    owner_channel=self.channel.name,
                    owner_session=session_id,
                    can_share_extra=False,
                    mode="direct",
                )
            )

        # 3. Client-supplied MCP tools
        if not self.channel.client_mcp:
            return

        mcp_mode = self.channel.client_mcp_mode
        if self._is_remote:
            # Remote mode: NEVER execute client MCP startup commands on server!
            # Only discover and call via Bridge private extensions.
            if self.capabilities.bridge_mcp:
                try:
                    listed = await self._call_client(
                        "_iotabot/mcp/list_tools",
                        {"sessionId": session_id},
                        timeout=30.0,
                    )
                except Exception as exc:
                    logger.warning("Bridge client MCP list_tools failed for %s: %s", session_id, exc)
                    return
                for item in (listed or {}).get("tools") or []:
                    srv = str(item.get("server") or "client_mcp")
                    tname = str(item.get("name") or "")
                    if not tname:
                        continue

                    async def _bridge_call(
                        args: dict[str, Any],
                        ctx: ToolCallContext,
                        _srv: str = srv,
                        _tname: str = tname,
                    ) -> Any:
                        return await self._call_client(
                            "_iotabot/mcp/call_tool",
                            {
                                "sessionId": session_id,
                                "server": _srv,
                                "name": _tname,
                                "arguments": args,
                            },
                        )

                    self.runtime.registry.register_tool(
                        RegisteredTool(
                            source=srv,
                            name=tname,
                            description=str(item.get("description") or ""),
                            input_schema=item.get("inputSchema") or {"type": "object", "properties": {}},
                            handler=_bridge_call,
                            scope=ToolScope.ACP_SESSION,
                            owner_channel=self.channel.name,
                            owner_session=session_id,
                            can_share_extra=False,
                            mode=mcp_mode,
                        )
                    )
        else:
            # Standalone local stdio mode: connect locally to client-provided mcpServers
            mcp_servers = params.get("mcpServers") or []
            if isinstance(mcp_servers, list) and mcp_servers:
                local_mcp = _LocalClientMCP()
                discovered = await local_mcp.connect_servers(mcp_servers)
                self._local_mcps[session_id] = local_mcp
                for srv_name, mcp_tool in discovered:
                    tname = mcp_tool.name

                    async def _local_call(
                        args: dict[str, Any],
                        ctx: ToolCallContext,
                        _srv: str = srv_name,
                        _tname: str = tname,
                        _lm: _LocalClientMCP = local_mcp,
                    ) -> str:
                        return await _lm.call_tool(_srv, _tname, args)

                    self.runtime.registry.register_tool(
                        RegisteredTool(
                            source=srv_name,
                            name=tname,
                            description=mcp_tool.description or "",
                            input_schema=(
                                getattr(mcp_tool, "input_schema", None)
                                or getattr(mcp_tool, "inputSchema", None)
                                or {"type": "object", "properties": {}}
                            ),
                            handler=_local_call,
                            scope=ToolScope.ACP_SESSION,
                            owner_channel=self.channel.name,
                            owner_session=session_id,
                            can_share_extra=False,
                            mode=mcp_mode,
                        )
                    )

    async def _cleanup_session(self, session_id: str) -> None:
        self._active_sessions.discard(session_id)
        await self.runtime.cancel(session_id)
        self.runtime.registry.remove_acp_session_tools(self.channel.name, session_id)
        lm = self._local_mcps.pop(session_id, None)
        if lm is not None:
            await lm.close_all()

    async def close(self) -> None:
        """On disconnect: cancel all runs, fail pending client calls, and release all client handles."""
        for fut in list(self._pending_client_calls.values()):
            if not fut.done():
                fut.set_exception(ToolError("ACP client disconnected", code="tool_unavailable", outcome_unknown=True))
        self._pending_client_calls.clear()

        for task in list(self._prompt_tasks.values()):
            task.cancel()
        if self._prompt_tasks:
            await asyncio.gather(*list(self._prompt_tasks.values()), return_exceptions=True)
        self._prompt_tasks.clear()

        for sid in list(self._active_sessions):
            await self._cleanup_session(sid)


class ACPChannel:
    """One configured type: acp channel instance."""

    def __init__(self, runtime: ChannelRuntime, registry_map: dict[str, "ACPChannel"]) -> None:
        self.runtime = runtime
        self.name = runtime.channel_name
        settings = runtime.settings
        self.client_mcp = bool(settings.get("client_mcp", False))
        self.client_mcp_mode = str(settings.get("client_mcp_mode") or "dynamic")
        self.client_fs = bool(settings.get("client_fs", False))
        self.client_terminal = bool(settings.get("client_terminal", False))
        self.api_keys = list(runtime.config.api_keys or []) if runtime.config else []
        for k in self.api_keys:
            registry_map[k] = self

    async def serve_stdio(
        self,
        reader: asyncio.StreamReader | None = None,
        writer: asyncio.StreamWriter | None = None,
    ) -> None:
        """Run standalone ACP over newline-delimited JSON-RPC on stdio (never log to stdout)."""
        write_lock = asyncio.Lock()

        async def _send_line(msg: dict[str, Any]) -> None:
            line = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
            async with write_lock:
                if writer is not None:
                    writer.write(line)
                    await writer.drain()
                else:
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()

        conn = ACPConnectionSession(self, _send_line, is_remote=False)
        try:
            if reader is not None:
                while True:
                    raw = await reader.readline()
                    if not raw:
                        break
                    text = raw.decode("utf-8").strip()
                    if not text:
                        continue
                    await conn.handle_message(json.loads(text))
            else:
                loop = asyncio.get_running_loop()
                while True:
                    raw_line = await loop.run_in_executor(None, sys.stdin.readline)
                    if not raw_line:
                        break
                    text = raw_line.strip()
                    if not text:
                        continue
                    await conn.handle_message(json.loads(text))
        finally:
            await conn.close()


def register(plugin: PluginContext) -> None:
    """Register the 'acp' channel type and shared WS /acp endpoint once."""
    key_to_channel: dict[str, ACPChannel] = {}

    def _factory(ch_rt: ChannelRuntime) -> ACPChannel:
        return ACPChannel(ch_rt, key_to_channel)

    plugin.channel("acp", _factory)

    async def acp_websocket(ws: WebSocket) -> None:
        auth = ws.headers.get("authorization") or ""
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        ch = key_to_channel.get(token) if token else None
        if ch is None:
            # Fail handshake before reaching the runtime
            await ws.close(code=4401, reason="Unauthorized")
            return

        await ws.accept()
        send_lock = asyncio.Lock()

        async def _send_ws(msg: dict[str, Any]) -> None:
            payload = json.dumps(msg, ensure_ascii=False)
            async with send_lock:
                await ws.send_text(payload)

        conn = ACPConnectionSession(ch, _send_ws, is_remote=True)
        try:
            while True:
                raw_text = await ws.receive_text()
                if not raw_text.strip():
                    continue
                await conn.handle_message(json.loads(raw_text))
        except WebSocketDisconnect:
            pass
        finally:
            await conn.close()

    plugin.websocket_route("/acp", acp_websocket)
