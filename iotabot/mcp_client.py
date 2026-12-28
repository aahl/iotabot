"""MCP server connection manager supporting stdio and Streamable HTTP with auto-reconnect."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from iotabot.config import IotaBotConfig, MCPServerConfig
from iotabot.errors import ToolError
from iotabot.tools import (
    RegisteredTool,
    ToolCallContext,
    ToolRegistry,
    ToolScope,
    combine_description,
)

logger = logging.getLogger(__name__)


def _server_tool_permitted(tool_name: str, cfg: MCPServerConfig) -> bool:
    """Step 1 authorization: server include (omitted = all, [] = none) then exclude."""
    if cfg.include is not None:
        if len(cfg.include) == 0:
            return False
        if not any(fnmatch.fnmatchcase(tool_name, pat) for pat in cfg.include):
            return False
    if cfg.exclude and any(fnmatch.fnmatchcase(tool_name, pat) for pat in cfg.exclude):
        return False
    return True


def _format_mcp_result(result: Any) -> str:
    """Convert an MCP CallToolResult into a readable string."""
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(str(text))
        elif hasattr(item, "model_dump"):
            parts.append(json.dumps(item.model_dump(mode="json"), ensure_ascii=False))
        else:
            parts.append(str(item))
    structured = getattr(result, "structured_content", None)
    if structured is None:
        structured = getattr(result, "structuredContent", None)
    if not parts and structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return "\n".join(parts)


class _ManagedMCPConnection:
    """Lifecycle wrapper for a single MCP server connection.

    Each connection owns a dedicated background task so that anyio cancel scopes
    created by stdio_client / streamable_http_client are always entered and exited
    in the same task and can never leak CancelledError into the main runtime.
    """

    def __init__(
        self,
        name: str,
        server_cfg: MCPServerConfig,
        config: IotaBotConfig,
        registry: ToolRegistry,
    ) -> None:
        self.name = name
        self.server_cfg = server_cfg
        self.config = config
        self.registry = registry
        self.session: ClientSession | None = None
        self._connected = False
        self._stop_event = asyncio.Event()
        self._reconnect_trigger = asyncio.Event()
        self._initial_attempt_done = asyncio.Event()
        self._runner_task: asyncio.Task[None] | None = None

    async def start(self, *, initial_wait: float = 15.0) -> None:
        """Start dedicated connection task and wait briefly for initial discovery."""
        self.registry.register_source(
            self.name,
            owner=f"mcp:{self.name}",
            description=combine_description(
                self.name,
                self.server_cfg.description,
                self.server_cfg.description_append,
            ),
        )
        self._stop_event.clear()
        self._initial_attempt_done.clear()
        self._runner_task = asyncio.create_task(self._connection_loop(), name=f"mcp:{self.name}")
        try:
            await asyncio.wait_for(self._initial_attempt_done.wait(), timeout=initial_wait)
        except asyncio.TimeoutError:
            logger.warning(
                "MCP server '%s' initial connection timed out after %.0fs; continuing startup in background.",
                self.name,
                initial_wait,
            )

    async def stop(self) -> None:
        self._stop_event.set()
        self._reconnect_trigger.set()
        if self._runner_task is not None:
            self._runner_task.cancel()
            try:
                await self._runner_task
            except (asyncio.CancelledError, Exception):
                pass
            self._runner_task = None
        self._connected = False
        self.session = None
        self.registry.remove_source_tools(self.name)

    async def _connection_loop(self) -> None:
        delay = 2.0
        while not self._stop_event.is_set():
            self._reconnect_trigger.clear()
            stack = AsyncExitStack()
            try:
                if self.server_cfg.transport == "stdio":
                    params = StdioServerParameters(
                        command=self.server_cfg.command or "",
                        args=list(self.server_cfg.args),
                        env=dict(self.server_cfg.env) if self.server_cfg.env else None,
                    )
                    streams = await stack.enter_async_context(stdio_client(params))
                    read_stream, write_stream = streams[0], streams[1]
                else:
                    http_client = create_mcp_http_client(headers=dict(self.server_cfg.headers))
                    await stack.enter_async_context(http_client)
                    streams = await stack.enter_async_context(
                        streamable_http_client(self.server_cfg.url or "", http_client=http_client)
                    )
                    read_stream, write_stream = streams[0], streams[1]

                session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
                init_res = await asyncio.wait_for(session.initialize(), timeout=20.0)
                self.session = session
                self._connected = True
                delay = 2.0

                # Server description: configured > initialization instructions > name
                init_instructions = getattr(init_res, "instructions", None) or self.name
                eff_server_desc = combine_description(
                    init_instructions,
                    self.server_cfg.description,
                    self.server_cfg.description_append,
                )
                self.registry.set_source_description(self.name, eff_server_desc)

                await asyncio.wait_for(self._discover_and_register_tools(session), timeout=20.0)
                self._initial_attempt_done.set()

                # Stay alive holding the AsyncExitStack in this exact task until stop or reconnect trigger
                stop_waiter = asyncio.create_task(self._stop_event.wait())
                reconn_waiter = asyncio.create_task(self._reconnect_trigger.wait())
                try:
                    done, pending = await asyncio.wait(
                        {stop_waiter, reconn_waiter}, return_when=asyncio.FIRST_COMPLETED
                    )
                    for p in pending:
                        p.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                finally:
                    if not stop_waiter.done():
                        stop_waiter.cancel()
                    if not reconn_waiter.done():
                        reconn_waiter.cancel()
            except asyncio.CancelledError:
                if self._stop_event.is_set():
                    break
                logger.warning("MCP server '%s' connection cancelled internally; will reconnect.", self.name)
            except Exception as exc:
                logger.warning("MCP server '%s' unavailable: %s", self.name, exc)
            finally:
                self._connected = False
                self.session = None
                self.registry.remove_source_tools(self.name)
                try:
                    await stack.aclose()
                except BaseException:
                    pass
                self._initial_attempt_done.set()

            if self._stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                break
            except asyncio.TimeoutError:
                pass
            delay = min(delay * 2.0, 60.0)

    async def _discover_and_register_tools(self, session: ClientSession) -> None:
        listed = await session.list_tools()
        eff_mode = self.server_cfg.mode or self.config.mcp.mode
        reg_tools: list[RegisteredTool] = []

        for mcp_tool in getattr(listed, "tools", None) or []:
            tname = mcp_tool.name
            if not _server_tool_permitted(tname, self.server_cfg):
                continue

            override = self.server_cfg.tools.get(tname)
            base_desc = mcp_tool.description or ""
            eff_desc = combine_description(
                base_desc,
                override.description if override else None,
                override.description_append if override else None,
            )

            source_defaults = dict(override.defaults) if override else {}
            source_defaults_meta = {
                dk: self.config.get_default_meta(f"mcp.servers.{self.name}.tools.{tname}.defaults.{dk}")
                for dk in source_defaults
            }
            schema = (
                getattr(mcp_tool, "input_schema", None)
                or getattr(mcp_tool, "inputSchema", None)
                or {"type": "object", "properties": {}}
            )
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}}

            async def _handler(
                args: dict[str, Any],
                ctx: ToolCallContext,
                _tool_name: str = tname,
            ) -> str:
                return await self._call_tool(_tool_name, args)

            tool_mode = override.mode if (override and override.mode is not None) else eff_mode

            reg_tools.append(
                RegisteredTool(
                    source=self.name,
                    name=tname,
                    description=eff_desc,
                    input_schema=schema,
                    handler=_handler,
                    scope=ToolScope.GLOBAL_MCP,
                    mode=tool_mode,
                    public=self.server_cfg.public,
                    source_timeout=self.server_cfg.timeout,
                    tool_timeout=override.timeout if override else None,
                    source_defaults=source_defaults,
                    source_defaults_meta=source_defaults_meta,
                )
            )

        self.registry.replace_source_tools(self.name, reg_tools)

    async def _call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        session = self.session
        if session is None or not self._connected:
            self._reconnect_trigger.set()
            raise ToolError(
                f"MCP server '{self.name}' is currently unavailable",
                code="tool_unavailable",
            )
        try:
            result = await session.call_tool(tool_name, arguments=arguments)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Connection dropped: hide tools, trigger reconnect in dedicated task, never replay
            logger.warning("MCP server '%s' call '%s' failed: %s", self.name, tool_name, exc)
            self._connected = False
            self.session = None
            self.registry.remove_source_tools(self.name)
            self._reconnect_trigger.set()
            raise ToolError(
                f"MCP server '{self.name}' disconnected during '{tool_name}': {exc}",
                code="tool_unavailable",
                outcome_unknown=True,
            ) from exc

        text = _format_mcp_result(result)
        is_err = getattr(result, "is_error", None)
        if is_err is None:
            is_err = getattr(result, "isError", False)
        if is_err:
            raise ToolError(text or f"MCP tool '{tool_name}' returned an error", code="execution_error")
        return text


class MCPManager:
    """Manages all configured MCP server connections."""

    def __init__(self, config: IotaBotConfig, registry: ToolRegistry) -> None:
        self._config = config
        self._registry = registry
        self._connections: dict[str, _ManagedMCPConnection] = {}

    async def start(self, *, only_servers: set[str] | None = None) -> None:
        conns: list[_ManagedMCPConnection] = []
        for name, scfg in self._config.mcp.servers.items():
            if not scfg.enabled:
                continue
            if only_servers is not None and name not in only_servers:
                continue
            conn = _ManagedMCPConnection(name, scfg, self._config, self._registry)
            self._connections[name] = conn
            conns.append(conn)
        if conns:
            # Connect all MCP servers concurrently so one slow server never delays others
            await asyncio.gather(*(c.start() for c in conns), return_exceptions=True)

    async def stop(self) -> None:
        if self._connections:
            await asyncio.gather(*(c.stop() for c in list(self._connections.values())), return_exceptions=True)
        self._connections.clear()
