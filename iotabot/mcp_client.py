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
    if not parts and getattr(result, "structuredContent", None) is not None:
        return json.dumps(result.structuredContent, ensure_ascii=False)
    return "\n".join(parts)


class _ManagedMCPConnection:
    """Lifecycle wrapper for a single MCP server connection."""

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
        self._stack: AsyncExitStack | None = None
        self._stop_event = asyncio.Event()
        self._reconnect_task: asyncio.Task[None] | None = None
        self._connected = False

    async def start(self) -> None:
        """Attempt initial connection without blocking overall startup on failure."""
        self.registry.register_source(
            self.name,
            owner=f"mcp:{self.name}",
            description=combine_description(
                self.name,
                self.server_cfg.description,
                self.server_cfg.description_append,
            ),
        )
        try:
            await self._connect_once()
        except Exception as exc:
            logger.warning("MCP server '%s' unavailable at startup: %s", self.name, exc)
            self._connected = False
            self.registry.remove_source_tools(self.name)
            self._ensure_reconnect_loop()

    async def stop(self) -> None:
        self._stop_event.set()
        if self._reconnect_task is not None:
            self._reconnect_task.cancel()
            try:
                await self._reconnect_task
            except asyncio.CancelledError:
                pass
            self._reconnect_task = None
        await self._disconnect()

    def _ensure_reconnect_loop(self) -> None:
        if self._stop_event.is_set():
            return
        if self._reconnect_task is None or self._reconnect_task.done():
            self._reconnect_task = asyncio.create_task(self._reconnect_loop())

    async def _reconnect_loop(self) -> None:
        delay = 2.0
        while not self._stop_event.is_set() and not self._connected:
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                return
            except asyncio.TimeoutError:
                pass
            try:
                await self._connect_once()
                logger.info("MCP server '%s' reconnected and tools rediscovered.", self.name)
                return
            except Exception as exc:
                logger.warning("MCP server '%s' reconnect failed: %s", self.name, exc)
                self.registry.remove_source_tools(self.name)
                delay = min(delay * 2.0, 60.0)

    async def _connect_once(self) -> None:
        await self._disconnect()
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
            init_res = await session.initialize()
            self._stack = stack
            self.session = session
            self._connected = True

            # Server description: configured > initialization instructions > name
            init_instructions = getattr(init_res, "instructions", None) or self.name
            eff_server_desc = combine_description(
                init_instructions,
                self.server_cfg.description,
                self.server_cfg.description_append,
            )
            self.registry.set_source_description(self.name, eff_server_desc)

            await self._discover_and_register_tools(session)
        except Exception:
            await stack.aclose()
            raise

    async def _disconnect(self) -> None:
        self._connected = False
        self.session = None
        if self._stack is not None:
            try:
                await self._stack.aclose()
            except Exception:
                pass
            self._stack = None
        self.registry.remove_source_tools(self.name)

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
            schema = getattr(mcp_tool, "inputSchema", None) or {"type": "object", "properties": {}}
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}}

            async def _handler(
                args: dict[str, Any],
                ctx: ToolCallContext,
                _tool_name: str = tname,
            ) -> str:
                return await self._call_tool(_tool_name, args)

            reg_tools.append(
                RegisteredTool(
                    source=self.name,
                    name=tname,
                    description=eff_desc,
                    input_schema=schema,
                    handler=_handler,
                    scope=ToolScope.GLOBAL_MCP,
                    mode=eff_mode,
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
            self._ensure_reconnect_loop()
            raise ToolError(
                f"MCP server '{self.name}' is currently unavailable",
                code="tool_unavailable",
            )
        try:
            result = await session.call_tool(tool_name, arguments=arguments)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Connection dropped: hide tools, reconnect in background, never replay
            logger.warning("MCP server '%s' call '%s' failed: %s", self.name, tool_name, exc)
            await self._disconnect()
            self._ensure_reconnect_loop()
            raise ToolError(
                f"MCP server '{self.name}' disconnected during '{tool_name}': {exc}",
                code="tool_unavailable",
                outcome_unknown=True,
            ) from exc

        text = _format_mcp_result(result)
        if getattr(result, "isError", False):
            raise ToolError(text or f"MCP tool '{tool_name}' returned an error", code="execution_error")
        return text


class MCPManager:
    """Manages all configured MCP server connections."""

    def __init__(self, config: IotaBotConfig, registry: ToolRegistry) -> None:
        self._config = config
        self._registry = registry
        self._connections: dict[str, _ManagedMCPConnection] = {}

    async def start(self, *, only_servers: set[str] | None = None) -> None:
        for name, scfg in self._config.mcp.servers.items():
            if not scfg.enabled:
                continue
            if only_servers is not None and name not in only_servers:
                continue
            conn = _ManagedMCPConnection(name, scfg, self._config, self._registry)
            self._connections[name] = conn
            await conn.start()

    async def stop(self) -> None:
        for conn in list(self._connections.values()):
            await conn.stop()
        self._connections.clear()
