"""Tool registry, 5-step authorization, defaults, schema validation, and dynamic discovery."""

from __future__ import annotations

import asyncio
import copy
import fnmatch
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

import jsonschema

from iotabot.config import ChannelConfig, DefaultValueMeta, IotaBotConfig, ToolOverrideConfig, validate_source_name
from iotabot.errors import AuthorizationError, ConfigError, ToolError

_DIRECT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

TOOL_ROUTING_SYSTEM_PROMPT = (
    "You are an internal tool selector. Given a user query and a list of authorized tools "
    "(each with server, name, and description), select the most relevant existing tools. "
    "Respond ONLY with a JSON array of objects: [{\"server\": \"...\", \"name\": \"...\"}]. "
    "Never invent tool names."
)


class ToolScope(str, Enum):
    GLOBAL_MCP = "global_mcp"
    GLOBAL_PLUGIN = "global_plugin"
    CHANNEL_OWN = "channel_own"
    CHANNEL_MODERATION = "channel_moderation"
    ACP_SESSION = "acp_session"


@dataclass
class ToolCallContext:
    """Execution context passed to tool handlers."""

    channel_name: str
    session_id: str | None = None
    run_id: str | None = None
    interaction: dict[str, Any] | None = None
    cancel_event: asyncio.Event | None = None


ToolHandler = Callable[[dict[str, Any], ToolCallContext], Awaitable[Any]]


@dataclass
class RegisteredTool:
    source: str
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler
    scope: ToolScope
    mode: str = "direct"  # "direct" or "dynamic"
    public: bool = True  # False: hidden by default, only enabled by an explicit include
    requires_interaction: bool = False
    can_share_extra: bool = True
    owner_channel: str | None = None
    owner_session: str | None = None
    source_timeout: float | None = None
    tool_timeout: float | None = None
    source_defaults: dict[str, Any] = field(default_factory=dict)
    source_defaults_meta: dict[str, DefaultValueMeta] = field(default_factory=dict)

    @property
    def qualified_name(self) -> str:
        return f"{self.source}.{self.name}"

    @property
    def direct_name(self) -> str:
        return f"{self.source}__{self.name}"


@dataclass
class ResolvedTool:
    """Caller-specific view of an authorized tool."""

    tool: RegisteredTool
    effective_description: str
    effective_defaults: dict[str, Any]
    effective_defaults_meta: dict[str, DefaultValueMeta]
    effective_timeout: float
    model_schema: dict[str, Any]
    effective_mode: str = "direct"


def combine_description(base: str, override: str | None, append: str | None) -> str:
    desc = override if override is not None else base
    if append:
        desc = f"{desc}\n\n{append}" if desc else append
    return desc


def _coerce_env_default(value: Any, prop_schema: dict[str, Any] | None, meta: DefaultValueMeta) -> Any:
    """Convert full ${ENV_VAR} references according to the original JSON schema type."""
    if not meta.full_env_ref or not isinstance(value, str) or not prop_schema:
        return value
    expected = prop_schema.get("type")
    if isinstance(expected, list):
        non_null = [t for t in expected if t != "null"]
        expected = non_null[0] if non_null else None
    try:
        if expected == "integer":
            return int(value)
        if expected == "number":
            return float(value)
        if expected == "boolean":
            low = value.strip().lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
        if expected in ("array", "object"):
            return json.loads(value)
    except (ValueError, json.JSONDecodeError):
        return value
    return value


def _build_model_schema(original_schema: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Remove defaulted fields from required list without exposing resolved default values."""
    schema = copy.deepcopy(original_schema) if original_schema else {"type": "object", "properties": {}}
    if "type" not in schema:
        schema["type"] = "object"
    req = schema.get("required")
    if isinstance(req, list) and defaults:
        schema["required"] = [r for r in req if r not in defaults]
        if not schema["required"]:
            schema.pop("required", None)
    return schema


def _match_pattern(pattern: str, qualified_name: str, *, caller_channel: str, tool: RegisteredTool) -> bool:
    """Match an include/exclude pattern supporting 'channel.*' alias and '*' wildcards."""
    if pattern.startswith("channel."):
        if tool.owner_channel != caller_channel:
            return False
        target = f"channel.{tool.name}"
        return fnmatch.fnmatchcase(target, pattern)
    return fnmatch.fnmatchcase(qualified_name, pattern)


def _matches_exact_moderation(patterns: list[str], qualified_name: str, caller_channel: str, tool: RegisteredTool) -> bool:
    """Moderation tools require an exact name match (no wildcards)."""
    for pat in patterns:
        if "*" in pat:
            continue
        if pat == qualified_name or (tool.owner_channel == caller_channel and pat == f"channel.{tool.name}"):
            return True
    return False


def _interaction_patterns(interaction: dict[str, Any] | None, key: str) -> list[str]:
    """Read per-conversation tool include/exclude patterns from the interaction context."""
    if not isinstance(interaction, dict):
        return []
    value = interaction.get(key)
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item).strip() for item in value if isinstance(item, str) and item.strip()]


def _validate_direct_name(direct_name: str) -> None:
    if not _DIRECT_NAME_RE.match(direct_name):
        raise ConfigError(
            f"Direct tool name '{direct_name}' violates provider limit (must match [A-Za-z0-9_-]{{1,64}})"
        )


class ToolRegistry:
    """Central tool registry with per-caller authorization, defaults, and dynamic discovery."""

    def __init__(self, config: IotaBotConfig) -> None:
        self._config = config
        self._tools: dict[tuple[str, str, str | None], RegisteredTool] = {}
        self._source_descriptions: dict[str, str] = {}
        self._source_owners: dict[str, str] = {}

    def register_source(self, source: str, *, owner: str, description: str = "") -> None:
        validate_source_name(source)
        existing = self._source_owners.get(source)
        if existing is not None and existing != owner:
            raise ConfigError(f"Tool source '{source}' already owned by '{existing}', cannot register for '{owner}'")
        self._source_owners[source] = owner
        if description or source not in self._source_descriptions:
            self._source_descriptions[source] = description or source

    def set_source_description(self, source: str, description: str) -> None:
        self._source_descriptions[source] = description or source

    def get_source_description(self, source: str) -> str:
        return self._source_descriptions.get(source, source)

    def register_tool(self, tool: RegisteredTool) -> None:
        if tool.scope != ToolScope.ACP_SESSION:
            validate_source_name(tool.source)
        if tool.mode == "direct":
            _validate_direct_name(tool.direct_name)
        key = (tool.source, tool.name, tool.owner_session)
        if key in self._tools:
            raise ConfigError(f"Duplicate tool registration: {tool.qualified_name}")
        self._tools[key] = tool

    def replace_source_tools(
        self,
        source: str,
        tools: list[RegisteredTool],
        *,
        owner_session: str | None = None,
    ) -> None:
        """Atomically replace all tools for a source (used on MCP reconnect or ACP session setup)."""
        to_remove = [
            k for k in self._tools if k[0] == source and k[2] == owner_session
        ]
        for k in to_remove:
            del self._tools[k]
        for t in tools:
            self.register_tool(t)

    def remove_source_tools(self, source: str, *, owner_session: str | None = None) -> None:
        to_remove = [
            k
            for k in self._tools
            if k[0] == source and (owner_session is None or k[2] == owner_session)
        ]
        for k in to_remove:
            del self._tools[k]

    def remove_acp_session_tools(self, channel_name: str, session_id: str) -> None:
        to_remove = [
            k
            for k, t in self._tools.items()
            if t.scope == ToolScope.ACP_SESSION
            and t.owner_channel == channel_name
            and t.owner_session == session_id
        ]
        for k in to_remove:
            del self._tools[k]

    def unregister_by_owner(self, owner: str) -> None:
        """Roll back all sources and tools registered by a failed plugin."""
        owned_sources = [s for s, o in self._source_owners.items() if o == owner]
        for s in owned_sources:
            self._source_owners.pop(s, None)
            self._source_descriptions.pop(s, None)
            self.remove_source_tools(s)

    def resolve_for_caller(
        self,
        channel_name: str,
        *,
        session_id: str | None = None,
        has_interaction: bool = False,
        interaction: dict[str, Any] | None = None,
    ) -> dict[tuple[str, str], ResolvedTool]:
        """Compute the exact set of authorized tools for a channel/conversation caller."""
        ch_cfg: ChannelConfig | None = self._config.channels.get(channel_name)
        include = ch_cfg.include if ch_cfg is not None else None
        exclude = ch_cfg.exclude if ch_cfg is not None else []
        extra_tools = ch_cfg.extra_tools if ch_cfg is not None else []
        caller_tool_overrides = ch_cfg.tools if ch_cfg is not None else {}
        conv_include = _interaction_patterns(interaction, "tool_include")
        conv_exclude = _interaction_patterns(interaction, "tool_exclude")

        def matches(patterns: list[str], tool: RegisteredTool) -> bool:
            qname = tool.qualified_name
            return any(_match_pattern(pat, qname, caller_channel=channel_name, tool=tool) for pat in patterns)

        authorized: dict[tuple[str, str], RegisteredTool] = {}

        # Step 2: Filter channel's default set
        for tool in self._tools.values():
            qname = tool.qualified_name
            if tool.scope in (ToolScope.GLOBAL_MCP, ToolScope.GLOBAL_PLUGIN):
                matched_channel_include = include is not None and len(include) > 0 and matches(include, tool)
                if not tool.public:
                    # Non-public tools are never exposed by default: only an explicit include enables them.
                    if matched_channel_include or (include is None and conv_include and matches(conv_include, tool)):
                        authorized[(tool.source, tool.name)] = tool
                    continue
                if include is None or matched_channel_include:
                    authorized[(tool.source, tool.name)] = tool
                continue

            is_eligible_default = False
            if tool.scope == ToolScope.CHANNEL_OWN:
                if tool.owner_channel == channel_name:
                    if not tool.requires_interaction or has_interaction:
                        is_eligible_default = True
            elif tool.scope == ToolScope.CHANNEL_MODERATION:
                # Off by default; must be explicitly named (no wildcard) in channel include
                if include and _matches_exact_moderation(include, qname, channel_name, tool):
                    if not tool.requires_interaction or has_interaction:
                        authorized[(tool.source, tool.name)] = tool
                continue
            elif tool.scope == ToolScope.ACP_SESSION:
                if tool.owner_channel == channel_name and tool.owner_session == session_id:
                    is_eligible_default = True

            if not is_eligible_default:
                continue
            if include is None:
                authorized[(tool.source, tool.name)] = tool
            elif len(include) == 0:
                continue
            elif matches(include, tool):
                authorized[(tool.source, tool.name)] = tool

        # Step 3: Add cross-channel extra_tools (exact qualified names, non-private, non-moderation, non-ACP)
        for et in extra_tools:
            if "." not in et or "*" in et:
                continue
            src, tname = et.split(".", 1)
            tool = self._tools.get((src, tname, None))
            if tool is None:
                continue
            if not tool.public or tool.scope in (ToolScope.CHANNEL_MODERATION, ToolScope.ACP_SESSION):
                continue
            if not tool.can_share_extra or tool.requires_interaction:
                continue
            authorized[(tool.source, tool.name)] = tool

        # Step 4: Apply per-conversation exclusions, then channel exclusions last
        if conv_exclude:
            for key in list(authorized.keys()):
                tool = authorized[key]
                if matches(conv_exclude, tool):
                    del authorized[key]
        if exclude:
            for key in list(authorized.keys()):
                tool = authorized[key]
                if matches(exclude, tool):
                    del authorized[key]

        # Step 5: Apply caller tool settings (description, defaults, timeout; never grants access)
        resolved: dict[tuple[str, str], ResolvedTool] = {}
        for key, tool in authorized.items():
            resolved[key] = self._apply_overrides(
                tool=tool,
                channel_name=channel_name,
                caller_overrides=caller_tool_overrides,
            )
        return resolved

    def _apply_overrides(
        self,
        *,
        tool: RegisteredTool,
        channel_name: str,
        caller_overrides: dict[str, ToolOverrideConfig],
    ) -> ResolvedTool:
        override: ToolOverrideConfig | None = None
        override_key: str | None = None
        if tool.qualified_name in caller_overrides:
            override = caller_overrides[tool.qualified_name]
            override_key = tool.qualified_name
        elif tool.owner_channel == channel_name and tool.name in caller_overrides:
            override = caller_overrides[tool.name]
            override_key = tool.name

        eff_desc = combine_description(
            tool.description,
            override.description if override else None,
            override.description_append if override else None,
        )

        # Merge defaults at top level: caller defaults override source defaults
        eff_defaults = dict(tool.source_defaults)
        eff_meta = dict(tool.source_defaults_meta)
        if override and override.defaults and override_key is not None:
            for dk, dv in override.defaults.items():
                eff_defaults[dk] = dv
                meta_path = f"channels.{channel_name}.tools.{override_key}.defaults.{dk}"
                eff_meta[dk] = self._config.get_default_meta(meta_path)

        # Coerce full ${ENV_VAR} defaults according to original schema
        props = (tool.input_schema or {}).get("properties") or {}
        for dk, dv in list(eff_defaults.items()):
            eff_defaults[dk] = _coerce_env_default(dv, props.get(dk), eff_meta.get(dk, DefaultValueMeta()))

        # Resolve timeout: caller tool > source tool > source > agent.tool_timeout
        timeout = self._config.agent.tool_timeout
        if tool.source_timeout is not None:
            timeout = tool.source_timeout
        if tool.tool_timeout is not None:
            timeout = tool.tool_timeout
        if override and override.timeout is not None:
            timeout = override.timeout

        eff_mode = override.mode if (override and override.mode is not None) else tool.mode

        model_schema = _build_model_schema(tool.input_schema, eff_defaults)
        return ResolvedTool(
            tool=tool,
            effective_description=eff_desc,
            effective_defaults=eff_defaults,
            effective_defaults_meta=eff_meta,
            effective_timeout=timeout,
            model_schema=model_schema,
            effective_mode=eff_mode,
        )

    def build_model_tools(
        self,
        resolved_tools: dict[tuple[str, str], ResolvedTool],
    ) -> tuple[list[dict[str, Any]], dict[str, ResolvedTool], dict[tuple[str, str], ResolvedTool]]:
        """Build OpenAI tool schemas, direct-name lookup map, and dynamic tool map."""
        openai_tools: list[dict[str, Any]] = []
        direct_map: dict[str, ResolvedTool] = {}
        dynamic_map: dict[tuple[str, str], ResolvedTool] = {}

        for key, rtool in resolved_tools.items():
            if rtool.effective_mode == "direct":
                dname = rtool.tool.direct_name
                _validate_direct_name(dname)
                if dname in direct_map:
                    raise ConfigError(f"Ambiguous direct tool mapping for '{dname}'")
                direct_map[dname] = rtool
                openai_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": dname,
                            "description": rtool.effective_description,
                            "parameters": rtool.model_schema,
                        },
                    }
                )
            else:
                dynamic_map[key] = rtool

        if dynamic_map:
            # Summarize only sources that actually have visible dynamic tools
            dyn_sources = sorted({src for src, _ in dynamic_map.keys()})
            summary_lines = [f"- {src}: {self.get_source_description(src)}" for src in dyn_sources]
            tl_desc = (
                "Discover available dynamic tools by server, exact name, or natural-language query.\n"
                "Available dynamic sources:\n" + "\n".join(summary_lines)
            )
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "tool_list",
                        "description": tl_desc,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "server": {"type": "string", "description": "Optional source filter."},
                                "name": {"type": "string", "description": "Optional exact tool name."},
                                "query": {"type": "string", "description": "Optional natural-language search query."},
                                "include_schema": {
                                    "type": "boolean",
                                    "default": False,
                                    "description": "Include full inputSchema when true.",
                                },
                                "limit": {"type": "integer", "minimum": 1, "default": 20},
                                "offset": {"type": "integer", "minimum": 0, "default": 0},
                            },
                        },
                    },
                }
            )
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "tool_call",
                        "description": "Invoke a discovered dynamic tool by server, name, and arguments.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "server": {"type": "string"},
                                "name": {"type": "string"},
                                "arguments": {"type": "object"},
                            },
                            "required": ["server", "name", "arguments"],
                        },
                    },
                }
            )

        return openai_tools, direct_map, dynamic_map

    async def handle_tool_list(
        self,
        *,
        dynamic_map: dict[tuple[str, str], ResolvedTool],
        arguments: dict[str, Any],
        semantic_route_fn: Callable[[str, list[dict[str, str]]], Awaitable[list[tuple[str, str]]]] | None = None,
    ) -> dict[str, Any]:
        """Execute tool_list discovery over authorized dynamic tools only."""
        server = arguments.get("server")
        name = arguments.get("name")
        query = arguments.get("query")
        include_schema = bool(arguments.get("include_schema", False))
        limit = int(arguments.get("limit", 20))
        offset = int(arguments.get("offset", 0))
        if limit < 1:
            limit = 20
        if offset < 0:
            offset = 0

        candidates = list(dynamic_map.values())
        if server:
            candidates = [c for c in candidates if c.tool.source == server]
        if name:
            candidates = [c for c in candidates if c.tool.name == name]

        # Semantic query only when query is provided and not an exact (server + name) lookup
        if query and not (server and name) and candidates:
            ranked: list[ResolvedTool] | None = None
            if semantic_route_fn is not None:
                cand_briefs = [
                    {
                        "server": c.tool.source,
                        "name": c.tool.name,
                        "description": c.effective_description,
                    }
                    for c in candidates
                ]
                try:
                    selected_ids = await semantic_route_fn(str(query), cand_briefs)
                    by_key = {(c.tool.source, c.tool.name): c for c in candidates}
                    ranked = [by_key[k] for k in selected_ids if k in by_key]
                except Exception:
                    ranked = None
            if ranked is None:
                ranked = _keyword_search(str(query), candidates)
            candidates = ranked

        total = len(candidates)
        page = candidates[offset : offset + limit]
        items: list[dict[str, Any]] = []
        for rtool in page:
            entry: dict[str, Any] = {
                "server": rtool.tool.source,
                "name": rtool.tool.name,
                "description": rtool.effective_description,
            }
            if include_schema:
                entry["inputSchema"] = rtool.model_schema
            items.append(entry)

        return {"tools": items, "has_more": (offset + len(page)) < total}

    def prepare_arguments(
        self,
        rtool: ResolvedTool,
        explicit_args: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Merge defaults, validate against original schema, and build sanitized args for events.

        Returns (final_args, sanitized_event_args).
        """
        if not isinstance(explicit_args, dict):
            raise ToolError("Tool arguments must be a JSON object", code="invalid_arguments")

        # Explicit arguments (including False, 0, "", None) override defaults
        merged = dict(rtool.effective_defaults)
        merged.update(explicit_args)

        try:
            jsonschema.validate(instance=merged, schema=rtool.tool.input_schema or {"type": "object"})
        except jsonschema.ValidationError as exc:
            raise ToolError(f"Invalid arguments: {exc.message}", code="invalid_arguments") from exc

        # Build event-safe arguments excluding runtime-injected sensitive env defaults
        sanitized: dict[str, Any] = {}
        for k, v in merged.items():
            meta = rtool.effective_defaults_meta.get(k)
            if k not in explicit_args and meta and meta.from_env:
                continue
            sanitized[k] = v

        return merged, sanitized

    async def execute_resolved(
        self,
        rtool: ResolvedTool,
        explicit_args: dict[str, Any],
        ctx: ToolCallContext,
    ) -> tuple[Any, dict[str, Any]]:
        """Validate, apply defaults, enforce timeout, and run the tool handler."""
        final_args, sanitized_args = self.prepare_arguments(rtool, explicit_args)
        timeout = rtool.effective_timeout

        coro = rtool.tool.handler(final_args, ctx)
        try:
            if timeout and timeout > 0:
                result = await asyncio.wait_for(coro, timeout=timeout)
            else:
                result = await coro
        except asyncio.TimeoutError as exc:
            raise ToolError(
                f"Tool '{rtool.tool.qualified_name}' timed out after {timeout}s",
                code="timeout",
                outcome_unknown=True,
            ) from exc
        except ToolError:
            raise
        except AuthorizationError as exc:
            raise ToolError(str(exc), code="unauthorized") from exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            raise ToolError(f"Tool execution failed: {detail}", code="execution_error") from exc

        return result, sanitized_args


def _keyword_search(query: str, candidates: list[ResolvedTool]) -> list[ResolvedTool]:
    tokens = [tok for tok in re.split(r"[\s,.;:/_-]+", query.lower()) if tok]
    if not tokens:
        return candidates
    scored: list[tuple[int, int, ResolvedTool]] = []
    for idx, c in enumerate(candidates):
        haystack = f"{c.tool.source} {c.tool.name} {c.effective_description}".lower()
        score = sum(1 for tok in tokens if tok in haystack)
        if score > 0:
            scored.append((score, -idx, c))
    scored.sort(reverse=True)
    return [c for _, _, c in scored]
