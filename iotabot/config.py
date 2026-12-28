"""Configuration loading, environment resolution, and startup validation."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from iotabot.errors import ConfigError

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$")
_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_FULL_ENV_VAR_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}$")
_SOURCE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_RESERVED_SOURCE_NAMES = frozenset({"channel", "tool_list", "tool_call"})
_FORBIDDEN_PLUGIN_KEYS = frozenset(
    {
        "model",
        "fast_model",
        "system_prompt",
        "system_prompt_append",
        "include",
        "exclude",
        "extra_tools",
        "tools",
    }
)

_DURATION_MULTIPLIERS = {
    "": 1.0,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
}

BUILTIN_MAIN_PROMPT = (
    "You are IotaBot, a concise and helpful assistant. "
    "Use authorized tools when needed and distinguish completed actions from suggestions."
)


def parse_duration(value: Any, *, field_name: str = "duration") -> float:
    """Parse duration string (e.g. '30s', '5m', '7d', '0') into seconds."""
    if isinstance(value, bool):
        raise ConfigError(f"Invalid duration for {field_name}: boolean is not allowed")
    if isinstance(value, (int, float)):
        if value < 0:
            raise ConfigError(f"Invalid duration for {field_name}: must be >= 0")
        return float(value)
    if isinstance(value, str):
        match = _DURATION_RE.match(value)
        if not match:
            raise ConfigError(
                f"Invalid duration '{value}' for {field_name}: expected number with s/m/h/d suffix"
            )
        amount = float(match.group(1))
        unit = match.group(2)
        if unit == "" and amount != 0:
            raise ConfigError(
                f"Invalid duration '{value}' for {field_name}: unit s/m/h/d is required for non-zero values"
            )
        return amount * _DURATION_MULTIPLIERS[unit]
    raise ConfigError(f"Invalid duration for {field_name}: {value!r}")


def validate_source_name(name: str, *, kind: str = "tool source") -> None:
    """Validate tool-source name rules from specification."""
    if not name or not _SOURCE_NAME_RE.match(name) or "__" in name or "." in name:
        raise ConfigError(
            f"Invalid {kind} name '{name}': must match [A-Za-z0-9_-]+ and cannot contain '.' or '__'"
        )
    if name in _RESERVED_SOURCE_NAMES:
        raise ConfigError(f"Invalid {kind} name '{name}': reserved name")


def split_model_ref(ref: str, *, field_name: str = "model") -> tuple[str, str]:
    """Split 'provider/model' only at the first slash."""
    if "/" not in ref:
        raise ConfigError(f"Invalid model reference '{ref}' in {field_name}: expected 'provider/model'")
    provider, model = ref.split("/", 1)
    if not provider or not model:
        raise ConfigError(
            f"Invalid model reference '{ref}' in {field_name}: provider and model must be nonempty"
        )
    return provider, model


@dataclass(frozen=True)
class DefaultValueMeta:
    """Tracks whether a tool default came from a full ${ENV_VAR} reference."""

    from_env: bool = False
    full_env_ref: bool = False
    env_var_name: str | None = None


def _resolve_env_in_value(
    value: Any,
    env: Mapping[str, str],
    path: str,
    *,
    is_default_entry: bool = False,
) -> tuple[Any, DefaultValueMeta | None]:
    if isinstance(value, str):
        full_match = _FULL_ENV_VAR_RE.match(value)
        if full_match:
            var_name = full_match.group(1)
            fallback = full_match.group(2)
            env_val = env.get(var_name)
            if fallback is not None:
                if env_val is not None and env_val != "":
                    resolved = env_val
                    from_env = True
                else:
                    resolved = fallback
                    from_env = False
            else:
                if var_name not in env:
                    raise ConfigError(f"Missing environment variable '{var_name}' at '{path}'")
                resolved = env[var_name]
                from_env = True
            meta = DefaultValueMeta(from_env=from_env, full_env_ref=True, env_var_name=var_name)
            return resolved, meta if is_default_entry else None

        found_env = False

        def _replace(match: re.Match[str]) -> str:
            nonlocal found_env
            var_name = match.group(1)
            fallback = match.group(2)
            env_val = env.get(var_name)
            if fallback is not None:
                if env_val is not None and env_val != "":
                    found_env = True
                    return env_val
                return fallback
            if var_name not in env:
                raise ConfigError(f"Missing environment variable '{var_name}' at '{path}'")
            found_env = True
            return env[var_name]

        resolved = _ENV_VAR_RE.sub(_replace, value)
        meta = DefaultValueMeta(from_env=found_env, full_env_ref=False)
        return resolved, meta if is_default_entry else None

    if isinstance(value, list):
        out_list = []
        for idx, item in enumerate(value):
            resolved_item, _ = _resolve_env_in_value(item, env, f"{path}[{idx}]")
            out_list.append(resolved_item)
        return out_list, DefaultValueMeta() if is_default_entry else None

    if isinstance(value, dict):
        out_dict: dict[str, Any] = {}
        for k, v in value.items():
            resolved_v, _ = _resolve_env_in_value(v, env, f"{path}.{k}")
            out_dict[k] = resolved_v
        return out_dict, DefaultValueMeta() if is_default_entry else None

    return value, DefaultValueMeta() if is_default_entry else None


def _resolve_tree(
    node: Any,
    env: Mapping[str, str],
    path: str,
    defaults_meta: dict[str, DefaultValueMeta],
) -> Any:
    if isinstance(node, dict):
        # Do not resolve env vars inside disabled MCP servers or disabled plugins/channels
        if node.get("enabled") is False:
            return dict(node)
        out: dict[str, Any] = {}
        for key, val in node.items():
            child_path = f"{path}.{key}" if path else str(key)
            if key == "defaults" and isinstance(val, dict):
                resolved_defaults: dict[str, Any] = {}
                for dk, dv in val.items():
                    dpath = f"{child_path}.{dk}"
                    rv, meta = _resolve_env_in_value(dv, env, dpath, is_default_entry=True)
                    resolved_defaults[dk] = rv
                    if meta is not None:
                        defaults_meta[dpath] = meta
                out[key] = resolved_defaults
            else:
                out[key] = _resolve_tree(val, env, child_path, defaults_meta)
        return out
    if isinstance(node, list):
        return [_resolve_tree(item, env, f"{path}[{idx}]", defaults_meta) for idx, item in enumerate(node)]
    if isinstance(node, str):
        resolved, _ = _resolve_env_in_value(node, env, path)
        return resolved
    return node


def _load_prompt_text(value: str | None, base_dir: Path, field_name: str) -> str | None:
    if value is None:
        return None
    if value.startswith("file://"):
        rel = value[len("file://") :]
        prompt_path = Path(rel)
        if not prompt_path.is_absolute():
            prompt_path = base_dir / prompt_path
        try:
            return prompt_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Cannot read prompt file '{prompt_path}' for {field_name}: {exc}") from exc
    return value


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8080

    @field_validator("port")
    @classmethod
    def _validate_port(cls, v: int) -> int:
        if not (1 <= v <= 65535):
            raise ValueError("port must be between 1 and 65535")
        return v


class ModelLimitConfig(BaseModel):
    context_window: int | None = None
    max_output_tokens: int | None = None

    @field_validator("context_window", "max_output_tokens")
    @classmethod
    def _validate_positive(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("token limit must be positive")
        return v


class ProviderConfig(BaseModel):
    base_url: str
    api_key: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    timeout: float = 120.0
    max_retries: int = 3
    models: dict[str, ModelLimitConfig] = Field(default_factory=dict)

    @field_validator("timeout", mode="before")
    @classmethod
    def _parse_timeout(cls, v: Any) -> float:
        return parse_duration(v, field_name="provider.timeout")

    @field_validator("max_retries")
    @classmethod
    def _validate_retries(cls, v: int) -> int:
        if v < 0:
            raise ValueError("max_retries must be >= 0")
        return v


class AgentConfig(BaseModel):
    model: str
    fast_model: str | None = None
    system_prompt: str | None = None
    system_prompt_append: str | None = None
    max_iterations: int = 50
    max_concurrency: int = 8
    tool_concurrency: int = 0
    tool_timeout: float = 60.0
    session_ttl: float = 7 * 86400.0
    message_policy: Literal["queue", "merge", "steer"] = "queue"
    cancel_policy: Literal["current", "all"] = "current"

    @field_validator("tool_timeout", mode="before")
    @classmethod
    def _parse_tool_timeout(cls, v: Any) -> float:
        return parse_duration(v, field_name="agent.tool_timeout")

    @field_validator("session_ttl", mode="before")
    @classmethod
    def _parse_session_ttl(cls, v: Any) -> float:
        return parse_duration(v, field_name="agent.session_ttl")

    @field_validator("max_iterations", "tool_concurrency")
    @classmethod
    def _validate_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("must be >= 0")
        return v

    @field_validator("max_concurrency")
    @classmethod
    def _validate_concurrency(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("max_concurrency must be > 0")
        return v


class ContextConfig(BaseModel):
    max_tokens: int | None = None
    compact_threshold: float = 0.8
    compact_target: float = 0.5
    max_tool_result_tokens: int = 8000
    keep_tool_turns: int = 2

    @field_validator("max_tokens", "max_tool_result_tokens")
    @classmethod
    def _validate_positive(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("must be positive")
        return v

    @field_validator("keep_tool_turns")
    @classmethod
    def _validate_keep_turns(cls, v: int) -> int:
        if v < 0:
            raise ValueError("keep_tool_turns must be >= 0")
        return v

    @model_validator(mode="after")
    def _validate_ratios(self) -> "ContextConfig":
        if not (0 < self.compact_target < self.compact_threshold <= 1.0):
            raise ValueError("require 0 < compact_target < compact_threshold <= 1")
        return self


class StorageConfig(BaseModel):
    path: str | None = None
    context_mode: Literal["current", "full"] = "current"
    history_ttl: float = 90 * 86400.0

    @field_validator("history_ttl", mode="before")
    @classmethod
    def _parse_history_ttl(cls, v: Any) -> float:
        return parse_duration(v, field_name="storage.history_ttl")


class ToolOverrideConfig(BaseModel):
    mode: Literal["direct", "dynamic"] | None = None
    description: str | None = None
    description_append: str | None = None
    timeout: float | None = None
    defaults: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timeout", mode="before")
    @classmethod
    def _parse_timeout(cls, v: Any) -> float | None:
        if v is None:
            return None
        return parse_duration(v, field_name="tool.timeout")


class MCPServerConfig(BaseModel):
    enabled: bool = True
    public: bool = True
    mode: Literal["direct", "dynamic"] | None = None
    transport: Literal["stdio", "http"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    timeout: float | None = None
    description: str | None = None
    description_append: str | None = None
    include: list[str] | None = None
    exclude: list[str] = Field(default_factory=list)
    tools: dict[str, ToolOverrideConfig] = Field(default_factory=dict)

    @field_validator("timeout", mode="before")
    @classmethod
    def _parse_timeout(cls, v: Any) -> float | None:
        if v is None:
            return None
        return parse_duration(v, field_name="mcp.server.timeout")

    @model_validator(mode="after")
    def _validate_transport(self) -> "MCPServerConfig":
        if not self.enabled:
            return self
        if self.transport == "stdio" and not self.command:
            raise ValueError("stdio MCP server requires 'command'")
        if self.transport == "http" and not self.url:
            raise ValueError("http MCP server requires 'url'")
        return self


class MCPConfig(BaseModel):
    mode: Literal["direct", "dynamic"] = "dynamic"
    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


class BatchConfig(BaseModel):
    debounce: float | None = None
    max_wait: float | None = None
    max_messages: int | None = None

    @field_validator("debounce", "max_wait", mode="before")
    @classmethod
    def _parse_durations(cls, v: Any) -> float | None:
        if v is None:
            return None
        dur = parse_duration(v, field_name="batch")
        if dur <= 0:
            raise ValueError("batch durations must be > 0")
        return dur

    @field_validator("max_messages")
    @classmethod
    def _validate_max_messages(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("batch.max_messages must be > 0")
        return v


class ChannelConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    enabled: bool = True
    model: str | None = None
    fast_model: str | None = None
    system_prompt: str | None = None
    system_prompt_append: str | None = None
    max_iterations: int | None = None
    session_ttl: float | None = None
    message_policy: Literal["queue", "merge", "steer"] | None = None
    cancel_policy: Literal["current", "all"] | None = None
    mode: Literal["direct", "dynamic"] = "direct"
    include: list[str] | None = None
    exclude: list[str] = Field(default_factory=list)
    extra_tools: list[str] = Field(default_factory=list)
    tools: dict[str, ToolOverrideConfig] = Field(default_factory=dict)
    admin_ids: list[str] = Field(default_factory=list)
    batch: BatchConfig | None = None
    api_keys: list[str] | None = None

    @field_validator("session_ttl", mode="before")
    @classmethod
    def _parse_session_ttl(cls, v: Any) -> float | None:
        if v is None:
            return None
        return parse_duration(v, field_name="channel.session_ttl")

    @field_validator("admin_ids", mode="before")
    @classmethod
    def _coerce_admin_ids(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if not isinstance(v, list):
            raise ValueError("admin_ids must be a list")
        return [str(item) for item in v]

    @field_validator("max_iterations")
    @classmethod
    def _validate_max_iter(cls, v: int | None) -> int | None:
        if v is not None and v < 0:
            raise ValueError("max_iterations must be >= 0")
        return v

    @property
    def extra_settings(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class IotaBotConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    agent: AgentConfig
    context: ContextConfig = Field(default_factory=ContextConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    plugins: dict[str, dict[str, Any]] = Field(default_factory=dict)
    channels: dict[str, ChannelConfig] = Field(default_factory=dict)

    # Non-serialized runtime metadata populated during load_config
    config_dir: Path = Field(default_factory=lambda: Path.cwd(), exclude=True)
    defaults_meta: dict[str, DefaultValueMeta] = Field(default_factory=dict, exclude=True)

    def resolve_models(self, channel_name: str | None = None) -> tuple[str, str]:
        """Resolve (effective_main_model, effective_fast_model) for a channel."""
        ch = self.channels.get(channel_name) if channel_name else None
        main_model = (ch.model if ch and ch.model else None) or self.agent.model
        fast_model = (
            (ch.fast_model if ch and ch.fast_model else None)
            or self.agent.fast_model
            or main_model
        )
        return main_model, fast_model

    def resolve_provider_and_model(self, model_ref: str) -> tuple[str, ProviderConfig, str, ModelLimitConfig | None]:
        provider_name, model_name = split_model_ref(model_ref)
        provider = self.providers.get(provider_name)
        if provider is None:
            raise ConfigError(f"Unknown provider '{provider_name}' in model reference '{model_ref}'")
        limits = provider.models.get(model_name)
        return provider_name, provider, model_name, limits

    def resolve_system_prompt(self, channel_name: str | None = None) -> str:
        """Build effective business system prompt: builtin -> agent -> channel."""
        prompt = BUILTIN_MAIN_PROMPT
        if self.agent.system_prompt is not None:
            prompt = self.agent.system_prompt
        if self.agent.system_prompt_append:
            prompt = f"{prompt}\n\n{self.agent.system_prompt_append}" if prompt else self.agent.system_prompt_append

        ch = self.channels.get(channel_name) if channel_name else None
        if ch is not None:
            if ch.system_prompt is not None:
                prompt = ch.system_prompt
            if ch.system_prompt_append:
                prompt = f"{prompt}\n\n{ch.system_prompt_append}" if prompt else ch.system_prompt_append
        return prompt

    def get_default_meta(self, path: str) -> DefaultValueMeta:
        return self.defaults_meta.get(path, DefaultValueMeta())


def _validate_config(cfg: IotaBotConfig) -> None:
    # 1. Validate provider references
    def _check_model_ref(ref: str, field_name: str) -> None:
        provider_name, _ = split_model_ref(ref, field_name=field_name)
        if provider_name not in cfg.providers:
            raise ConfigError(f"Unknown provider '{provider_name}' referenced by {field_name}")

    _check_model_ref(cfg.agent.model, "agent.model")
    if cfg.agent.fast_model is not None:
        _check_model_ref(cfg.agent.fast_model, "agent.fast_model")

    # 2. Validate plugins section boundaries
    for plugin_name, psettings in cfg.plugins.items():
        if not isinstance(psettings, dict):
            raise ConfigError(f"plugins.{plugin_name} must be a mapping")
        forbidden = _FORBIDDEN_PLUGIN_KEYS.intersection(psettings.keys())
        if forbidden:
            raise ConfigError(
                f"plugins.{plugin_name} cannot define agent/channel fields: {', '.join(sorted(forbidden))}"
            )
        mode = psettings.get("mode")
        if mode is not None and mode not in ("direct", "dynamic"):
            raise ConfigError(f"plugins.{plugin_name}.mode must be 'direct' or 'dynamic'")

    # 3. Validate source names and namespace collisions (MCP servers vs channels)
    seen_sources: dict[str, str] = {}
    for server_name, scfg in cfg.mcp.servers.items():
        validate_source_name(server_name, kind="MCP server")
        if scfg.enabled:
            seen_sources[server_name] = f"mcp.servers.{server_name}"

    for ch_name, ccfg in cfg.channels.items():
        validate_source_name(ch_name, kind="channel")
        if not ccfg.enabled:
            continue
        if ch_name in seen_sources:
            raise ConfigError(
                f"Tool-source name collision: channel '{ch_name}' collides with '{seen_sources[ch_name]}'"
            )
        seen_sources[ch_name] = f"channels.{ch_name}"

        if ccfg.model is not None:
            _check_model_ref(ccfg.model, f"channels.{ch_name}.model")
        if ccfg.fast_model is not None:
            _check_model_ref(ccfg.fast_model, f"channels.{ch_name}.fast_model")

        # Validate extra_tools syntax (exact qualified names source.tool)
        for et in ccfg.extra_tools:
            if "." not in et or "*" in et:
                raise ConfigError(
                    f"Invalid extra_tools entry '{et}' in channels.{ch_name}: must be exact 'source.tool'"
                )

    # 4. Validate inbound api_keys per protocol (non-empty, unique within protocol)
    keys_by_protocol: dict[str, dict[str, str]] = {}
    for ch_name, ccfg in cfg.channels.items():
        if not ccfg.enabled or ccfg.api_keys is None:
            continue
        proto = ccfg.type
        proto_keys = keys_by_protocol.setdefault(proto, {})
        for idx, key in enumerate(ccfg.api_keys):
            if not isinstance(key, str) or not key.strip():
                raise ConfigError(f"Empty api_key at channels.{ch_name}.api_keys[{idx}]")
            if key in proto_keys:
                raise ConfigError(
                    f"Duplicate api_key in protocol '{proto}' across channels '{proto_keys[key]}' and '{ch_name}'"
                )
            proto_keys[key] = ch_name


def load_config_from_dict(
    raw: dict[str, Any],
    *,
    base_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> IotaBotConfig:
    """Resolve environment variables, load prompt files, and validate configuration."""
    effective_env = os.environ if env is None else env
    effective_base = base_dir or Path.cwd()

    defaults_meta: dict[str, DefaultValueMeta] = {}
    resolved = _resolve_tree(raw, effective_env, "", defaults_meta)

    try:
        cfg = IotaBotConfig.model_validate(resolved)
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation failed: {exc}") from exc

    cfg.config_dir = effective_base
    cfg.defaults_meta = defaults_meta

    # Apply standard IOTABOT_* environment overrides for server host/port and DB path
    env_host = effective_env.get("IOTABOT_HOST", "").strip()
    if env_host:
        cfg.server.host = env_host

    env_port = effective_env.get("IOTABOT_PORT", "").strip()
    if env_port:
        try:
            port_val = int(env_port)
        except ValueError as exc:
            raise ConfigError(f"Invalid IOTABOT_PORT '{env_port}': must be an integer") from exc
        if not (1 <= port_val <= 65535):
            raise ConfigError(f"Invalid IOTABOT_PORT '{env_port}': must be between 1 and 65535")
        cfg.server.port = port_val

    env_db = effective_env.get("IOTABOT_DB_PATH", "").strip()
    if env_db:
        cfg.storage.path = env_db
    elif not cfg.storage.path:
        cfg.storage.path = str(default_storage_path(effective_env))

    # Resolve file:// prompts
    cfg.agent.system_prompt = _load_prompt_text(cfg.agent.system_prompt, effective_base, "agent.system_prompt")
    cfg.agent.system_prompt_append = _load_prompt_text(
        cfg.agent.system_prompt_append, effective_base, "agent.system_prompt_append"
    )
    for ch_name, ccfg in cfg.channels.items():
        if not ccfg.enabled:
            continue
        ccfg.system_prompt = _load_prompt_text(
            ccfg.system_prompt, effective_base, f"channels.{ch_name}.system_prompt"
        )
        ccfg.system_prompt_append = _load_prompt_text(
            ccfg.system_prompt_append, effective_base, f"channels.{ch_name}.system_prompt_append"
        )

    _validate_config(cfg)
    return cfg


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the XDG default config path: $XDG_CONFIG_HOME/iotabot/config.yml or ~/.config/iotabot/config.yml."""
    effective_env = os.environ if env is None else env
    xdg = effective_env.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "iotabot" / "config.yml"


def default_storage_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the XDG default SQLite path: $XDG_DATA_HOME/iotabot/data.db or ~/.local/share/iotabot/data.db."""
    effective_env = os.environ if env is None else env
    xdg = effective_env.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "iotabot" / "data.db"


def load_config(path: str | Path, *, env: Mapping[str, str] | None = None) -> IotaBotConfig:
    """Load and validate an IotaBot YAML configuration file."""
    cfg_path = Path(path).expanduser().resolve()
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Cannot read config file '{cfg_path}': {exc}") from exc

    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in '{cfg_path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Config root must be a YAML mapping in '{cfg_path}'")

    return load_config_from_dict(raw, base_dir=cfg_path.parent, env=env)
