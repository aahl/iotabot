"""Plugin discovery, single-registration lifecycle, rollback, and channel instantiation."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from iotabot.config import IotaBotConfig, validate_source_name
from iotabot.errors import ConfigError, PluginError
from iotabot.runtime import ChannelRuntime, Runtime
from iotabot.storage import ScopedKVStore
from iotabot.tools import RegisteredTool, ToolHandler, ToolScope

logger = logging.getLogger(__name__)

ChannelFactory = Callable[[ChannelRuntime], Any]
BackgroundTaskFn = Callable[[], Awaitable[None]]


@dataclass
class HttpRouteSpec:
    path: str
    methods: list[str]
    endpoint: Any
    websocket: bool = False
    owner_plugin: str = ""


class PluginContext:
    """Registration scope passed once to a plugin's register(plugin) function."""

    def __init__(
        self,
        *,
        plugin_name: str,
        settings: dict[str, Any],
        state: ScopedKVStore,
        manager: "PluginManager",
    ) -> None:
        self.name = plugin_name
        self.settings = settings
        self.state = state
        self._manager = manager
        self._registered_channel_types: list[str] = []
        self._registered_routes: list[tuple[str, tuple[str, ...], bool]] = []
        self._registered_tasks: list[tuple[str, BackgroundTaskFn]] = []
        self._registered_tool_source: bool = False

    @property
    def storage(self):
        """Shared storage for plugin tools that need channel-scoped namespaces."""
        return self._manager.runtime.storage

    def channel(self, channel_type: str, factory: ChannelFactory) -> None:
        self._manager._register_channel_type(self.name, channel_type, factory)
        self._registered_channel_types.append(channel_type)

    def tool(
        self,
        name: str,
        handler: ToolHandler,
        *,
        description: str = "",
        input_schema: dict[str, Any] | None = None,
        timeout: float | None = None,
        public: bool | None = None,
    ) -> None:
        """Register a plugin tool under this plugin's source name.

        ``public`` defaults to the plugin setting ``public`` (default true). A
        non-public tool is hidden unless a channel or conversation ``include``
        explicitly matches it.
        """
        validate_source_name(self.name, kind="plugin tool source")
        if not self._registered_tool_source:
            self._manager.runtime.registry.register_source(
                self.name,
                owner=f"plugin:{self.name}",
                description=str(self.settings.get("description") or self.name),
            )
            self._registered_tool_source = True
        if public is None:
            raw_public = self.settings.get("public", True)
            if isinstance(raw_public, bool):
                public = raw_public
            else:
                public = str(raw_public).strip().lower() not in ("0", "false", "no", "off")
        mode = str(self.settings.get("mode") or "direct")
        self._manager.runtime.registry.register_tool(
            RegisteredTool(
                source=self.name,
                name=name,
                description=description,
                input_schema=input_schema or {"type": "object", "properties": {}},
                handler=handler,
                scope=ToolScope.GLOBAL_PLUGIN,
                mode=mode,
                public=bool(public),
                tool_timeout=timeout,
            )
        )

    def http_route(self, path: str, endpoint: Any, *, methods: list[str] | None = None) -> None:
        m_list = [m.upper() for m in (methods or ["GET"])]
        self._manager._register_route(
            HttpRouteSpec(path=path, methods=m_list, endpoint=endpoint, websocket=False, owner_plugin=self.name)
        )
        self._registered_routes.append((path, tuple(m_list), False))

    def websocket_route(self, path: str, endpoint: Any) -> None:
        self._manager._register_route(
            HttpRouteSpec(path=path, methods=["WS"], endpoint=endpoint, websocket=True, owner_plugin=self.name)
        )
        self._registered_routes.append((path, ("WS",), True))

    def background_task(self, fn: BackgroundTaskFn) -> None:
        self._manager._register_background_task(self.name, fn)
        self._registered_tasks.append((self.name, fn))


@dataclass
class _DiscoveredPlugin:
    name: str
    path: Path
    is_builtin: bool
    is_package: bool


class PluginManager:
    """Discovers built-in and external plugins, registers them once, and instantiates channels."""

    def __init__(
        self,
        runtime: Runtime,
        *,
        builtin_dir: Path | None = None,
        external_dir: Path | None = None,
    ) -> None:
        self.runtime = runtime
        self.config: IotaBotConfig = runtime.config
        self.builtin_dir = builtin_dir or (Path(__file__).parent / "plugins")
        if external_dir is not None:
            self.external_dir = external_dir
        else:
            env_plugins_dir = os.environ.get("IOTABOT_PLUGINS_DIR", "").strip()
            self.external_dir = (
                Path(env_plugins_dir).expanduser().resolve()
                if env_plugins_dir
                else (self.config.config_dir / "plugins")
            )

        self.channel_factories: dict[str, tuple[str, ChannelFactory]] = {}  # type -> (plugin_name, factory)
        self.channels: dict[str, Any] = {}  # instance_name -> channel instance
        self.http_routes: list[HttpRouteSpec] = []
        self._route_keys: dict[tuple[str, str, bool], str] = {}
        self.background_tasks: list[tuple[str, BackgroundTaskFn]] = []
        self._running_tasks: list[asyncio.Task[None]] = []
        self.loaded_plugins: set[str] = set()
        self.failed_plugins: dict[str, str] = {}

    def _discover_dir(self, directory: Path, *, is_builtin: bool) -> list[_DiscoveredPlugin]:
        if not directory.exists() or not directory.is_dir():
            return []
        found: list[_DiscoveredPlugin] = []
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            if entry.name.startswith("_") or entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix == ".py":
                found.append(
                    _DiscoveredPlugin(name=entry.stem, path=entry, is_builtin=is_builtin, is_package=False)
                )
            elif entry.is_dir() and (entry / "__init__.py").is_file():
                found.append(
                    _DiscoveredPlugin(
                        name=entry.name,
                        path=entry / "__init__.py",
                        is_builtin=is_builtin,
                        is_package=True,
                    )
                )
        return found

    def discover_and_register(
        self,
        *,
        only_channel: str | None = None,
    ) -> None:
        """Discover plugins, skip disabled before import, register once, and build channel instances."""
        builtins = self._discover_dir(self.builtin_dir, is_builtin=True)
        externals = self._discover_dir(self.external_dir, is_builtin=False)

        builtin_names = {p.name for p in builtins}
        for ext in externals:
            if ext.name in builtin_names:
                raise ConfigError(
                    f"External plugin '{ext.name}' collides with built-in plugin '{ext.name}'; shadowing is forbidden"
                )

        # Check which channels we need to instantiate
        enabled_channels = {
            name: ccfg
            for name, ccfg in self.config.channels.items()
            if ccfg.enabled and (only_channel is None or name == only_channel)
        }
        if only_channel is not None and only_channel not in enabled_channels:
            raise ConfigError(f"Channel '{only_channel}' not found or disabled in configuration")

        # Load plugins
        for disc in builtins + externals:
            psettings = dict(self.config.plugins.get(disc.name) or {})
            if psettings.get("enabled") is False:
                # Skip BEFORE import per spec
                logger.info("Skipping disabled plugin '%s' before import.", disc.name)
                continue

            # In standalone single-channel mode (e.g. standalone ACP), load only built-in plugins
            # or plugins needed; still safe to load enabled plugins unless skipped.
            ctx = PluginContext(
                plugin_name=disc.name,
                settings=psettings,
                state=self.runtime.storage.plugin_kv(disc.name),
                manager=self,
            )
            try:
                module = self._import_plugin(disc)
                register_fn = getattr(module, "register", None)
                if not callable(register_fn):
                    raise PluginError(f"Plugin '{disc.name}' does not export a callable register(plugin)")
                register_fn(ctx)
                self.loaded_plugins.add(disc.name)
            except Exception as exc:
                self._rollback_plugin(ctx)
                self.failed_plugins[disc.name] = str(exc)
                if disc.is_builtin:
                    raise PluginError(f"Built-in plugin '{disc.name}' failed to load: {exc}") from exc
                logger.error("External plugin '%s' failed to load and was rolled back: %s", disc.name, exc)

        # Instantiate configured channels
        for ch_name, ccfg in enabled_channels.items():
            entry = self.channel_factories.get(ccfg.type)
            if entry is None:
                raise ConfigError(
                    f"Channel '{ch_name}' references unknown or failed channel type '{ccfg.type}'"
                )
            _, factory = entry
            ch_rt = self.runtime.channel_runtime(ch_name)
            instance = factory(ch_rt)
            self.channels[ch_name] = instance

        # Validate that every channel's extra_tools references an existing tool provider/source
        known_sources = set(self.config.mcp.servers.keys()) | set(self.channels.keys()) | self.loaded_plugins
        for ch_name, ccfg in enabled_channels.items():
            for et in ccfg.extra_tools:
                src = et.split(".", 1)[0]
                if src not in known_sources:
                    raise ConfigError(
                        f"Channel '{ch_name}' extra_tools references missing provider '{src}' in '{et}'"
                    )

    def _import_plugin(self, disc: _DiscoveredPlugin) -> Any:
        if disc.is_builtin:
            mod_name = f"iotabot.plugins.{disc.name}"
            if mod_name in sys.modules:
                return sys.modules[mod_name]
            return importlib.import_module(mod_name)

        mod_name = f"iotabot_ext_plugin_{disc.name}"
        spec = importlib.util.spec_from_file_location(
            mod_name,
            disc.path,
            submodule_search_locations=[str(disc.path.parent)] if disc.is_package else None,
        )
        if spec is None or spec.loader is None:
            raise PluginError(f"Cannot create module spec for '{disc.path}'")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
        return module

    def _register_channel_type(self, plugin_name: str, channel_type: str, factory: ChannelFactory) -> None:
        if channel_type in self.channel_factories:
            owner, _ = self.channel_factories[channel_type]
            raise PluginError(
                f"Duplicate channel type '{channel_type}' from plugin '{plugin_name}' (already registered by '{owner}')"
            )
        self.channel_factories[channel_type] = (plugin_name, factory)

    def _register_route(self, spec: HttpRouteSpec) -> None:
        for m in spec.methods:
            key = (spec.path, m, spec.websocket)
            if key in self._route_keys:
                raise PluginError(
                    f"Conflicting HTTP route {m} {spec.path} from plugin '{spec.owner_plugin}' "
                    f"(already registered by '{self._route_keys[key]}')"
                )
        for m in spec.methods:
            self._route_keys[(spec.path, m, spec.websocket)] = spec.owner_plugin
        self.http_routes.append(spec)

    def _register_background_task(self, plugin_name: str, fn: BackgroundTaskFn) -> None:
        self.background_tasks.append((plugin_name, fn))

    def _rollback_plugin(self, ctx: PluginContext) -> None:
        # 1. Tools & source
        self.runtime.registry.unregister_by_owner(f"plugin:{ctx.name}")
        # 2. Channel types
        for ct in ctx._registered_channel_types:
            if self.channel_factories.get(ct, ("", None))[0] == ctx.name:
                self.channel_factories.pop(ct, None)
        # 3. HTTP routes
        self.http_routes = [r for r in self.http_routes if r.owner_plugin != ctx.name]
        for k in [k for k, owner in self._route_keys.items() if owner == ctx.name]:
            del self._route_keys[k]
        # 4. Background tasks
        self.background_tasks = [(p, fn) for p, fn in self.background_tasks if p != ctx.name]

    async def start_channels_and_tasks(self, *, start_background_tasks: bool = True) -> None:
        for ch_name, inst in self.channels.items():
            start_fn = getattr(inst, "start", None)
            if callable(start_fn):
                res = start_fn()
                if asyncio.iscoroutine(res):
                    await res

        if start_background_tasks:
            for plugin_name, fn in self.background_tasks:
                self._running_tasks.append(asyncio.create_task(fn(), name=f"plugin:{plugin_name}"))

    async def stop_channels_and_tasks(self) -> None:
        for task in self._running_tasks:
            task.cancel()
        if self._running_tasks:
            await asyncio.gather(*self._running_tasks, return_exceptions=True)
        self._running_tasks.clear()

        for ch_name, inst in self.channels.items():
            stop_fn = getattr(inst, "stop", None)
            if callable(stop_fn):
                try:
                    res = stop_fn()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception as exc:
                    logger.warning("Error stopping channel '%s': %s", ch_name, exc)
