"""Command-line interface for iotabot (serve, acp standalone, acp bridge)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from typing import Sequence

import uvicorn

from iotabot.acp_bridge import run_acp_bridge
from iotabot.config import default_config_path, load_config
from iotabot.http_server import build_asgi_app
from iotabot.mcp_client import MCPManager
from iotabot.plugin_manager import PluginManager
from iotabot.plugins.acp import ACPChannel
from iotabot.runtime import Runtime


def _configure_logging(*, stderr_only: bool = False) -> None:
    # Always log to stderr so stdio ACP streams on stdout are never polluted
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stderr,
        force=True,
    )
    # Prevent httpx from logging full request URLs that may embed Telegram bot tokens
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


async def _run_serve(config_path: str) -> None:
    _configure_logging(stderr_only=True)
    cfg = load_config(config_path)
    runtime = Runtime(cfg)
    await runtime.start()

    mcp_mgr = MCPManager(cfg, runtime.registry)
    pm = PluginManager(runtime)
    try:
        pm.discover_and_register()
        await mcp_mgr.start()
        await pm.start_channels_and_tasks(start_background_tasks=True)

        app = build_asgi_app(pm)
        uv_cfg = uvicorn.Config(
            app,
            host=cfg.server.host,
            port=cfg.server.port,
            log_level="info",
        )
        server = uvicorn.Server(uv_cfg)
        await server.serve()
    finally:
        await pm.stop_channels_and_tasks()
        await mcp_mgr.stop()
        await runtime.stop()


async def _run_acp_standalone(config_path: str, channel_name: str) -> None:
    _configure_logging(stderr_only=True)
    cfg = load_config(config_path)
    runtime = Runtime(cfg)
    await runtime.start()

    mcp_mgr = MCPManager(cfg, runtime.registry)
    pm = PluginManager(runtime)
    try:
        pm.discover_and_register(only_channel=channel_name)
        ch = pm.channels.get(channel_name)
        if not isinstance(ch, ACPChannel):
            raise RuntimeError(f"Channel '{channel_name}' is not an ACP channel")
        await mcp_mgr.start()
        await ch.serve_stdio()
    finally:
        await pm.stop_channels_and_tasks()
        await mcp_mgr.stop()
        await runtime.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="iotabot", description="IotaBot lightweight Python agent")
    sub = parser.add_subparsers(dest="command", required=True)
    default_cfg = str(default_config_path())

    serve_p = sub.add_parser("serve", help="Start the persistent IotaBot service")
    serve_p.add_argument(
        "-c",
        "--config",
        default=default_cfg,
        help="Path to YAML configuration file (default: $XDG_CONFIG_HOME/iotabot/config.yml or ~/.config/iotabot/config.yml)",
    )

    acp_p = sub.add_parser("acp", help="Run ACP over stdio (standalone or remote Bridge)")
    acp_p.add_argument(
        "-c",
        "--config",
        default=default_cfg,
        help="Path to YAML configuration file (standalone mode; default: ~/.config/iotabot/config.yml)",
    )
    group = acp_p.add_mutually_exclusive_group(required=True)
    group.add_argument("--channel", help="Configured ACP channel instance name (standalone mode)")
    group.add_argument("--url", help="Remote WebSocket /acp URL (Bridge mode, reads IOTABOT_ACP_KEY)")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            asyncio.run(_run_serve(args.config))
        elif args.command == "acp":
            if args.url:
                _configure_logging(stderr_only=True)
                asyncio.run(run_acp_bridge(args.url))
            else:
                asyncio.run(_run_acp_standalone(args.config, args.channel))
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"iotabot error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
