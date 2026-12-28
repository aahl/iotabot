"""Shared Starlette HTTP & WebSocket application assembling health and plugin routes."""

from __future__ import annotations

from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute

from iotabot.plugin_manager import PluginManager


def build_asgi_app(plugin_manager: PluginManager) -> Starlette:
    """Assemble the single HTTP/WebSocket listener with /health and all plugin routes."""

    async def health(request: Request) -> JSONResponse:
        db_ok = await plugin_manager.runtime.storage.ping(timeout=2.0)
        channels: dict[str, Any] = {}
        for name, instance in plugin_manager.channels.items():
            snapshot = getattr(instance, "health_snapshot", None)
            if callable(snapshot):
                try:
                    channels[name] = snapshot()
                except Exception:
                    channels[name] = {"error": "snapshot_failed"}
        return JSONResponse(
            {
                "status": "ok" if db_ok else "degraded",
                "database": "ok" if db_ok else "unavailable",
                "channels": channels,
            },
            status_code=200 if db_ok else 503,
        )

    routes: list[Route | WebSocketRoute] = [Route("/health", health, methods=["GET"])]
    for spec in plugin_manager.http_routes:
        if spec.websocket:
            routes.append(WebSocketRoute(spec.path, spec.endpoint))
        else:
            routes.append(Route(spec.path, spec.endpoint, methods=spec.methods))

    return Starlette(routes=routes)
