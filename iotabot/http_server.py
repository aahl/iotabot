"""Shared Starlette HTTP & WebSocket application assembling health and plugin routes."""

from __future__ import annotations

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute

from iotabot.plugin_manager import PluginManager


def build_asgi_app(plugin_manager: PluginManager) -> Starlette:
    """Assemble the single HTTP/WebSocket listener with /health and all plugin routes."""

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    routes: list[Route | WebSocketRoute] = [Route("/health", health, methods=["GET"])]
    for spec in plugin_manager.http_routes:
        if spec.websocket:
            routes.append(WebSocketRoute(spec.path, spec.endpoint))
        else:
            routes.append(Route(spec.path, spec.endpoint, methods=spec.methods))

    return Starlette(routes=routes)
