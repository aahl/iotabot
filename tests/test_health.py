"""Tests for deep health checks and channel health snapshots."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from iotabot.config import load_config_from_dict
from iotabot.http_server import build_asgi_app
from iotabot.plugin_manager import PluginManager
from iotabot.runtime import Runtime
from iotabot.storage import Storage


async def test_health_reports_database_state_and_channel_snapshot():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
    }
    cfg = load_config_from_dict(raw, env={})
    rt = Runtime(cfg)
    await rt.start()
    try:
        pm = PluginManager(rt)
        pm.channels["dummy"] = type(
            "Dummy",
            (),
            {"health_snapshot": lambda self: {"type": "dummy", "ok": True}},
        )()
        app = build_asgi_app(pm)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            assert resp.json() == {
                "status": "ok",
                "database": "ok",
                "channels": {"dummy": {"type": "dummy", "ok": True}},
            }

            async def unhealthy(timeout: float = 2.0) -> bool:
                return False

            rt.storage.ping = unhealthy  # type: ignore[method-assign]
            resp = await client.get("/health")
            assert resp.status_code == 503
            data = resp.json()
            assert data["status"] == "degraded"
            assert data["database"] == "unavailable"
            assert data["channels"]["dummy"]["ok"] is True
    finally:
        await rt.stop()


async def test_storage_ping_times_out_when_database_worker_hangs():
    st = Storage(":memory:")

    class HangingCursor:
        async def __aenter__(self):
            await asyncio.sleep(10)

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def fetchone(self):
            return None

    class HangingDB:
        def execute(self, sql):
            return HangingCursor()

    st._db = HangingDB()  # type: ignore[assignment]
    assert await st.ping(timeout=0.05) is False


async def test_storage_ping_succeeds_on_open_database():
    st = Storage(":memory:")
    await st.open()
    try:
        assert await st.ping(timeout=1.0) is True
    finally:
        await st.close()
    assert await st.ping() is False
