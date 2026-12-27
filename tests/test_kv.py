"""Tests for built-in channel-scoped KV tools and TTL storage."""

from __future__ import annotations

import sqlite3

import pytest

from iotabot.config import load_config_from_dict
from iotabot.errors import PluginError, ToolError
from iotabot.plugin_manager import PluginManager
from iotabot.runtime import Runtime
from iotabot.storage import Storage
from iotabot.tools import ToolCallContext


def _config(*, plugins=None, max_value_bytes=None):
    kv_settings = dict(plugins or {})
    if max_value_bytes is not None:
        kv_settings["max_value_bytes"] = max_value_bytes
    return load_config_from_dict(
        {
            "providers": {"p": {"base_url": "http://x"}},
            "agent": {"model": "p/main"},
            "storage": {"path": ":memory:"},
            "plugins": {"kv": kv_settings} if kv_settings else {},
            "channels": {
                "chan": {"type": "api", "api_keys": ["k1"], "include": ["kv.*"]},
                "chan2": {"type": "api", "api_keys": ["k4"], "include": ["kv.*"]},
                "ro": {"type": "api", "api_keys": ["k2"], "include": ["kv.get", "kv.list"]},
                "strict": {"type": "api", "api_keys": ["k3"]},
            },
        },
        env={},
    )


async def _start_runtime(*, plugins=None, max_value_bytes=None):
    cfg = _config(plugins=plugins, max_value_bytes=max_value_bytes)
    rt = Runtime(cfg)
    await rt.start()
    pm = PluginManager(rt)
    pm.discover_and_register()
    return rt, pm


async def _call(rt, channel, name, args, *, session_id=None):
    resolved = rt.registry.resolve_for_caller(channel)
    rtool = resolved[("kv", name)]
    ctx = ToolCallContext(channel_name=channel, session_id=session_id)
    raw, _ = await rt.registry.execute_resolved(rtool, args, ctx)
    return raw


async def _expect_invalid(rt, channel, name, args):
    with pytest.raises(ToolError) as exc_info:
        await _call(rt, channel, name, args)
    assert exc_info.value.code == "invalid_arguments"


async def test_kv_crud_json_types_listing_and_isolation():
    rt, _ = await _start_runtime()
    try:
        # Permissions: kv tools are non-public by default.
        assert set(rt.registry.resolve_for_caller("strict")) == set()
        ro_tools = {k for k in rt.registry.resolve_for_caller("ro") if k[0] == "kv"}
        assert ro_tools == {("kv", "get"), ("kv", "list")}

        values = {
            "obj": {"a": [1, 2, True, None]},
            "str": "hello",
            "num": 12.5,
            "bool": False,
            "null": None,
        }
        for key, value in values.items():
            res = await _call(rt, "chan", "set", {"key": key, "value": value})
            assert res == {"ok": True, "key": key, "expires_at": None}
            got = await _call(rt, "chan", "get", {"key": key})
            assert got == {"found": True, "value": value, "expires_at": None}

        assert await _call(rt, "chan", "get", {"key": "missing"}) == {"found": False}

        # Lexicographic order, prefix filtering, limit/truncated, values flag.
        for key in ("b", "a", "c", "aa"):
            await _call(rt, "chan", "set", {"key": key, "value": key})
        listed = await _call(rt, "chan", "list", {})
        assert listed == {"keys": ["a", "aa", "b", "bool", "c", "null", "num", "obj", "str"], "truncated": False}
        prefixed = await _call(rt, "chan", "list", {"prefix": "a", "limit": 1})
        assert prefixed == {"keys": ["a"], "truncated": True}
        with_values = await _call(rt, "chan", "list", {"prefix": "a", "values": True})
        assert with_values["truncated"] is False
        assert {e["key"]: e["value"] for e in with_values["entries"]} == {"a": "a", "aa": "aa"}
        assert all(e["expires_at"] is None for e in with_values["entries"])

        # Literal prefix matching (must not interpret SQL LIKE wildcards % or _) and null prefix.
        await _call(rt, "chan", "set", {"key": "p%1", "value": 1})
        await _call(rt, "chan", "set", {"key": "px1", "value": 2})
        await _call(rt, "chan", "set", {"key": "p_1", "value": 3})
        assert await _call(rt, "chan", "list", {"prefix": "p%"}) == {"keys": ["p%1"], "truncated": False}
        assert await _call(rt, "chan", "list", {"prefix": "p_"}) == {"keys": ["p_1"], "truncated": False}
        null_prefix = await _call(rt, "chan", "list", {"prefix": None})
        assert "p%1" in null_prefix["keys"] and "p_1" in null_prefix["keys"]
        for k in ("p%1", "px1", "p_1"):
            await _call(rt, "chan", "del", {"key": k})

        # Delete semantics.
        assert await _call(rt, "chan", "del", {"key": "a"}) == {"deleted": True}
        assert await _call(rt, "chan", "del", {"key": "a"}) == {"deleted": False}

        # Isolation between channels and from internal channel state.
        await rt.storage.channel_kv("chan").set("update_offset", 77)
        await _call(rt, "chan", "set", {"key": "shared", "value": "chan-value"})
        await _call(rt, "chan2", "set", {"key": "shared", "value": "chan2-value"})
        assert await _call(rt, "chan", "get", {"key": "shared"}) == {
            "found": True,
            "value": "chan-value",
            "expires_at": None,
        }
        assert await _call(rt, "chan2", "get", {"key": "shared"}) == {
            "found": True,
            "value": "chan2-value",
            "expires_at": None,
        }
        assert await _call(rt, "ro", "get", {"key": "shared"}) == {"found": False}
        assert "shared" not in (await _call(rt, "ro", "list", {}))["keys"]
        assert "update_offset" not in (await _call(rt, "chan", "list", {}))["keys"]
        assert await rt.storage.channel_kv("chan").get("update_offset") == 77

        # Works without a session ID (stateless request).
        assert await _call(rt, "chan", "get", {"key": "str"}, session_id=None) == {
            "found": True,
            "value": "hello",
            "expires_at": None,
        }
    finally:
        await rt.stop()


async def test_kv_ttl_set_overwrite_and_expiry():
    rt, _ = await _start_runtime()
    try:
        res = await _call(rt, "chan", "set", {"key": "temp", "value": {"x": 1}, "ttl": "5m"})
        assert res["expires_at"] is not None and res["expires_at"].endswith("+00:00")
        got = await _call(rt, "chan", "get", {"key": "temp"})
        assert got["found"] is True and got["expires_at"] == res["expires_at"]

        # Overwriting without ttl clears expiry.
        res = await _call(rt, "chan", "set", {"key": "temp", "value": {"x": 2}})
        assert res["expires_at"] is None
        assert (await _call(rt, "chan", "get", {"key": "temp"}))["expires_at"] is None

        # Null and zero durations also clear expiry.
        for ttl in (None, 0, "0", "0s"):
            res = await _call(rt, "chan", "set", {"key": "temp", "value": 1, "ttl": ttl})
            assert res["expires_at"] is None

        # Decimal duration string accepted; positive integer seconds accepted.
        res = await _call(rt, "chan", "set", {"key": "dec", "value": 1, "ttl": "0.5s"})
        assert res["expires_at"] is not None
        res = await _call(rt, "chan", "set", {"key": "sec", "value": 1, "ttl": 60})
        assert res["expires_at"] is not None

        # Expiry logic and lazy deletion with controlled clock.
        st = rt.storage
        ns = "kv:expiry"
        exp = await st.kv_set_entry(ns, "k", '"v"', ttl_seconds=10, now=1000.0)
        assert exp == 1010.0
        assert await st.kv_get_entry(ns, "k", now=1005.0) == ("v", 1010.0)
        assert await st.kv_get_entry(ns, "k", now=1010.0) is None
        assert await st.kv_get_entry(ns, "k", now=1005.0) is None  # deleted lazily

        exp = await st.kv_set_entry(ns, "del_me", '"v"', ttl_seconds=10, now=1000.0)
        assert exp == 1010.0
        assert await st.kv_delete_entry(ns, "del_me", now=1010.0) is False
        assert await st.kv_get_entry(ns, "del_me", now=1005.0) is None

        await st.kv_set_entry(ns, "a_live", '"a"', now=1000.0)
        await st.kv_set_entry(ns, "b_expired", '"b"', ttl_seconds=5, now=1000.0)
        await st.kv_set_entry(ns, "c_live", '"c"', now=1000.0)
        entries, truncated = await st.kv_list_entries(ns, limit=10, now=1006.0)
        assert [key for key, _, _ in entries] == ["a_live", "c_live"]
        assert truncated is False
        entries, truncated = await st.kv_list_entries(ns, limit=1, now=1006.0)
        assert [key for key, _, _ in entries] == ["a_live"]
        assert truncated is True
    finally:
        await rt.stop()


async def test_kv_validation_limits_and_nan():
    rt, _ = await _start_runtime(max_value_bytes=32)
    try:
        for bad_key in ("", "   ", "a\x00b", "a\nb", "x" * 201):
            await _expect_invalid(rt, "chan", "set", {"key": bad_key, "value": 1})
            await _expect_invalid(rt, "chan", "get", {"key": bad_key})

        for bad_ttl in (True, 1.0, 1.5, -1, "", "  ", "1.5", "abc", 10**400):
            await _expect_invalid(rt, "chan", "set", {"key": "k", "value": 1, "ttl": bad_ttl})

        for bad_limit in (0, 1001, 1.0, "10", True):
            await _expect_invalid(rt, "chan", "list", {"limit": bad_limit})
        await _expect_invalid(rt, "chan", "list", {"values": "yes"})
        await _expect_invalid(rt, "chan", "list", {"prefix": 5})
        await _expect_invalid(rt, "chan", "list", {"prefix": "x" * 201})
        await _expect_invalid(rt, "chan", "list", {"prefix": "a\nb"})

        # Value size boundary for max_value_bytes=32.
        # JSON-encoded string adds two quotes.
        res = await _call(rt, "chan", "set", {"key": "edge", "value": "a" * 30})
        assert res["ok"] is True
        await _call(rt, "chan", "set", {"key": "keep", "value": "old"})
        await _expect_invalid(rt, "chan", "set", {"key": "keep", "value": "b" * 31})
        # Failed oversized write leaves existing value untouched.
        assert await _call(rt, "chan", "get", {"key": "keep"}) == {
            "found": True,
            "value": "old",
            "expires_at": None,
        }

        # Non-finite numbers are rejected at any nesting depth.
        for bad_value in (float("nan"), float("inf"), float("-inf"), {"x": [float("nan")]}):
            await _expect_invalid(rt, "chan", "set", {"key": "n", "value": bad_value})
            assert await _call(rt, "chan", "get", {"key": "n"}) == {"found": False}
    finally:
        await rt.stop()


async def test_kv_plugin_config_validation():
    for plugins in (
        {"max_value_bytes": 0},
        {"max_value_bytes": -1},
        {"max_value_bytes": True},
        {"max_value_bytes": "1024"},
        {"public": 123},
    ):
        cfg = _config(plugins=plugins)
        rt = Runtime(cfg)
        await rt.start()
        try:
            pm = PluginManager(rt)
            with pytest.raises(PluginError):
                pm.discover_and_register()
        finally:
            await rt.stop()

    rt, _ = await _start_runtime(plugins={"public": True})
    try:
        assert ("kv", "get") in rt.registry.resolve_for_caller("strict")
    finally:
        await rt.stop()


async def test_kv_storage_migration_from_old_schema(tmp_path):
    db_path = tmp_path / "old.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE kv_store (
            namespace TEXT NOT NULL,
            key TEXT NOT NULL,
            value_json TEXT NOT NULL,
            updated_at REAL NOT NULL,
            PRIMARY KEY (namespace, key)
        )
        """
    )
    conn.execute(
        "INSERT INTO kv_store (namespace, key, value_json, updated_at) VALUES (?, ?, ?, ?)",
        ("channel:old", "update_offset", "123", 100.0),
    )
    conn.commit()
    conn.close()

    st = Storage(str(db_path))
    await st.open()
    try:
        async with st._require_db().execute("PRAGMA table_info(kv_store)") as cur:
            cols = {row[1] for row in await cur.fetchall()}
        assert "expires_at" in cols
        assert await st.kv_get("channel:old", "update_offset") == 123
        # Re-open is idempotent.
        await st.close()
        await st.open()
        async with st._require_db().execute("PRAGMA table_info(kv_store)") as cur:
            cols2 = {row[1] for row in await cur.fetchall()}
        assert "expires_at" in cols2
        assert await st.kv_get("channel:old", "update_offset") == 123
    finally:
        await st.close()
