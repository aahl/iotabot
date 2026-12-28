"""SQLite persistence layer for sessions, archives, and scoped KV stores."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite


@dataclass
class SessionRecord:
    """Persisted effective context for a single (channel_name, session_id)."""

    channel_name: str
    session_id: str
    summary: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    last_usage: dict[str, Any] | None = None
    last_compaction: dict[str, Any] | None = None
    turn_counter: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class ScopedKVStore:
    """Namespace-isolated JSON KV store for a plugin or channel instance."""

    def __init__(self, storage: "Storage", namespace: str) -> None:
        self._storage = storage
        self._namespace = namespace

    async def get(self, key: str, default: Any = None) -> Any:
        return await self._storage.kv_get(self._namespace, key, default)

    async def set(self, key: str, value: Any) -> None:
        await self._storage.kv_set(self._namespace, key, value)

    async def delete(self, key: str) -> None:
        await self._storage.kv_delete(self._namespace, key)


class Storage:
    """Async SQLite backend supporting current/full modes, TTLs, and KV stores."""

    def __init__(
        self,
        path: str = "./data/iotabot.db",
        *,
        context_mode: str = "current",
        history_ttl: float = 90 * 86400.0,
    ) -> None:
        self.path = path
        self.context_mode = context_mode
        self.history_ttl = history_ttl
        self._db: aiosqlite.Connection | None = None

    async def open(self) -> None:
        if self._db is not None:
            return
        db_target = self.path
        if db_target != ":memory:":
            expanded = Path(db_target).expanduser()
            expanded.parent.mkdir(parents=True, exist_ok=True)
            db_target = str(expanded)
        self._db = await aiosqlite.connect(db_target)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA foreign_keys=ON")
        await self._init_schema()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def ping(self, timeout: float = 2.0) -> bool:
        """Check whether the SQLite connection responds within timeout."""
        db = self._db
        if db is None:
            return False

        async def _probe() -> None:
            async with db.execute("SELECT 1") as cursor:
                await cursor.fetchone()

        try:
            await asyncio.wait_for(_probe(), timeout=timeout)
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        return True

    def _require_db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("Storage is not open; call await storage.open() first")
        return self._db

    async def _init_schema(self) -> None:
        db = self._require_db()
        await db.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                channel_name TEXT NOT NULL,
                session_id TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                messages_json TEXT NOT NULL DEFAULT '[]',
                last_usage_json TEXT,
                last_compaction_json TEXT,
                turn_counter INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (channel_name, session_id)
            );

            CREATE TABLE IF NOT EXISTS archives (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_name TEXT NOT NULL,
                session_id TEXT NOT NULL,
                entry_json TEXT NOT NULL,
                archived_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_archives_session
                ON archives (channel_name, session_id, id);
            CREATE INDEX IF NOT EXISTS idx_archives_time
                ON archives (archived_at);

            CREATE TABLE IF NOT EXISTS archive_meta (
                channel_name TEXT NOT NULL,
                session_id TEXT NOT NULL,
                incomplete INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (channel_name, session_id)
            );

            CREATE TABLE IF NOT EXISTS kv_store (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                updated_at REAL NOT NULL,
                expires_at REAL,
                PRIMARY KEY (namespace, key)
            );
            """
        )
        # Migrate databases created before expires_at existed.
        async with db.execute("PRAGMA table_info(kv_store)") as cursor:
            kv_columns = {row[1] for row in await cursor.fetchall()}
        if "expires_at" not in kv_columns:
            await db.execute("ALTER TABLE kv_store ADD COLUMN expires_at REAL")
        await db.commit()

    def plugin_kv(self, plugin_name: str) -> ScopedKVStore:
        return ScopedKVStore(self, f"plugin:{plugin_name}")

    def channel_kv(self, channel_name: str) -> ScopedKVStore:
        return ScopedKVStore(self, f"channel:{channel_name}")

    async def kv_get(self, namespace: str, key: str, default: Any = None) -> Any:
        db = self._require_db()
        async with db.execute(
            "SELECT value_json FROM kv_store WHERE namespace = ? AND key = ?",
            (namespace, key),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return default
        return json.loads(row[0])

    async def kv_set(self, namespace: str, key: str, value: Any) -> None:
        db = self._require_db()
        payload = json.dumps(value, ensure_ascii=False)
        now = time.time()
        await db.execute(
            """
            INSERT INTO kv_store (namespace, key, value_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(namespace, key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at
            """,
            (namespace, key, payload, now),
        )
        await db.commit()

    async def kv_delete(self, namespace: str, key: str) -> None:
        db = self._require_db()
        await db.execute(
            "DELETE FROM kv_store WHERE namespace = ? AND key = ?",
            (namespace, key),
        )
        await db.commit()

    async def kv_get_entry(
        self,
        namespace: str,
        key: str,
        *,
        now: float | None = None,
    ) -> tuple[Any, float | None] | None:
        """Read a KV entry honoring expires_at; lazily delete expired entries."""
        db = self._require_db()
        current = time.time() if now is None else now
        async with db.execute(
            "SELECT value_json, expires_at FROM kv_store WHERE namespace = ? AND key = ?",
            (namespace, key),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        value_json, expires_at = row
        if expires_at is not None and expires_at <= current:
            await db.execute(
                "DELETE FROM kv_store WHERE namespace = ? AND key = ? AND expires_at IS NOT NULL AND expires_at <= ?",
                (namespace, key, current),
            )
            await db.commit()
            return None
        return json.loads(value_json), expires_at

    async def kv_set_entry(
        self,
        namespace: str,
        key: str,
        value_json: str,
        *,
        ttl_seconds: float | None = None,
        now: float | None = None,
    ) -> float | None:
        """Write a pre-encoded JSON KV entry and optional TTL; return expires_at."""
        db = self._require_db()
        current = time.time() if now is None else now
        expires_at = current + ttl_seconds if ttl_seconds is not None and ttl_seconds > 0 else None
        await db.execute(
            """
            INSERT INTO kv_store (namespace, key, value_json, updated_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(namespace, key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at,
                expires_at = excluded.expires_at
            """,
            (namespace, key, value_json, current, expires_at),
        )
        await db.commit()
        return expires_at

    async def kv_delete_entry(
        self,
        namespace: str,
        key: str,
        *,
        now: float | None = None,
    ) -> bool:
        """Delete a KV entry; return True only if an unexpired entry existed."""
        db = self._require_db()
        current = time.time() if now is None else now
        async with db.execute(
            "SELECT expires_at FROM kv_store WHERE namespace = ? AND key = ?",
            (namespace, key),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return False
        expires_at = row[0]
        await db.execute(
            "DELETE FROM kv_store WHERE namespace = ? AND key = ?",
            (namespace, key),
        )
        await db.commit()
        return expires_at is None or expires_at > current

    async def kv_list_entries(
        self,
        namespace: str,
        *,
        prefix: str = "",
        limit: int = 100,
        now: float | None = None,
    ) -> tuple[list[tuple[str, Any, float | None]], bool]:
        """List non-expired KV entries sorted by key; return (entries, truncated)."""
        db = self._require_db()
        current = time.time() if now is None else now
        await db.execute(
            "DELETE FROM kv_store WHERE namespace = ? AND expires_at IS NOT NULL AND expires_at <= ?",
            (namespace, current),
        )
        await db.commit()
        where = "namespace = ? AND (expires_at IS NULL OR expires_at > ?)"
        params: list[Any] = [namespace, current]
        if prefix:
            where += " AND substr(key, 1, ?) = ?"
            params.extend([len(prefix), prefix])
        params.append(limit + 1)
        async with db.execute(
            f"SELECT key, value_json, expires_at FROM kv_store WHERE {where} ORDER BY key ASC LIMIT ?",
            params,
        ) as cursor:
            rows = await cursor.fetchall()
        truncated = len(rows) > limit
        entries = [(str(row[0]), json.loads(row[1]), row[2]) for row in rows[:limit]]
        return entries, truncated

    async def load_session(
        self,
        channel_name: str,
        session_id: str,
        *,
        session_ttl: float = 0.0,
        now: float | None = None,
    ) -> SessionRecord:
        """Load session record; reset effective context if idle past session_ttl."""
        db = self._require_db()
        current_time = time.time() if now is None else now
        async with db.execute(
            """
            SELECT summary, messages_json, last_usage_json, last_compaction_json,
                   turn_counter, created_at, updated_at
            FROM sessions
            WHERE channel_name = ? AND session_id = ?
            """,
            (channel_name, session_id),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            return SessionRecord(
                channel_name=channel_name,
                session_id=session_id,
                created_at=current_time,
                updated_at=current_time,
            )

        summary, messages_json, usage_json, compact_json, turn_counter, created_at, updated_at = row
        if session_ttl > 0 and (current_time - updated_at) > session_ttl:
            # Expired: reset effective context & summary, preserve archive and KV
            record = SessionRecord(
                channel_name=channel_name,
                session_id=session_id,
                created_at=created_at,
                updated_at=current_time,
            )
            await self.save_session(record)
            return record

        return SessionRecord(
            channel_name=channel_name,
            session_id=session_id,
            summary=summary or "",
            messages=json.loads(messages_json) if messages_json else [],
            last_usage=json.loads(usage_json) if usage_json else None,
            last_compaction=json.loads(compact_json) if compact_json else None,
            turn_counter=int(turn_counter or 0),
            created_at=float(created_at),
            updated_at=float(updated_at),
        )

    async def session_exists(self, channel_name: str, session_id: str) -> bool:
        db = self._require_db()
        async with db.execute(
            "SELECT 1 FROM sessions WHERE channel_name = ? AND session_id = ?",
            (channel_name, session_id),
        ) as cursor:
            return (await cursor.fetchone()) is not None

    async def save_session(self, record: SessionRecord) -> None:
        db = self._require_db()
        await db.execute(
            """
            INSERT INTO sessions (
                channel_name, session_id, summary, messages_json,
                last_usage_json, last_compaction_json, turn_counter,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(channel_name, session_id) DO UPDATE SET
                summary = excluded.summary,
                messages_json = excluded.messages_json,
                last_usage_json = excluded.last_usage_json,
                last_compaction_json = excluded.last_compaction_json,
                turn_counter = excluded.turn_counter,
                updated_at = excluded.updated_at
            """,
            (
                record.channel_name,
                record.session_id,
                record.summary,
                json.dumps(record.messages, ensure_ascii=False),
                json.dumps(record.last_usage, ensure_ascii=False) if record.last_usage is not None else None,
                json.dumps(record.last_compaction, ensure_ascii=False)
                if record.last_compaction is not None
                else None,
                record.turn_counter,
                record.created_at,
                record.updated_at,
            ),
        )
        await db.commit()

    async def clear_session(self, channel_name: str, session_id: str) -> SessionRecord:
        """Reset effective context and summaries, retaining session_id, archives, and KV."""
        now = time.time()
        record = SessionRecord(
            channel_name=channel_name,
            session_id=session_id,
            created_at=now,
            updated_at=now,
        )
        await self.save_session(record)
        return record

    async def append_archive(
        self,
        channel_name: str,
        session_id: str,
        entry: dict[str, Any],
        *,
        archived_at: float | None = None,
    ) -> None:
        """Archive a message/tool record when storage.context_mode == 'full'."""
        if self.context_mode != "full":
            return
        db = self._require_db()
        ts = time.time() if archived_at is None else archived_at
        await db.execute(
            """
            INSERT INTO archives (channel_name, session_id, entry_json, archived_at)
            VALUES (?, ?, ?, ?)
            """,
            (channel_name, session_id, json.dumps(entry, ensure_ascii=False), ts),
        )
        await db.execute(
            """
            INSERT OR IGNORE INTO archive_meta (channel_name, session_id, incomplete)
            VALUES (?, ?, 0)
            """,
            (channel_name, session_id),
        )
        await db.commit()

    async def prune_expired_archives(self, *, now: float | None = None) -> int:
        """Delete archive entries older than history_ttl and mark affected sessions incomplete."""
        if self.history_ttl <= 0:
            return 0
        db = self._require_db()
        current_time = time.time() if now is None else now
        cutoff = current_time - self.history_ttl

        async with db.execute(
            "SELECT DISTINCT channel_name, session_id FROM archives WHERE archived_at < ?",
            (cutoff,),
        ) as cursor:
            affected = await cursor.fetchall()

        if not affected:
            return 0

        for ch_name, sid in affected:
            await db.execute(
                """
                INSERT INTO archive_meta (channel_name, session_id, incomplete)
                VALUES (?, ?, 1)
                ON CONFLICT(channel_name, session_id) DO UPDATE SET incomplete = 1
                """,
                (ch_name, sid),
            )

        cursor = await db.execute("DELETE FROM archives WHERE archived_at < ?", (cutoff,))
        await db.commit()
        return cursor.rowcount

    async def get_archive(
        self,
        channel_name: str,
        session_id: str,
        *,
        now: float | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return (entries, is_complete). Complete is False in current mode or if any entries expired."""
        if self.context_mode != "full":
            return [], False
        await self.prune_expired_archives(now=now)
        db = self._require_db()
        async with db.execute(
            "SELECT incomplete FROM archive_meta WHERE channel_name = ? AND session_id = ?",
            (channel_name, session_id),
        ) as cursor:
            meta_row = await cursor.fetchone()
        if meta_row is None:
            return [], False
        incomplete = bool(meta_row[0])

        async with db.execute(
            """
            SELECT entry_json FROM archives
            WHERE channel_name = ? AND session_id = ?
            ORDER BY id ASC
            """,
            (channel_name, session_id),
        ) as cursor:
            rows = await cursor.fetchall()
        entries = [json.loads(r[0]) for r in rows]
        return entries, (not incomplete)
