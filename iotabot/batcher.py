"""Generic in-memory message batcher for channel plugins."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Generic, TypeVar

from iotabot.config import BatchConfig

T = TypeVar("T")


@dataclass
class _GroupBuffer(Generic[T]):
    items: list[T] = field(default_factory=list)
    debounce_handle: asyncio.TimerHandle | None = None
    max_wait_handle: asyncio.TimerHandle | None = None


class Batcher(Generic[T]):
    """Groups raw incoming items per key with debounce, max_wait, max_messages, and explicit flush.

    Pending buffers live in memory only and consume no agent concurrency slots.
    """

    def __init__(
        self,
        config: BatchConfig | None,
        on_flush: Callable[[str, list[T]], Awaitable[Any]],
    ) -> None:
        self._config = config
        self._on_flush = on_flush
        self._groups: dict[str, _GroupBuffer[T]] = {}
        self._flush_tasks: set[asyncio.Task[Any]] = set()

    def add(self, group_key: str, item: T) -> None:
        """Add an item to a group. If batching is disabled, flush immediately."""
        if self._config is None:
            self._schedule_callback(group_key, [item])
            return

        buf = self._groups.get(group_key)
        is_first = buf is None or len(buf.items) == 0
        if buf is None:
            buf = _GroupBuffer()
            self._groups[group_key] = buf

        buf.items.append(item)

        # 1. max_messages fires immediately
        if self._config.max_messages is not None and len(buf.items) >= self._config.max_messages:
            self._fire_group(group_key)
            return

        loop = asyncio.get_running_loop()

        # 2. debounce resets on every arrival
        if self._config.debounce is not None:
            if buf.debounce_handle is not None:
                buf.debounce_handle.cancel()
            buf.debounce_handle = loop.call_later(
                self._config.debounce,
                self._fire_group,
                group_key,
            )

        # 3. max_wait starts on the first item and is never reset by later arrivals
        if is_first and self._config.max_wait is not None:
            buf.max_wait_handle = loop.call_later(
                self._config.max_wait,
                self._fire_group,
                group_key,
            )

    def flush(self, group_key: str, item: T | None = None) -> bool:
        """Explicitly append optional triggering item and flush only this group once."""
        buf = self._groups.get(group_key)
        items: list[T] = []
        if buf is not None:
            self._cancel_timers(buf)
            items = list(buf.items)
            del self._groups[group_key]
        if item is not None:
            items.append(item)
        if not items:
            return False
        self._schedule_callback(group_key, items)
        return True

    def clear(self, group_key: str) -> list[T]:
        """Discard pending unsubmitted items for a group and cancel its timers."""
        buf = self._groups.pop(group_key, None)
        if buf is None:
            return []
        self._cancel_timers(buf)
        return list(buf.items)

    def clear_all(self) -> None:
        for key in list(self._groups.keys()):
            self.clear(key)

    def pending_count(self, group_key: str) -> int:
        buf = self._groups.get(group_key)
        return len(buf.items) if buf else 0

    def _fire_group(self, group_key: str) -> None:
        buf = self._groups.pop(group_key, None)
        if buf is None or not buf.items:
            return
        self._cancel_timers(buf)
        self._schedule_callback(group_key, list(buf.items))

    def _cancel_timers(self, buf: _GroupBuffer[T]) -> None:
        if buf.debounce_handle is not None:
            buf.debounce_handle.cancel()
            buf.debounce_handle = None
        if buf.max_wait_handle is not None:
            buf.max_wait_handle.cancel()
            buf.max_wait_handle = None

    def _schedule_callback(self, group_key: str, items: list[T]) -> None:
        task = asyncio.create_task(self._on_flush(group_key, items))
        self._flush_tasks.add(task)
        task.add_done_callback(self._flush_tasks.discard)

    async def wait_idle(self) -> None:
        if self._flush_tasks:
            await asyncio.gather(*list(self._flush_tasks), return_exceptions=True)
