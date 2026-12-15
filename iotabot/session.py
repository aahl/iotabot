"""Session scheduling, concurrency control, message policies, and cancellation."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from iotabot.errors import SessionBusyError

SessionKey = tuple[str, str]


@dataclass
class PendingSubmission:
    """One queued or steered input submitted to a session."""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    event_queue: asyncio.Queue[dict[str, Any] | None] = field(default_factory=asyncio.Queue)
    done_future: asyncio.Future[Any] = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    steered_into_active: bool = False


class SessionSlot:
    """Manages active run, queue, steer buffer, and cancellation for one session."""

    def __init__(self, key: SessionKey) -> None:
        self.key = key
        self.active_task: asyncio.Task[Any] | None = None
        self.active_cancel_event: asyncio.Event | None = None
        self.active_run_id: str | None = None
        self.accepting_steer: bool = False
        self.queue: deque[PendingSubmission] = deque()
        self.steer_buffer: deque[PendingSubmission] = deque()
        self.worker_task: asyncio.Task[Any] | None = None
        self.on_cancel_all_callbacks: list[Callable[[], Any]] = []

    @property
    def is_busy(self) -> bool:
        return self.active_task is not None and not self.active_task.done()

    def drain_steered(self) -> list[PendingSubmission]:
        """Collect all pending steer submissions before the next main-model call."""
        items: list[PendingSubmission] = []
        while self.steer_buffer:
            items.append(self.steer_buffer.popleft())
        return items


class SessionScheduler:
    """Coordinates per-session ordering and global max_concurrency slots."""

    def __init__(self, max_concurrency: int = 8) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._slots: dict[SessionKey, SessionSlot] = {}
        self._cancel_hooks: dict[SessionKey, list[Callable[[], Any]]] = {}

    def get_slot(self, channel_name: str, session_id: str) -> SessionSlot:
        key = (channel_name, session_id)
        slot = self._slots.get(key)
        if slot is None:
            slot = SessionSlot(key)
            self._slots[key] = slot
        return slot

    def is_busy(self, channel_name: str, session_id: str) -> bool:
        slot = self._slots.get((channel_name, session_id))
        return slot.is_busy if slot is not None else False

    def register_cancel_all_hook(
        self, channel_name: str, session_id: str, hook: Callable[[], Any]
    ) -> None:
        """Register a hook invoked when cancel_policy == 'all' cancels this session."""
        key = (channel_name, session_id)
        self._cancel_hooks.setdefault(key, []).append(hook)

    def ensure_not_busy(self, channel_name: str, session_id: str, operation: str = "operation") -> None:
        if self.is_busy(channel_name, session_id):
            raise SessionBusyError(f"Cannot {operation} session '{session_id}' while a run is active")

    async def acquire_global_slot(self) -> None:
        await self._semaphore.acquire()

    def release_global_slot(self) -> None:
        self._semaphore.release()

    def submit(
        self,
        channel_name: str,
        session_id: str,
        *,
        content: str,
        metadata: dict[str, Any] | None,
        message_policy: str,
        runner: Callable[[list[PendingSubmission], asyncio.Event, SessionSlot], Awaitable[Any]],
    ) -> PendingSubmission:
        """Submit a request to a session according to message_policy."""
        slot = self.get_slot(channel_name, session_id)
        sub = PendingSubmission(content=content, metadata=dict(metadata or {}))

        if message_policy == "steer" and slot.is_busy and slot.accepting_steer:
            sub.steered_into_active = True
            slot.steer_buffer.append(sub)
            return sub

        slot.queue.append(sub)
        if slot.worker_task is None or slot.worker_task.done():
            slot.worker_task = asyncio.create_task(
                self._run_session_loop(slot, message_policy, runner)
            )
        return sub

    async def _run_session_loop(
        self,
        slot: SessionSlot,
        message_policy: str,
        runner: Callable[[list[PendingSubmission], asyncio.Event, SessionSlot], Awaitable[Any]],
    ) -> None:
        try:
            while slot.queue or slot.steer_buffer:
                # Re-queue any steer items that arrived after final answer began
                while slot.steer_buffer:
                    leftover = slot.steer_buffer.popleft()
                    leftover.steered_into_active = False
                    slot.queue.appendleft(leftover)

                if not slot.queue:
                    break

                if message_policy == "merge":
                    batch: list[PendingSubmission] = []
                    while slot.queue:
                        batch.append(slot.queue.popleft())
                else:
                    batch = [slot.queue.popleft()]

                cancel_event = asyncio.Event()
                slot.active_cancel_event = cancel_event
                slot.accepting_steer = (message_policy == "steer")

                async def _execute_one(b: list[PendingSubmission], ce: asyncio.Event) -> Any:
                    # Wait for global concurrency slot ONLY when ready to execute this session
                    async with self._semaphore:
                        return await runner(b, ce, slot)

                task = asyncio.create_task(_execute_one(batch, cancel_event))
                slot.active_task = task
                try:
                    result = await task
                    for item in batch:
                        if not item.done_future.done():
                            item.done_future.set_result(result)
                except asyncio.CancelledError:
                    for item in batch:
                        if not item.done_future.done():
                            item.done_future.cancel()
                except Exception as exc:
                    for item in batch:
                        if not item.done_future.done():
                            item.done_future.set_exception(exc)
                finally:
                    slot.active_task = None
                    slot.active_cancel_event = None
                    slot.active_run_id = None
                    slot.accepting_steer = False
        finally:
            if not slot.queue and not slot.steer_buffer:
                slot.worker_task = None

    async def cancel(
        self,
        channel_name: str,
        session_id: str,
        *,
        cancel_policy: str = "current",
    ) -> bool:
        """Cancel active run (and queued items if cancel_policy == 'all')."""
        key = (channel_name, session_id)
        slot = self._slots.get(key)
        cancelled_any = False

        if cancel_policy == "all":
            if slot is not None:
                while slot.queue:
                    dropped = slot.queue.popleft()
                    cancelled_any = True
                    if not dropped.done_future.done():
                        dropped.done_future.cancel()
                    dropped.event_queue.put_nowait(None)
                while slot.steer_buffer:
                    dropped = slot.steer_buffer.popleft()
                    cancelled_any = True
                    if not dropped.done_future.done():
                        dropped.done_future.cancel()
                    dropped.event_queue.put_nowait(None)
            for hook in self._cancel_hooks.get(key, []):
                res = hook()
                if asyncio.iscoroutine(res):
                    await res

        if slot is not None and slot.active_task is not None and not slot.active_task.done():
            cancelled_any = True
            if slot.active_cancel_event is not None:
                slot.active_cancel_event.set()
            slot.active_task.cancel()
            try:
                await slot.active_task
            except (asyncio.CancelledError, Exception):
                pass

        return cancelled_any
