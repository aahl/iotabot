"""Administrator slash-command parsing and execution helpers."""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from iotabot.errors import SessionBusyError
from iotabot.runtime import ChannelRuntime

CustomCommandHandler = Callable[[str, str, str], Awaitable[str | None]]


def parse_slash_command(text: str | None) -> tuple[str, str] | None:
    """Return (command_name_lower, arg_text) if text starts with '/', else None."""
    if not text:
        return None
    stripped = text.strip()
    if not stripped.startswith("/") or len(stripped) < 2:
        return None
    parts = stripped.split(None, 1)
    cmd_token = parts[0][1:]
    # Strip @bot_username suffix in Telegram group commands (e.g. /clear@mybot)
    if "@" in cmd_token:
        cmd_token = cmd_token.split("@", 1)[0]
    if not cmd_token:
        return None
    args = parts[1].strip() if len(parts) > 1 else ""
    return cmd_token.lower(), args


async def handle_admin_command(
    ch_runtime: ChannelRuntime,
    *,
    sender_id: str | int | None,
    session_id: str,
    text: str,
    on_clear: Callable[[str], Any] | None = None,
    custom_commands: dict[str, CustomCommandHandler] | None = None,
) -> tuple[bool, str | None]:
    """Handle any slash command before batching/queuing.

    Returns (was_slash_command, reply_text).
    All slash commands (including custom ones) are admin-only and never enter model history.
    """
    parsed = parse_slash_command(text)
    if parsed is None:
        return False, None

    cmd, args = parsed
    if not ch_runtime.is_admin(sender_id):
        return True, "Unauthorized: slash commands are restricted to configured administrators."

    if cmd == "context":
        info = await ch_runtime.context(session_id)
        return True, (
            f"Context: ~{info['estimated_tokens']} / {info['effective_budget']} tokens "
            f"(trigger {info['compact_trigger']}, messages={info['message_count']}, "
            f"summary={'yes' if info['has_summary'] else 'no'})"
        )

    if cmd == "compact":
        try:
            res = await ch_runtime.compact(session_id)
            return True, (
                f"Compacted: {res['tokens_before']} -> {res['tokens_after']} tokens "
                f"(steps: {', '.join(res['steps']) or 'none'})"
            )
        except SessionBusyError:
            return True, "Session is currently busy; cannot compact right now."

    if cmd in ("clear", "new"):
        try:
            await ch_runtime.clear(session_id)
            if on_clear is not None:
                on_clear(session_id)
            return True, "Session context cleared."
        except SessionBusyError:
            return True, "Session is currently busy; cannot clear right now."

    if cmd == "stop":
        cancelled = await ch_runtime.cancel(session_id)
        return True, "Stopped active run." if cancelled else "No active run to stop."

    if custom_commands and cmd in custom_commands:
        reply = await custom_commands[cmd](session_id, cmd, args)
        return True, reply

    return True, f"Unknown command: /{cmd}"
