"""Built-in scheduled task channel plugin triggered by cron expressions."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from iotabot.errors import ConfigError
from iotabot.plugin_manager import PluginContext
from iotabot.runtime import ChannelRuntime

logger = logging.getLogger(__name__)

_MONTH_NAMES = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_DOW_NAMES = {
    "SUN": 0,
    "MON": 1,
    "TUE": 2,
    "WED": 3,
    "THU": 4,
    "FRI": 5,
    "SAT": 6,
}


def _parse_atom(token: str, *, lo: int, hi: int, names: dict[str, int] | None = None) -> int:
    token = token.strip()
    if names:
        named = names.get(token.upper())
        if named is not None:
            return named
    if not token.isdigit():
        raise ValueError(f"invalid value '{token}'")
    value = int(token)
    if value < lo or value > hi:
        raise ValueError(f"value {value} out of range {lo}-{hi}")
    return value


def _parse_field(
    raw: str,
    *,
    lo: int,
    hi: int,
    names: dict[str, int] | None = None,
    normalize: Callable[[int], int] | None = None,
) -> tuple[int, ...]:
    if not raw.strip():
        raise ValueError("empty field")
    values: set[int] = set()
    for item in raw.split(","):
        token = item.strip()
        if not token:
            raise ValueError("empty list item")
        base = token
        step = 1
        has_step = "/" in token
        if has_step:
            base, step_text = token.split("/", 1)
            if not step_text.strip().isdigit() or int(step_text) <= 0:
                raise ValueError(f"invalid step '{step_text}'")
            step = int(step_text)
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            start_text, end_text = base.split("-", 1)
            start = _parse_atom(start_text, lo=lo, hi=hi, names=names)
            end = _parse_atom(end_text, lo=lo, hi=hi, names=names)
            if start > end:
                raise ValueError(f"range start {start} is greater than end {end}")
        else:
            start = _parse_atom(base, lo=lo, hi=hi, names=names)
            end = hi if has_step else start
        for value in range(start, end + 1, step):
            if normalize is not None:
                value = normalize(value)
            values.add(value)
    if not values:
        raise ValueError("field has no values")
    return tuple(sorted(values))


class CronSchedule:
    """Minimal 5-field cron expression (minute hour day month weekday)."""

    def __init__(
        self,
        expression: str,
        *,
        minutes: tuple[int, ...],
        hours: tuple[int, ...],
        days: tuple[int, ...],
        months: tuple[int, ...],
        weekdays: tuple[int, ...],
        dom_restricted: bool,
        dow_restricted: bool,
    ) -> None:
        self.expression = expression
        self.minutes = minutes
        self.hours = hours
        self.days = days
        self.months = months
        self.weekdays = weekdays
        self.dom_restricted = dom_restricted
        self.dow_restricted = dow_restricted

    @classmethod
    def parse(cls, expression: str) -> "CronSchedule":
        if not isinstance(expression, str):
            raise ValueError("cron expression must be a string")
        text = expression.strip()
        fields = text.split()
        if len(fields) != 5:
            raise ValueError("expected 5 fields: minute hour day month weekday")
        minute_f, hour_f, day_f, month_f, dow_f = fields
        minutes = _parse_field(minute_f, lo=0, hi=59)
        hours = _parse_field(hour_f, lo=0, hi=23)
        days = _parse_field(day_f, lo=1, hi=31)
        months = _parse_field(month_f, lo=1, hi=12, names=_MONTH_NAMES)
        weekdays = _parse_field(
            dow_f,
            lo=0,
            hi=7,
            names=_DOW_NAMES,
            normalize=lambda v: 0 if v == 7 else v,
        )
        return cls(
            text,
            minutes=minutes,
            hours=hours,
            days=days,
            months=months,
            weekdays=weekdays,
            dom_restricted=day_f != "*",
            dow_restricted=dow_f != "*",
        )

    def _day_matches(self, year: int, month: int, day: int) -> bool:
        dom_ok = day in self.days
        # Python: Monday=0..Sunday=6; cron: Sunday=0..Saturday=6
        cron_dow = (datetime(year, month, day).weekday() + 1) % 7
        dow_ok = cron_dow in self.weekdays
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        if self.dom_restricted:
            return dom_ok
        if self.dow_restricted:
            return dow_ok
        return True

    def next_after(self, after: datetime, tz: tzinfo) -> datetime:
        """Return the first matching time strictly after ``after`` in ``tz``."""
        if after.tzinfo is None:
            raise ValueError("after must be timezone-aware")
        after_utc = after.astimezone(timezone.utc)
        local = after.astimezone(tz)
        cursor = local.replace(second=0, microsecond=0) + timedelta(minutes=1)
        start_date = cursor.date()
        for offset in range(366 * 8 + 1):
            day = start_date + timedelta(days=offset)
            if day.month not in self.months:
                continue
            if not self._day_matches(day.year, day.month, day.day):
                continue
            for hour in self.hours:
                if day == start_date and hour < cursor.hour:
                    continue
                for minute in self.minutes:
                    if day == start_date and hour == cursor.hour and minute < cursor.minute:
                        continue
                    candidate = datetime(day.year, day.month, day.day, hour, minute, tzinfo=tz)
                    candidate_utc = candidate.astimezone(timezone.utc)
                    roundtrip = candidate_utc.astimezone(tz)
                    if (
                        roundtrip.year,
                        roundtrip.month,
                        roundtrip.day,
                        roundtrip.hour,
                        roundtrip.minute,
                    ) != (day.year, day.month, day.day, hour, minute):
                        # Skip nonexistent local times (DST spring-forward gaps)
                        continue
                    if candidate_utc <= after_utc:
                        # Never return a past/equal instant (e.g. during DST fall-back fold=1)
                        continue
                    return candidate
        raise ValueError("cron expression has no occurrence within 8 years")


def _resolve_default_timezone() -> tzinfo:
    """Resolve default timezone: valid TZ env, system IANA zone, then local fixed offset."""
    candidates: list[str] = []
    tz_env = os.environ.get("TZ", "").strip()
    if tz_env:
        name = tz_env[1:] if tz_env.startswith(":") else tz_env
        if name and not name.startswith("/"):
            candidates.append(name)
    try:
        text = Path("/etc/timezone").read_text(encoding="utf-8").strip()
        if text:
            candidates.append(text.splitlines()[0].strip())
    except OSError:
        pass
    try:
        target = os.path.realpath("/etc/localtime")
        marker = "zoneinfo/"
        if marker in target:
            candidates.append(target.split(marker, 1)[1])
    except OSError:
        pass
    for name in candidates:
        if not name:
            continue
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError):
            continue
    return datetime.now().astimezone().tzinfo or timezone.utc


class ScheduleChannel:
    """One configured type: schedule channel instance (one cron-triggered job)."""

    def __init__(self, runtime: ChannelRuntime) -> None:
        self.runtime = runtime
        self.name = runtime.channel_name
        settings = runtime.settings

        raw_cron = settings.get("cron")
        if not isinstance(raw_cron, str) or not raw_cron.strip():
            raise ConfigError(f"Schedule channel '{self.name}' requires a 'cron' expression")
        try:
            self.cron = CronSchedule.parse(raw_cron)
        except ValueError as exc:
            raise ConfigError(f"Invalid cron expression for schedule channel '{self.name}': {exc}") from exc

        raw_prompt = settings.get("prompt")
        if not isinstance(raw_prompt, str) or not raw_prompt.strip():
            raise ConfigError(f"Schedule channel '{self.name}' requires a non-empty string 'prompt'")
        self.prompt = raw_prompt

        raw_tz = settings.get("timezone")
        if raw_tz is not None and not isinstance(raw_tz, str):
            raise ConfigError(f"Invalid timezone for schedule channel '{self.name}': expected a string")
        if isinstance(raw_tz, str) and raw_tz.strip():
            try:
                self.timezone: tzinfo = ZoneInfo(raw_tz.strip())
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ConfigError(f"Invalid timezone '{raw_tz}' for schedule channel '{self.name}'") from exc
        else:
            self.timezone = _resolve_default_timezone()

        raw_session = settings.get("session_id")
        if raw_session is None:
            self.session_id: str | None = None
        elif isinstance(raw_session, str):
            self.session_id = raw_session.strip() or None
        else:
            raise ConfigError(
                f"Schedule channel '{self.name}' session_id must be a non-empty string or omitted"
            )

        # Fail startup synchronously for syntactically valid expressions that never match.
        try:
            self.cron.next_after(datetime.now(self.timezone), self.timezone)
        except ValueError as exc:
            raise ConfigError(f"Invalid cron expression for schedule channel '{self.name}': {exc}") from exc

        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._running = False

    def health_snapshot(self) -> dict[str, Any]:
        return {
            "type": "schedule",
            "running": bool(self._task is not None and not self._task.done()),
            "cron": self.cron.expression,
            "timezone": str(self.timezone),
        }

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name=f"schedule:{self.name}")

    async def stop(self) -> None:
        self._stop_event.set()
        task = self._task
        self._task = None
        was_running = self._running
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        # Only cancel the underlying session when this channel actually had a task running.
        if task is not None and self.session_id is not None and was_running:
            try:
                await self.runtime.cancel(self.session_id)
            except Exception as exc:
                logger.warning(
                    "Schedule channel '%s' failed to cancel session '%s': %s",
                    self.name,
                    self.session_id,
                    exc,
                )

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            now = datetime.now(self.timezone)
            try:
                fire_at = self.cron.next_after(now, self.timezone)
            except Exception as exc:
                logger.error("Schedule channel '%s' cannot compute next run: %s", self.name, exc)
                return
            delay = max(0.0, (fire_at - now).total_seconds())
            logger.info(
                "Schedule channel '%s' next run at %s (in %.0fs)",
                self.name,
                fire_at.isoformat(),
                delay,
            )
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                return
            except asyncio.TimeoutError:
                pass
            if self._stop_event.is_set():
                return
            await self.run_once(fire_at)

    async def _save_last_run(self, payload: dict[str, object]) -> None:
        if self._stop_event.is_set():
            return
        try:
            await self.runtime.state.set("last_run", payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Schedule channel '%s' failed to persist last_run: %s", self.name, exc)

    async def run_once(self, scheduled_for: datetime | None = None) -> None:
        fire_at = scheduled_for or datetime.now(self.timezone)
        interaction = {
            "channel": self.name,
            "cron": self.cron.expression,
            "scheduled_for": fire_at.isoformat(),
        }
        started_at = datetime.now(self.timezone)
        t0 = time.monotonic()
        self._running = True
        try:
            try:
                res = await self.runtime.complete(
                    content=self.prompt,
                    session_id=self.session_id,
                    interaction=interaction,
                    stream=False,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                elapsed = time.monotonic() - t0
                logger.warning("Schedule channel '%s' run failed: %s", self.name, exc)
                await self._save_last_run(
                    {
                        "scheduled_for": fire_at.isoformat(),
                        "started_at": started_at.isoformat(),
                        "elapsed": round(elapsed, 3),
                        "status": "error",
                        "iterations": 0,
                        "text": "",
                        "error": str(exc)[:500],
                    }
                )
                return
        finally:
            self._running = False

        elapsed = time.monotonic() - t0
        if self._stop_event.is_set():
            return
        logger.info(
            "Schedule channel '%s' scheduled_for=%s session=%s status=%s iterations=%d text=%s",
            self.name,
            fire_at.isoformat(),
            self.session_id,
            res.status,
            res.iterations,
            res.text[:200],
        )
        await self._save_last_run(
            {
                "scheduled_for": fire_at.isoformat(),
                "started_at": started_at.isoformat(),
                "elapsed": round(elapsed, 3),
                "status": res.status,
                "iterations": res.iterations,
                "text": res.text[:200],
                "error": (res.error or "")[:500] if res.status in ("error", "cancelled") else None,
            }
        )


def register(plugin: PluginContext) -> None:
    """Register the built-in 'schedule' channel type once per process."""
    plugin.channel("schedule", lambda ch_rt: ScheduleChannel(ch_rt))
