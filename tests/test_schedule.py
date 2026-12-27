"""Tests for the built-in cron schedule channel plugin."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from iotabot.config import load_config_from_dict
from iotabot.errors import ConfigError
from iotabot.llm import LLMResponse, ToolCallSpec
from iotabot.plugin_manager import PluginManager
from iotabot.plugins.schedule import CronSchedule, ScheduleChannel
from iotabot.runtime import RunResult, Runtime
from iotabot.tools import RegisteredTool, ToolScope


class FakeLLM:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    async def complete(
        self,
        *,
        provider,
        model,
        messages,
        tools=None,
        temperature=None,
        max_tokens=None,
        stream=False,
        on_text_delta=None,
        on_retry=None,
        cancel_event=None,
    ) -> LLMResponse:
        rec = {"model": model, "messages": [dict(m) for m in messages], "tools": tools}
        self.calls.append(rec)
        return await self.handler(rec)


def _base_config(channels):
    return {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": channels,
    }


def test_cron_next_after_and_postfix_semantics():
    tz = ZoneInfo("Asia/Shanghai")
    sched = CronSchedule.parse("*/15 9-10 * * 1-5")

    assert sched.next_after(datetime(2026, 12, 25, 9, 7, 30, tzinfo=tz), tz) == datetime(
        2026, 12, 25, 9, 15, tzinfo=tz
    )
    # Friday after the 10:45 slot skips the weekend to Monday 09:00
    assert sched.next_after(datetime(2026, 12, 25, 10, 45, tzinfo=tz), tz) == datetime(
        2026, 12, 28, 9, 0, tzinfo=tz
    )

    # When both day-of-month and weekday are restricted, cron matches either one
    either = CronSchedule.parse("0 0 13 * 5")
    assert either.next_after(datetime(2026, 12, 1, 0, 0, tzinfo=tz), tz) == datetime(
        2026, 12, 4, 0, 0, tzinfo=tz
    )
    assert either.next_after(datetime(2026, 12, 13, 0, 0, tzinfo=tz), tz) == datetime(
        2026, 12, 18, 0, 0, tzinfo=tz
    )

    # Month/weekday names and Sunday as 7
    named = CronSchedule.parse("0 8 * JAN SUN")
    nxt = named.next_after(datetime(2026, 12, 25, 12, 0, tzinfo=tz), tz)
    assert (nxt.year, nxt.month, nxt.day, nxt.hour, nxt.minute) == (2027, 1, 3, 8, 0)
    assert nxt.weekday() == 6
    seven = CronSchedule.parse("0 8 * * 7")
    assert seven.next_after(datetime(2026, 12, 25, 12, 0, tzinfo=tz), tz) == datetime(
        2026, 12, 27, 8, 0, tzinfo=tz
    )
    # Day-of-week steps expand over 0-7, then normalize 7 -> 0
    assert CronSchedule.parse("0 8 * * 1/2").weekdays == (0, 1, 3, 5)
    assert CronSchedule.parse("0 8 * * 5-7").weekdays == (0, 5, 6)

    with pytest.raises(ValueError):
        sched.next_after(datetime(2026, 12, 25, 9, 0), tz)  # naive datetime


def test_cron_dst_spring_forward_and_fall_back():
    tz = ZoneInfo("America/New_York")

    # 2026-03-08 02:00 jumps to 03:00: 02:30 does not exist and must be skipped
    spring = CronSchedule.parse("30 2 * * *")
    nxt = spring.next_after(datetime(2026, 3, 8, 1, 0, tzinfo=tz), tz)
    assert nxt == datetime(2026, 3, 9, 2, 30, tzinfo=tz)

    # 2026-11-01 01:00-01:59 repeats: fires at fold=0, and from fold=1 never returns past fold=0
    fall = CronSchedule.parse("30 1 * * *")
    first = fall.next_after(datetime(2026, 11, 1, 0, 30, tzinfo=tz), tz)
    assert first == datetime(2026, 11, 1, 1, 30, tzinfo=tz, fold=0)
    assert first.utcoffset() == timedelta(hours=-4)

    from_fold1 = fall.next_after(datetime(2026, 11, 1, 1, 15, tzinfo=tz, fold=1), tz)
    assert from_fold1 == datetime(2026, 11, 2, 1, 30, tzinfo=tz)


@pytest.mark.parametrize(
    "bad",
    [
        "* * * *",
        "* * * * * *",
        "60 * * * *",
        "* 24 * * *",
        "* * 0 * *",
        "* * * 13 *",
        "* * * * 8",
        "*/0 * * * *",
        "abc * * * *",
        "1,,2 * * * *",
    ],
)
def test_cron_rejects_invalid_expressions(bad):
    with pytest.raises(ValueError):
        CronSchedule.parse(bad)


def test_schedule_channel_validates_settings():
    raw = _base_config(
        {
            "no_cron": {"type": "schedule", "prompt": "x"},
            "bad_cron": {"type": "schedule", "cron": "61 * * * *", "prompt": "x"},
            "unmatchable_cron": {"type": "schedule", "cron": "0 0 31 2 *", "prompt": "x"},
            "no_prompt": {"type": "schedule", "cron": "* * * * *"},
            "bad_prompt": {"type": "schedule", "cron": "* * * * *", "prompt": 123},
            "bad_tz_type": {"type": "schedule", "cron": "* * * * *", "prompt": "x", "timezone": 8},
            "bad_tz": {
                "type": "schedule",
                "cron": "* * * * *",
                "prompt": "x",
                "timezone": "Not/AZone",
            },
            "bad_session": {
                "type": "schedule",
                "cron": "* * * * *",
                "prompt": "x",
                "session_id": True,
            },
            "ok": {"type": "schedule", "cron": "* * * * *", "prompt": "x", "session_id": ""},
            "trimmed": {
                "type": "schedule",
                "cron": "* * * * *",
                "prompt": "x",
                "timezone": "  Asia/Shanghai  ",
                "session_id": "  daily  ",
            },
        }
    )
    cfg = load_config_from_dict(raw, env={})
    rt = Runtime(cfg)
    for name in (
        "no_cron",
        "bad_cron",
        "unmatchable_cron",
        "no_prompt",
        "bad_prompt",
        "bad_tz",
        "bad_tz_type",
        "bad_session",
    ):
        with pytest.raises(ConfigError):
            ScheduleChannel(rt.channel_runtime(name))
    ok = ScheduleChannel(rt.channel_runtime("ok"))
    assert ok.session_id is None
    trimmed = ScheduleChannel(rt.channel_runtime("trimmed"))
    assert getattr(trimmed.timezone, "key", None) == "Asia/Shanghai"
    assert trimmed.session_id == "daily"


def test_schedule_channel_default_timezone(monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    cfg = load_config_from_dict(
        _base_config(
            {
                "omitted": {"type": "schedule", "cron": "0 8 * * *", "prompt": "x"},
                "empty": {"type": "schedule", "cron": "0 8 * * *", "prompt": "x", "timezone": ""},
            }
        ),
        env={},
    )
    rt = Runtime(cfg)
    for name in ("omitted", "empty"):
        ch = ScheduleChannel(rt.channel_runtime(name))
        assert getattr(ch.timezone, "key", None) == "Asia/Tokyo"


async def test_schedule_channel_stateless_and_stateful_sessions():
    raw = _base_config(
        {
            "stateless_job": {
                "type": "schedule",
                "cron": "0 8 * * *",
                "timezone": "Asia/Shanghai",
                "prompt": "Run stateless",
            },
            "stateful_job": {
                "type": "schedule",
                "cron": "0 8 * * *",
                "timezone": "Asia/Shanghai",
                "prompt": "Run stateful",
                "session_id": "daily",
            },
        }
    )
    cfg = load_config_from_dict(raw, env={})
    llm = FakeLLM(lambda rec: asyncio.sleep(0, result=LLMResponse(content=f"summary-{len(llm.calls)}")))
    rt = Runtime(cfg, llm_client=llm)
    await rt.start()
    try:
        pm = PluginManager(rt)
        pm.discover_and_register()
        stateless = pm.channels["stateless_job"]
        stateful = pm.channels["stateful_job"]
        assert isinstance(stateless, ScheduleChannel)
        assert isinstance(stateful, ScheduleChannel)

        fire = datetime(2026, 12, 25, 8, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
        await stateless.run_once(fire)
        await stateless.run_once(fire)
        # Stateless runs do not accumulate context or persist a session
        assert len(llm.calls[0]["messages"]) == len(llm.calls[1]["messages"])
        assert all(m["role"] != "assistant" for m in llm.calls[1]["messages"])
        assert not await rt.storage.session_exists("stateless_job", "daily")

        await stateful.run_once(fire)
        await stateful.run_once(fire)
        # Configured session_id reuses the same session with prior context
        assert await rt.storage.session_exists("stateful_job", "daily")
        assert len(llm.calls[3]["messages"]) > len(llm.calls[2]["messages"])

        last = await stateless.runtime.state.get("last_run")
        assert last["scheduled_for"] == fire.isoformat()
        assert last["status"] == "completed"
        assert last["text"].startswith("summary-")
    finally:
        await rt.stop()


async def test_schedule_channel_runs_tools_with_interaction_context():
    raw = _base_config(
        {
            "job": {
                "type": "schedule",
                "cron": "0 8 * * *",
                "timezone": "Asia/Shanghai",
                "prompt": "send the report",
                "include": ["notify.*"],
            }
        }
    )
    cfg = load_config_from_dict(raw, env={})
    step = {"n": 0}

    async def handler(rec):
        step["n"] += 1
        if step["n"] == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCallSpec(id="t1", name="notify__send", arguments_json='{"text":"hello group"}')
                ]
            )
        return LLMResponse(content="done")

    llm = FakeLLM(handler)
    rt = Runtime(cfg, llm_client=llm)
    await rt.start()
    try:
        received = []

        async def send_handler(args, ctx):
            received.append({"args": args, "interaction": ctx.interaction, "session_id": ctx.session_id})
            return {"ok": True}

        rt.registry.register_source("notify", owner="test")
        rt.registry.register_tool(
            RegisteredTool(
                source="notify",
                name="send",
                description="Send a notification",
                input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                handler=send_handler,
                scope=ToolScope.GLOBAL_PLUGIN,
            )
        )

        ch = ScheduleChannel(rt.channel_runtime("job"))
        fire = datetime(2026, 12, 25, 8, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
        await ch.run_once(fire)

        assert len(received) == 1
        assert received[0]["args"] == {"text": "hello group"}
        assert received[0]["session_id"] is None
        interaction = received[0]["interaction"]
        assert interaction == {
            "channel": "job",
            "cron": "0 8 * * *",
            "scheduled_for": fire.isoformat(),
        }
    finally:
        await rt.stop()


async def test_schedule_channel_start_and_stop_loop():
    raw = _base_config(
        {
            "job": {
                "type": "schedule",
                "cron": "0 8 * * *",
                "prompt": "tick",
            }
        }
    )
    cfg = load_config_from_dict(raw, env={})
    llm = FakeLLM(lambda rec: asyncio.sleep(0, result=LLMResponse(content="ok")))
    rt = Runtime(cfg, llm_client=llm)
    await rt.start()
    try:
        ch = ScheduleChannel(rt.channel_runtime("job"))
        ch.cron.next_after = lambda after, tz: after + timedelta(milliseconds=25)  # type: ignore[method-assign]
        await ch.start()
        await asyncio.sleep(0.12)
        await ch.stop()
        assert ch._task is None
        assert len(llm.calls) >= 1
        assert (await ch.runtime.state.get("last_run"))["status"] == "completed"
    finally:
        await rt.stop()


async def test_schedule_channel_error_and_shutdown_cancel():
    raw = _base_config(
        {
            "job": {
                "type": "schedule",
                "cron": "0 8 * * 1/2",
                "prompt": "run",
                "session_id": "svc",
            }
        }
    )
    cfg = load_config_from_dict(raw, env={})
    rt = Runtime(cfg)
    await rt.start()
    try:
        ch = ScheduleChannel(rt.channel_runtime("job"))
        fire = datetime(2026, 12, 25, 8, 0, tzinfo=ZoneInfo("Asia/Shanghai"))

        async def boom(**kwargs):
            raise RuntimeError("boom")

        ch.runtime.complete = boom  # type: ignore[method-assign]
        await ch.run_once(fire)
        last = await ch.runtime.state.get("last_run")
        assert last["status"] == "error"
        assert last["iterations"] == 0
        assert last["text"] == ""
        assert "boom" in last["error"]

        cancelled = []

        async def hang(**kwargs):
            await asyncio.sleep(60)

        async def record_cancel(session_id):
            cancelled.append(session_id)
            return True

        await ch.runtime.state.delete("last_run")
        ch.runtime.complete = hang  # type: ignore[method-assign]
        ch.runtime.cancel = record_cancel  # type: ignore[method-assign]
        ch.cron.next_after = lambda after, tz: after + timedelta(milliseconds=20)  # type: ignore[method-assign]
        await ch.start()
        for _ in range(50):
            if ch._running:
                break
            await asyncio.sleep(0.01)
        assert ch._running is True
        await ch.stop()
        assert cancelled == ["svc"]
        assert await ch.runtime.state.get("last_run") is None

        # Non-shutdown cancelled RunResult is recorded in last_run
        ch._stop_event.clear()

        async def return_cancelled(**kwargs):
            return RunResult(
                run_id="r1",
                text="partial",
                iterations=1,
                duration=0.2,
                usage={},
                status="cancelled",
                error="cancelled externally",
            )

        ch.runtime.complete = return_cancelled  # type: ignore[method-assign]
        await ch.run_once(fire)
        last = await ch.runtime.state.get("last_run")
        assert last["status"] == "cancelled"
        assert last["iterations"] == 1
        assert last["text"] == "partial"
        assert last["error"] == "cancelled externally"

        # State persistence failure does not propagate out of run_once
        async def fail_set(key, value):
            raise RuntimeError("db locked")

        ch.runtime.state.set = fail_set  # type: ignore[method-assign]
        await ch.run_once(fire)
    finally:
        await rt.stop()
