import asyncio
import json
from typing import Any
import httpx
import pytest

from iotabot.config import load_config_from_dict
from iotabot.http_server import build_asgi_app
from iotabot.llm import LLMResponse, LLMUsage, ToolCallSpec
from iotabot.plugin_manager import PluginManager
from iotabot.plugins.telegram import TelegramChannel
from iotabot.runtime import Runtime
from iotabot.tools import RegisteredTool, ToolScope


class FakeLLM:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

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
        rec = {"model": model, "messages": messages, "tools": tools, "stream": stream}
        self.calls.append(rec)
        resp = await self.handler(rec)
        if stream and on_text_delta and resp.content:
            await on_text_delta(resp.content)
        return resp


class FakeTelegramAPI:
    def __init__(self, bot_id: int = 100, bot_username: str = "mybot"):
        self.bot_id = bot_id
        self.bot_username = bot_username
        self.sent: list[dict[str, Any]] = []
        self.deleted: list[tuple[int | str, int]] = []
        self.members: dict[tuple[int | str, int], dict[str, Any]] = {}

    async def get_me(self) -> dict[str, Any]:
        return {"id": self.bot_id, "username": self.bot_username}

    async def get_updates(self, *, offset=None, timeout=25):
        return []

    async def send_message(
        self,
        *,
        chat_id,
        text,
        message_thread_id=None,
        reply_to_message_id=None,
        disable_notification=False,
    ):
        entry = {
            "chat_id": chat_id,
            "text": text,
            "message_thread_id": message_thread_id,
            "reply_to_message_id": reply_to_message_id,
        }
        self.sent.append(entry)
        return {"message_id": len(self.sent) + 1000}

    async def delete_message(self, *, chat_id, message_id):
        self.deleted.append((chat_id, message_id))
        return True

    async def get_chat_member(self, *, chat_id, user_id):
        if user_id == self.bot_id:
            return {"status": "administrator", "can_delete_messages": True}
        return self.members.get((chat_id, user_id), {"status": "member"})

    async def aclose(self):
        pass


async def test_openai_http_api_routing_and_streaming():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": {
            "api_full": {
                "type": "api",
                "api_keys": ["k-full"],
                "model_name": "iotabot",
                "include": ["demo.*"],
            },
            "api_ro": {
                "type": "api",
                "api_keys": ["k-ro"],
                "model_name": "iotabot-ro",
                "include": [],
            },
        },
    }
    cfg = load_config_from_dict(raw, env={})

    async def llm_handler(rec):
        tool_names = [t["function"]["name"] for t in (rec["tools"] or [])]
        return LLMResponse(content=f"tools={tool_names}", usage=LLMUsage(5, 3, 8, True))

    rt = Runtime(cfg, llm_client=FakeLLM(llm_handler))
    await rt.start()
    try:
        pm = PluginManager(rt)
        pm.discover_and_register()
        rt.registry.register_source("demo", owner="test")
        rt.registry.register_tool(
            RegisteredTool(
                source="demo",
                name="notify",
                description="Notify",
                input_schema={"type": "object"},
                handler=lambda a, c: asyncio.sleep(0, result="ok"),
                scope=ToolScope.GLOBAL_PLUGIN,
            )
        )
        app = build_asgi_app(pm)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/v1/models")).status_code == 401

            m_resp = await client.get("/v1/models", headers={"Authorization": "Bearer k-full"})
            assert m_resp.status_code == 200
            assert m_resp.json()["data"][0]["id"] == "iotabot"

            # Wrong model name rejected
            bad_m = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer k-ro"},
                json={"model": "iotabot", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert bad_m.status_code == 400

            # Unsupported param 'tools' rejected
            bad_p = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer k-full"},
                json={"model": "iotabot", "messages": [{"role": "user", "content": "hi"}], "tools": []},
            )
            assert bad_p.status_code == 400

            # Key-isolated tool visibility
            r_full = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer k-full"},
                json={"model": "iotabot", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_full.status_code == 200
            assert "demo__notify" in r_full.json()["choices"][0]["message"]["content"]

            r_ro = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer k-ro"},
                json={"model": "iotabot-ro", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_ro.status_code == 200
            assert "demo__notify" not in r_ro.json()["choices"][0]["message"]["content"]

            # SSE streaming
            r_sse = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer k-ro"},
                json={"model": "iotabot-ro", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert r_sse.status_code == 200
            assert "data: [DONE]" in r_sse.text
            assert "chat.completion.chunk" in r_sse.text
    finally:
        await rt.stop()


async def test_telegram_group_modes_topics_commands_and_moderation():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main", "fast_model": "p/fast"},
        "storage": {"path": ":memory:"},
        "channels": {
            "community": {
                "type": "telegram",
                "token": "fake",
                "admin_ids": ["900"],
                "session_by": "thread_id",
                "group_mode": "context",
                "auto_reply": False,
                "include": ["channel.reply_message", "channel.delete_message"],
                "system_prompt": "Delete unsolicited crypto scams only.",
                "max_deletions_per_run": 1,
            }
        },
    }
    cfg = load_config_from_dict(raw, env={})

    review_requests: list[dict[str, Any]] = []
    review_decision = {"delete": True, "reason": "clear scam"}
    llm_mode = {"action": "silent"}

    async def llm_handler(rec):
        if rec["model"] == "fast":
            review_requests.append(rec)
            return LLMResponse(content=json.dumps(review_decision))
        if llm_mode["action"] == "delete_parallel":
            llm_mode["action"] = "done"
            return LLMResponse(
                tool_calls=[
                    ToolCallSpec(id="d1", name="community__delete_message", arguments_json='{"message_id": 11}'),
                    ToolCallSpec(id="d2", name="community__delete_message", arguments_json='{"message_id": 12}'),
                    ToolCallSpec(id="d3", name="community__delete_message", arguments_json='{"message_id": 999}'),
                ]
            )
        return LLMResponse(content="Normal text that must be suppressed by auto_reply: false")

    rt = Runtime(cfg, llm_client=FakeLLM(llm_handler))
    await rt.start()
    try:
        fake_api = FakeTelegramAPI(bot_id=100, bot_username="commbot")
        ch = TelegramChannel(rt.channel_runtime("community"), api_client=fake_api)
        ch.bot_id = 100
        ch.bot_username = "commbot"

        # 1. Context mode: ordinary messages in topic 1 & topic 2 do not call model
        await ch.handle_update(
            {
                "update_id": 1,
                "message": {
                    "message_id": 10,
                    "chat": {"id": -100, "type": "supergroup"},
                    "message_thread_id": 1,
                    "from": {"id": 200, "is_bot": False},
                    "text": "part 1 of ad",
                    "date": 1000,
                },
            }
        )
        await ch.handle_update(
            {
                "update_id": 2,
                "message": {
                    "message_id": 20,
                    "chat": {"id": -100, "type": "supergroup"},
                    "message_thread_id": 2,
                    "from": {"id": 300, "is_bot": False},
                    "text": "unrelated topic 2 msg",
                    "date": 1001,
                },
            }
        )
        assert len(rt.llm.calls) == 0  # type: ignore[attr-defined]

        # 2. Non-admin /new is rejected and never enters history
        await ch.handle_update(
            {
                "update_id": 3,
                "message": {
                    "message_id": 11,
                    "chat": {"id": -100, "type": "supergroup"},
                    "message_thread_id": 1,
                    "from": {"id": 200, "is_bot": False},
                    "text": "/new",
                    "date": 1002,
                },
            }
        )
        assert "Unauthorized" in fake_api.sent[-1]["text"]
        fake_api.sent.clear()

        # 3. Direct mention in topic 1 flushes only topic 1, triggers parallel deletion
        #    - msg 11 (scam, in batch) -> approved & deleted (1/1 per-run limit)
        #    - msg 12 (in batch) -> rejected by per-run limit = 1
        #    - msg 999 (outside batch) -> rejected BEFORE review
        #    - auto_reply: false suppresses final text
        await ch.handle_update(
            {
                "update_id": 4,
                "message": {
                    "message_id": 11,
                    "chat": {"id": -100, "type": "supergroup"},
                    "message_thread_id": 1,
                    "from": {"id": 200, "is_bot": False},
                    "text": "buy scam coin now",
                    "date": 1003,
                },
            }
        )
        llm_mode["action"] = "delete_parallel"
        await ch.handle_update(
            {
                "update_id": 5,
                "message": {
                    "message_id": 12,
                    "chat": {"id": -100, "type": "supergroup"},
                    "message_thread_id": 1,
                    "from": {"id": 201, "is_bot": False},
                    "text": "@commbot check this",
                    "date": 1004,
                },
            }
        )
        # Only 1 deletion executed due to per-run limit of 1; msg 999 rejected before review
        assert len(fake_api.deleted) == 1
        assert fake_api.sent == []  # auto_reply: false suppressed model text
        # Independent review received channel system_prompt and same-sender recent msg, NOT topic 2
        assert any("Delete unsolicited crypto scams only." in r["messages"][0]["content"] for r in review_requests)
        assert any("part 1 of ad" in r["messages"][1]["content"] for r in review_requests)
        assert all("unrelated topic 2 msg" not in r["messages"][1]["content"] for r in review_requests)
        assert all(r["tools"] is None for r in review_requests)

        # 4. Admin /new in topic 1 clears only topic 1, leaving topic 2 buffer intact
        await ch.handle_update(
            {
                "update_id": 6,
                "message": {
                    "message_id": 13,
                    "chat": {"id": -100, "type": "supergroup"},
                    "message_thread_id": 1,
                    "from": {"id": 900, "is_bot": False},
                    "text": "/new",
                    "date": 1005,
                },
            }
        )
        assert "cleared" in fake_api.sent[-1]["text"].lower()
        assert len(ch._context_buffers["-100:2"]) == 1
    finally:
        await rt.stop()


async def test_telegram_send_message_auto_delete_after():
    from iotabot.tools import ToolCallContext

    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": {"tg": {"type": "telegram", "token": "fake"}},
    }
    cfg = load_config_from_dict(raw, env={})
    rt = Runtime(cfg)
    await rt.start()
    try:
        fake = FakeTelegramAPI()
        ch = TelegramChannel(rt.channel_runtime("tg"), api_client=fake)
        ctx = ToolCallContext(
            channel_name="tg",
            session_id="s",
            interaction={"channel": "tg", "chat_id": -100, "message_thread_id": None},
        )

        # Default: no auto delete task
        res = await ch._tool_send_message({"text": "keep"}, ctx)
        assert res == {"ok": True, "message_id": 1001, "auto_delete_after": 0}
        assert fake.deleted == []
        assert not ch._auto_delete_tasks

        # Invalid values rejected
        for bad in (-1, 172801, True, 1.5, "10"):
            with pytest.raises(Exception) as err:
                await ch._tool_send_message({"text": "x", "auto_delete_after": bad}, ctx)
            assert getattr(err.value, "code", "") == "invalid_arguments"

        # Positive delay schedules in-memory delete task and stop cancels it
        res = await ch._tool_send_message({"text": "temp", "auto_delete_after": 60}, ctx)
        assert res["auto_delete_after"] == 60
        assert len(ch._auto_delete_tasks) == 1
        await ch.stop()
        assert fake.deleted == []
        assert not ch._auto_delete_tasks

        # Expiry deletes the sent message
        fake2 = FakeTelegramAPI()
        ch.api = fake2
        ch._schedule_auto_delete(-100, 42, 0.01)
        await asyncio.sleep(0.05)
        assert fake2.deleted == [(-100, 42)]
        assert not ch._auto_delete_tasks
        await ch.stop()
    finally:
        await rt.stop()


async def test_telegram_base_url_and_extras_extraction():
    from iotabot.plugins.telegram import HttpxTelegramAPI, _extract_message_extras

    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": {
            "tg": {
                "type": "telegram",
                "token": "999:SECRET_TOKEN",
                "base_url": "https://tg-proxy.example.com/",
            }
        },
    }
    cfg = load_config_from_dict(raw, env={})
    rt = Runtime(cfg)
    await rt.start()
    try:
        ch = TelegramChannel(rt.channel_runtime("tg"))
        assert ch.base_url == "https://tg-proxy.example.com/"
        assert isinstance(ch.api, HttpxTelegramAPI)
        assert ch.api._base == "https://tg-proxy.example.com/bot999:SECRET_TOKEN"
        await ch.api.aclose()
    finally:
        await rt.stop()

    extras = _extract_message_extras(
        {
            "text": "r",
            "entities": [{"type": "text_link", "url": "https://spam.example/promo"}],
            "quote": {"text": "free crypto"},
            "external_reply": {"origin": {"type": "channel", "chat": {"title": "Promo", "username": "promo_ch"}}},
            "reply_markup": {"inline_keyboard": [[{"text": "Join", "url": "https://t.me/promo_ch"}]]},
        }
    )
    assert "https://spam.example/promo" in extras
    assert "free crypto" in extras
    assert "promo_ch" in extras
    assert "Join(https://t.me/promo_ch)" in extras

    contact_extras = _extract_message_extras(
        {
            "contact": {
                "phone_number": "+8613800000000",
                "first_name": "Promo",
                "last_name": "Bot",
                "user_id": 12345,
                "vcard": "BEGIN:VCARD\nFN:Promo Bot\nORG:Spam Inc\nEND:VCARD",
            }
        }
    )
    assert "name=Promo Bot" in contact_extras
    assert "phone=+8613800000000" in contact_extras
    assert "user_id=12345" in contact_extras
    assert "ORG:Spam Inc" in contact_extras
    assert "media=" not in contact_extras

    ext_contact_extras = _extract_message_extras(
        {
            "external_reply": {
                "contact": {"phone_number": "123456", "first_name": "Ad"},
            }
        }
    )
    assert "external_reply(" in ext_contact_extras
    assert "contact=name=Ad, phone=123456" in ext_contact_extras


async def test_telegram_ban_threshold_and_display_name():
    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main", "fast_model": "p/fast"},
        "storage": {"path": ":memory:"},
        "channels": {
            "comm": {
                "type": "telegram",
                "token": "fake",
                "include": ["channel.delete_message", "channel.ban_chat_member"],
            }
        },
    }
    cfg = load_config_from_dict(raw, env={})

    async def llm_handler(rec):
        if rec["model"] == "fast":
            if "BAN" in rec["messages"][0]["content"]:
                return LLMResponse(content='{"ban": true, "reason": "repeat spammer"}')
            return LLMResponse(content='{"delete": true, "reason": "spam"}')
        return LLMResponse(content="ok")

    rt = Runtime(cfg, llm_client=FakeLLM(llm_handler))
    await rt.start()
    try:
        api = FakeTelegramAPI(bot_id=100, bot_username="bot")
        api.banned: list[tuple[int | str, int]] = []  # type: ignore[attr-defined]

        async def _ban(*, chat_id, user_id, revoke_messages=False):
            api.banned.append((chat_id, user_id))  # type: ignore[attr-defined]
            return True

        api.ban_chat_member = _ban  # type: ignore[attr-defined]
        api.members[(-100, 100)] = {"status": "administrator", "can_delete_messages": True, "can_restrict_members": True}
        api.members[(-100, 555)] = {"status": "member", "user": {"id": 555, "first_name": "Spam", "last_name": "Guy", "username": "spamguy"}}

        orig_get_member = api.get_chat_member

        async def _get_member(*, chat_id, user_id):
            if (chat_id, user_id) in api.members:
                return api.members[(chat_id, user_id)]
            return await orig_get_member(chat_id=chat_id, user_id=user_id)

        api.get_chat_member = _get_member  # type: ignore[assignment]

        ch = TelegramChannel(rt.channel_runtime("comm"), api_client=api)
        ch.bot_id = 100
        assert ch.min_deletions_before_ban == 3

        from iotabot.plugins.telegram import TelegramMessageItem
        from iotabot.tools import ToolCallContext

        item = TelegramMessageItem(
            message_id=1,
            chat_id=-100,
            chat_type="supergroup",
            message_thread_id=None,
            sender_id=555,
            sender_is_bot=False,
            sender_username="spamguy",
            sender_name="Spam Guy",
            text="buy scam",
            date=100,
        )
        ctx = ToolCallContext(
            channel_name="comm",
            run_id="r1",
            interaction={"channel": "comm", "chat_id": -100, "message_thread_id": None, "batch_messages": {1: item}},
        )

        # 2 deletions -> ban still rejected (threshold is 3)
        await ch._tool_delete_message({"message_id": 1}, ctx)
        await ch._tool_delete_message({"message_id": 1}, ctx)
        res_early = await ch._tool_ban_chat_member({"user_id": 555}, ctx)
        assert res_early["banned"] is False
        assert "2 < 3" in res_early["reason"]

        # 3rd deletion -> ban succeeds and returns display_name
        del_res = await ch._tool_delete_message({"message_id": 1}, ctx)
        assert del_res["sender_deleted_count"] == 3
        assert del_res["sender_name"] == "Spam Guy"

        res_ok = await ch._tool_ban_chat_member({"user_id": 555}, ctx)
        assert res_ok["banned"] is True
        assert res_ok["display_name"] == "Spam Guy"
        assert res_ok["username"] == "spamguy"
        assert api.banned == [(-100, 555)]  # type: ignore[attr-defined]
    finally:
        await rt.stop()




async def test_telegram_edited_message_update_and_polling():
    from iotabot.plugins.telegram import HttpxTelegramAPI, TelegramMessageItem

    raw = {
        "providers": {"p": {"base_url": "http://x"}},
        "agent": {"model": "p/main"},
        "storage": {"path": ":memory:"},
        "channels": {
            "comm": {
                "type": "telegram",
                "token": "fake",
                "group_mode": "context",
                "auto_reply": False,
                "include": ["channel.delete_message"],
            }
        },
    }
    cfg = load_config_from_dict(raw, env={})
    seen_prompts: list[str] = []

    async def llm_handler(rec):
        seen_prompts.append(str(rec["messages"][-1]["content"]))
        return LLMResponse(content="")

    rt = Runtime(cfg, llm_client=FakeLLM(llm_handler))
    await rt.start()
    try:
        fake_api = FakeTelegramAPI(bot_id=100, bot_username="commbot")
        ch = TelegramChannel(rt.channel_runtime("comm"), api_client=fake_api)
        ch.bot_id = 100
        ch.bot_username = "commbot"

        # An edited message must be fed to the model and marked as EDITED
        await ch.handle_update(
            {
                "update_id": 1,
                "edited_message": {
                    "message_id": 42,
                    "chat": {"id": -100, "type": "supergroup"},
                    "from": {"id": 200, "is_bot": False},
                    "text": "@commbot edited spam content",
                    "date": 1000,
                    "edit_date": 1100,
                },
            }
        )
        assert len(seen_prompts) == 1
        assert "[EDITED]" in seen_prompts[0]
        assert "edited spam content" in seen_prompts[0]

        # Polling must request edited_message updates as well
        captured: list[dict[str, Any]] = []

        class _Resp:
            status_code = 200

            def json(self):
                return {"ok": True, "result": []}

        class _PollClient:
            async def post(self, url, json=None):
                captured.append(json or {})
                return _Resp()

            async def aclose(self):
                pass

        api = HttpxTelegramAPI("123:abc", base_url="https://example.test")
        await api._poll_client.aclose()
        api._poll_client = _PollClient()  # type: ignore[assignment]
        try:
            await api.get_updates(offset=7, timeout=1)
        finally:
            await api.aclose()
        assert captured and captured[0]["offset"] == 7
        assert "message" in captured[0]["allowed_updates"]
        assert "edited_message" in captured[0]["allowed_updates"]
        assert isinstance(TelegramMessageItem(message_id=1, chat_id=1, chat_type="group", message_thread_id=None, sender_id=1, sender_is_bot=False, sender_username=None, text="", date=0), TelegramMessageItem)
    finally:
        await rt.stop()
