import asyncio
import time
import pytest

from iotabot.session import SessionScheduler
from iotabot.storage import SessionRecord, Storage


async def test_storage_current_and_full_mode_and_ttls(tmp_path):
    db_path = str(tmp_path / "test.db")
    st = Storage(db_path, context_mode="full", history_ttl=10.0)
    await st.open()
    try:
        # KV stores are isolated and survive clear/TTL
        pkv = st.plugin_kv("telegram")
        ckv = st.channel_kv("community")
        await pkv.set("cursor", 100)
        await ckv.set("cursor", 200)
        assert await pkv.get("cursor") == 100
        assert await ckv.get("cursor") == 200

        # Save session + archive
        now = time.time()
        rec = SessionRecord(
            channel_name="community",
            session_id="chat1",
            summary="old summary",
            messages=[{"role": "user", "content": "hi"}],
            turn_counter=1,
            created_at=now - 100,
            updated_at=now - 100,
        )
        await st.save_session(rec)
        await st.append_archive("community", "chat1", {"role": "user", "content": "hi"}, archived_at=now - 20)
        await st.append_archive("community", "chat1", {"role": "assistant", "content": "yo"}, archived_at=now - 2)

        # Clear does not delete archives or KV
        cleared = await st.clear_session("community", "chat1")
        assert cleared.messages == []
        assert await ckv.get("cursor") == 200

        # Expired archive marks session archive incomplete
        entries, complete = await st.get_archive("community", "chat1", now=now)
        assert len(entries) == 1
        assert entries[0]["content"] == "yo"
        assert complete is False

        # Session TTL resets idle session
        await st.save_session(rec)
        loaded = await st.load_session("community", "chat1", session_ttl=50.0, now=now)
        assert loaded.messages == []
        assert loaded.summary == ""
        assert await ckv.get("cursor") == 200
    finally:
        await st.close()


async def test_scheduler_queue_merge_and_cancel():
    sched = SessionScheduler(max_concurrency=2)
    seen: list[list[str]] = []
    gate = asyncio.Event()

    async def runner(batch, cancel_event, slot):
        seen.append([b.content for b in batch])
        if batch[0].content == "first":
            await gate.wait()
        return "ok"

    # Test merge policy
    s1 = sched.submit("ch", "s1", content="first", metadata=None, message_policy="merge", runner=runner)
    await asyncio.sleep(0.02)
    s2 = sched.submit("ch", "s1", content="second", metadata=None, message_policy="merge", runner=runner)
    s3 = sched.submit("ch", "s1", content="third", metadata=None, message_policy="merge", runner=runner)
    gate.set()
    await asyncio.gather(s1.done_future, s2.done_future, s3.done_future)
    assert seen == [["first"], ["second", "third"]]

    # Test cancel_policy: all drops queued items and calls hook
    seen.clear()
    gate.clear()
    hook_called = False

    def hook():
        nonlocal hook_called
        hook_called = True

    sched.register_cancel_all_hook("ch", "s2", hook)
    a1 = sched.submit("ch", "s2", content="first", metadata=None, message_policy="queue", runner=runner)
    await asyncio.sleep(0.02)
    a2 = sched.submit("ch", "s2", content="second", metadata=None, message_policy="queue", runner=runner)
    await sched.cancel("ch", "s2", cancel_policy="all")
    assert hook_called is True
    assert a1.done_future.cancelled()
    assert a2.done_future.cancelled()
    assert seen == [["first"]]
