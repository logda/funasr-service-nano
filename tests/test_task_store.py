"""task_store 单测（fakeredis + Lua）：原子 submit / 积压保护 / get。"""

import asyncio

import fakeredis
import fakeredis.aioredis
import pytest

from app.core.config import settings
from app.services import task_store


@pytest.fixture
def fake_server():
    return fakeredis.FakeServer()


@pytest.fixture
def r(fake_server):
    return fakeredis.FakeRedis(server=fake_server, decode_responses=True)


def _fields(**overrides) -> dict:
    f = {
        "file_url": "https://x/a.wav",
        "model": "fun-asr-nano",
        "response_format": "json",
        "language": "zh",
        "hotword": "",
    }
    f.update(overrides)
    return f


def test_submit_writes_hash_and_stream_atomically(r):
    tid = task_store.submit(r, _fields())
    h = r.hgetall(f"task:{tid}")
    assert h["status"] == "pending" and h["retry_count"] == "0"
    assert h["max_retries"] == "2" and h["created_at"]
    assert h["file_url"] == "https://x/a.wav" and h["language"] == "zh"
    entries = r.xrange(settings.STREAM_KEY)
    assert entries[0][1]["task_id"] == tid


def test_submit_backlog_full(r, monkeypatch):
    monkeypatch.setattr(settings, "MAX_PENDING_TASKS", 1)
    task_store.submit(r, _fields())
    with pytest.raises(task_store.BacklogFullError):
        task_store.submit(r, _fields())
    assert r.xlen(settings.STREAM_KEY) == 1  # 被拒请求不产生 Hash/消息
    assert len(r.keys("task:*")) == 1


def test_get_missing_returns_none(r):
    assert task_store.get(r, "no-such-id") is None


def test_get_returns_hash(r):
    tid = task_store.submit(r, _fields())
    h = task_store.get(r, tid)
    assert h["status"] == "pending" and h["model"] == "fun-asr-nano"


def test_submit_async_and_get_async(fake_server):
    async def _run():
        ar = fakeredis.aioredis.FakeRedis(server=fake_server, decode_responses=True)
        tid = await task_store.submit_async(ar, _fields())
        h = await task_store.get_async(ar, tid)
        assert h["status"] == "pending"
        assert await task_store.get_async(ar, "missing") is None
        await ar.aclose()

    asyncio.run(_run())


def test_submit_async_backlog_full(fake_server, monkeypatch):
    monkeypatch.setattr(settings, "MAX_PENDING_TASKS", 0)

    async def _run():
        ar = fakeredis.aioredis.FakeRedis(server=fake_server, decode_responses=True)
        with pytest.raises(task_store.BacklogFullError):
            await task_store.submit_async(ar, _fields())
        await ar.aclose()

    asyncio.run(_run())