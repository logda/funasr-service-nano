"""task_store 单测（fakeredis + Lua）：原子 submit / 积压保护 / get / claim / complete / TTL。"""

import asyncio
import json
import time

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


# ===== 直传：接口层先落盘再登记，本地路径须与任务原子写入（worker 领取即可见） =====

_UPLOADED_ID = "11111111-2222-4333-8444-555555555555"


def test_submit_keeps_given_id_and_local_file(r):
    tid = task_store.submit(
        r, _fields(file_url="", file_path="/uploads/x.wav"), task_id=_UPLOADED_ID
    )
    assert tid == _UPLOADED_ID
    h = r.hgetall(f"task:{_UPLOADED_ID}")
    assert h["file_path"] == "/uploads/x.wav" and h["file_url"] == ""
    assert h["status"] == "pending"


def test_submit_async_keeps_given_id_and_local_file(fake_server):
    async def _run():
        ar = fakeredis.aioredis.FakeRedis(server=fake_server, decode_responses=True)
        tid = await task_store.submit_async(
            ar, _fields(file_url="", file_path="/uploads/x.mp3"), task_id=_UPLOADED_ID
        )
        assert tid == _UPLOADED_ID
        assert (await task_store.get_async(ar, tid))["file_path"] == "/uploads/x.mp3"
        await ar.aclose()

    asyncio.run(_run())


def test_submit_local_path_absent_stays_empty(r):
    h = task_store.get(r, task_store.submit(r, _fields()))
    assert h["file_path"] == ""  # file_url 任务无本地文件，worker 走下载


def test_submit_stores_enable_speaker_flag(r):
    tid_default = task_store.submit(r, {"file_url": "https://x/a.wav"})
    assert task_store.get(r, tid_default)["enable_speaker"] == "0"

    tid_on = task_store.submit(r, {"file_url": "https://x/b.wav", "enable_speaker": True})
    assert task_store.get(r, tid_on)["enable_speaker"] == "1"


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


# ===== Task 3: 建组 / claim / complete / TTL =====


def _pending(r) -> str:
    task_store.ensure_group(r)
    return task_store.submit(r, _fields())


def test_ensure_group_idempotent(r):
    task_store.ensure_group(r)
    task_store.ensure_group(r)  # 第二次不抛（BUSYGROUP 忽略）


def test_claim_marks_processing(r):
    tid = _pending(r)
    got = task_store.claim(r, "inst-a")
    assert got == tid
    h = task_store.get(r, tid)
    assert h["status"] == "processing" and h["worker_id"] == "inst-a" and h["msg_id"]


def test_claim_empty_returns_none(r):
    task_store.ensure_group(r)
    assert task_store.claim(r, "inst-a") is None  # BLOCK 5s 后返回 None


def test_claim_ghost_message_acked(r):
    task_store.ensure_group(r)
    r.xadd(settings.STREAM_KEY, {"task_id": "ghost"})
    assert task_store.claim(r, "inst-a") is None
    summary = r.xpending(settings.STREAM_KEY, settings.CONSUMER_GROUP)
    assert summary["pending"] == 0  # 幽灵消息已 XACK，PEL 清空


def test_complete_sets_ttl_and_acks(r):
    tid = _pending(r)
    task_store.claim(r, "inst-a")
    task_store.complete(r, tid, {"text": "你好"})
    h = task_store.get(r, tid)
    assert h["status"] == "completed" and json.loads(h["result"])["text"] == "你好"
    assert 0 < r.ttl(f"task:{tid}") <= settings.TASK_TTL_SEC
    summary = r.xpending(settings.STREAM_KEY, settings.CONSUMER_GROUP)
    assert summary["pending"] == 0


def test_pending_has_no_ttl(r):
    tid = _pending(r)
    assert r.ttl(f"task:{tid}") == -1
    task_store.claim(r, "inst-a")
    assert r.ttl(f"task:{tid}") == -1  # processing 同样永不过期


def test_expired_terminal_task_query_404_semantics(r):
    tid = _pending(r)
    task_store.claim(r, "inst-a")
    task_store.complete(r, tid, {"text": "x"})
    r.delete(f"task:{tid}")  # 模拟 TTL 到期
    assert task_store.get(r, tid) is None  # API 层据此 404


# ===== Task 4: fail_or_retry / renew / reap =====


def test_retryable_requeues_and_increments(r):
    tid = _pending(r)
    task_store.claim(r, "inst-a")
    task_store.fail_or_retry(r, tid, "timeout", retryable=True)
    h = task_store.get(r, tid)
    assert h["status"] == "pending" and h["retry_count"] == "1"
    assert r.xlen(settings.STREAM_KEY) == 1  # 旧消息 XACK+XDEL，新消息重入队
    assert task_store.claim(r, "inst-b") == tid  # 旧消息已 XACK，新消息可领


def test_non_retryable_fails_immediately(r):
    tid = _pending(r)
    task_store.claim(r, "inst-a")
    task_store.fail_or_retry(r, tid, "404 not found", retryable=False)
    h = task_store.get(r, tid)
    assert h["status"] == "failed" and h["retry_count"] == "0"
    assert h["error"] == "404 not found"
    assert 0 < r.ttl(f"task:{tid}") <= settings.TASK_TTL_SEC


def test_poison_task_exhausts_retries(r):
    tid = _pending(r)
    task_store.claim(r, "inst-a")
    for _ in range(settings.MAX_RETRIES):
        task_store.fail_or_retry(r, tid, "boom", retryable=True)
        task_store.claim(r, "inst-a")
    task_store.fail_or_retry(r, tid, "boom", retryable=True)
    assert task_store.get(r, tid)["status"] == "failed"


def test_reap_reclaims_idle_and_counts_retry(r):
    tid = _pending(r)
    task_store.claim(r, "inst-dead")
    time.sleep(0.02)  # 保证 idle > 0
    n = task_store.reap(r, "inst-live", idle_sec=0)
    assert n == 1
    h = task_store.get(r, tid)
    assert h["status"] == "pending" and h["retry_count"] == "1"
    assert task_store.claim(r, "inst-live") == tid


def test_reap_skips_terminal(r):
    tid = _pending(r)
    task_store.claim(r, "inst-a")
    task_store.complete(r, tid, {"text": "x"})
    assert task_store.reap(r, "inst-live", idle_sec=0) == 0


def test_reap_poison_exhausts_to_failed(r):
    tid = _pending(r)
    for _ in range(settings.MAX_RETRIES + 1):
        task_store.claim(r, "inst-dead")
        time.sleep(0.01)
        task_store.reap(r, "inst-live", idle_sec=0)
    h = task_store.get(r, tid)
    assert h["status"] == "failed" and h["error"] == "Reclaimed after worker timeout"


def test_renew_refreshes_idle(r):
    tid = _pending(r)
    task_store.claim(r, "inst-a")
    before = task_store.get(r, tid)["updated_at"]
    time.sleep(0.1)
    task_store.renew(r, tid, "inst-a")
    entries = r.xpending_range(settings.STREAM_KEY, settings.CONSUMER_GROUP, "-", "+", 10)
    assert entries[0]["time_since_delivered"] < 100  # idle 已重置
    assert task_store.get(r, tid)["updated_at"] != before


def test_pending_depth(r):
    tid = _pending(r)
    assert task_store.pending_depth(r) == 1
    task_store.claim(r, "inst-a")
    task_store.complete(r, tid, {})
    assert task_store.pending_depth(r) == 0  # 未处理数：complete 后积压回落


# ===== Final review I3: fencing（msg_id/worker_id/status 校验，防被回收任务原 worker 破坏新状态） =====


def _reassigned(r):
    """任务超时被回收并重派给 inst-b：返回 (tid, 原 inst-a 的 msg_id)。"""
    tid = _pending(r)
    task_store.claim(r, "inst-a")
    old_msg = task_store.get(r, tid)["msg_id"]
    task_store.fail_or_retry(r, tid, "reclaimed", retryable=True, msg_id=old_msg)
    task_store.claim(r, "inst-b")
    return tid, old_msg


def test_complete_with_stale_msg_id_is_noop(r):
    tid, old_msg = _reassigned(r)
    ok = task_store.complete(r, tid, {"text": "stale"}, msg_id=old_msg)
    assert not ok
    h = task_store.get(r, tid)
    assert h["status"] == "processing" and h["worker_id"] == "inst-b" and h["result"] == ""


def test_fail_or_retry_with_stale_msg_id_is_noop(r):
    tid, old_msg = _reassigned(r)
    ok = task_store.fail_or_retry(r, tid, "late failure", retryable=False, msg_id=old_msg)
    assert not ok
    h = task_store.get(r, tid)
    assert h["status"] == "processing" and h["retry_count"] == "1"


def test_complete_requires_processing(r):
    tid = _pending(r)  # 未 claim（pending）
    ok = task_store.complete(r, tid, {"text": "x"})
    assert not ok
    assert task_store.get(r, tid)["status"] == "pending"


def test_renew_only_by_owner(r):
    tid = _pending(r)
    task_store.claim(r, "inst-a")
    before = task_store.get(r, tid)["updated_at"]
    time.sleep(0.05)
    ok = task_store.renew(r, tid, "inst-b")
    assert not ok
    assert task_store.get(r, tid)["updated_at"] == before


def test_backlog_frees_after_completion(r, monkeypatch):
    """C1 回归：积压按未处理数计，终态后名额释放，不会累计永久 429。"""
    monkeypatch.setattr(settings, "MAX_PENDING_TASKS", 1)
    task_store.ensure_group(r)
    tid = task_store.submit(r, _fields())
    task_store.claim(r, "inst-a")
    task_store.complete(r, tid, {"text": "x"})
    tid2 = task_store.submit(r, _fields())  # 完成消息已 XACK+XDEL，名额释放
    assert task_store.get(r, tid2)["status"] == "pending"


# ===== Final review I1: Redis 客户端超时（防黑洞连接挂死） =====


def test_sync_client_socket_timeout_exceeds_claim_block():
    kw = task_store.sync_client().connection_pool.connection_kwargs
    assert kw.get("socket_connect_timeout", 0) > 0
    # sync 承载 XREADGROUP BLOCK 5s，socket_timeout 必须大于 BLOCK 以免误杀
    assert kw.get("socket_timeout", 0) > task_store.CLAIM_BLOCK_MS / 1000


def test_async_client_has_socket_timeouts():
    kw = task_store.async_client().connection_pool.connection_kwargs
    assert kw.get("socket_connect_timeout", 0) > 0
    assert kw.get("socket_timeout", 0) > 0