"""多实例验收（真实 redis:5.0 容器）：竞争领取 / 崩溃回收 / 续租防误收 / 优雅停机 / AOF 恢复。

本文件所有 Redis 操作走真实 5.0 服务端——白名单外命令（XAUTOCLAIM/XPENDING IDLE 等）
在此直接报错，fakeredis 暴露不了的兼容性问题由本层兜底（架构 §8 风险 20）。
无 docker 环境自动 skip。mock runtime，不占 GPU。
"""

import socket
import subprocess
import threading
import time

import pytest
import redis

from app.core.config import settings
from app.services import task_store
from app.workers import asr_worker

_NANO = {
    "key": "x",
    "text": "ok",
    "timestamp": [],
    "sentence_info": [{"text": "ok", "start": 0, "end": 1000, "timestamp": [], "spk": 0}],
}


def _docker_available() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


@pytest.fixture(scope="session")
def redis_env():
    if not _docker_available():
        pytest.skip("docker unavailable")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.run(
        ["docker", "run", "-d", "--rm", "-p", f"{port}:6379", "redis:5.0-alpine",
         "redis-server", "--appendonly", "yes", "--appendfsync", "everysec"],
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0:
        pytest.skip(f"redis:5.0 容器启动失败: {proc.stderr.strip()}")
    cid = proc.stdout.strip()
    client = redis.Redis.from_url(f"redis://127.0.0.1:{port}/0", decode_responses=True)
    deadline = time.monotonic() + 15
    ready = False
    while time.monotonic() < deadline:
        try:
            client.ping()
            ready = True
            break
        except Exception:
            time.sleep(0.3)
    if not ready:
        subprocess.run(["docker", "stop", cid], capture_output=True)
        pytest.fail("redis 5.0 未在 15s 内就绪")
    yield {"client": client, "cid": cid, "port": port}
    subprocess.run(["docker", "stop", cid], capture_output=True, timeout=30)


@pytest.fixture
def real_redis(redis_env):
    redis_env["client"].flushdb()  # 每测试清库（含 stream/组）
    return redis_env["client"]


def _mock_io(monkeypatch, record, transcribe=None):
    def _dl(url, task_uuid):
        record.append(task_uuid)  # list.append GIL 原子，线程安全
        return f"/tmp/{task_uuid}.wav"

    monkeypatch.setattr(asr_worker, "download_file", _dl)
    monkeypatch.setattr(
        asr_worker, "transcribe_local", transcribe or (lambda p, hotword=None, language=None: _NANO)
    )


def _wait_statuses(client, tids, want, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        hs = [task_store.get(client, t) for t in tids]
        if all(h and h["status"] == want for h in hs):
            return hs
        time.sleep(0.1)
    raise AssertionError(f"任务未在 {timeout}s 内全部到达 {want}")


def test_competing_claims_no_duplicate(real_redis, monkeypatch):
    record = []
    _mock_io(monkeypatch, record)
    task_store.ensure_group(real_redis)
    tids = [task_store.submit(real_redis, {"file_url": "https://x/a.wav"}) for _ in range(20)]
    pool_a = asr_worker.WorkerPool("inst-a", client=real_redis)
    pool_b = asr_worker.WorkerPool("inst-b", client=real_redis)
    pool_a.start()
    pool_b.start()
    try:
        _wait_statuses(real_redis, tids, "completed")
    finally:
        pool_a.stop(timeout=10)
        pool_b.stop(timeout=10)
    assert len(record) == 20 and len(set(record)) == 20  # 无重复执行
    for tid in tids:
        assert task_store.get(real_redis, tid)["worker_id"] in ("inst-a", "inst-b")


def test_crash_recovery(real_redis, monkeypatch):
    record = []
    _mock_io(monkeypatch, record)
    monkeypatch.setattr(settings, "CLAIM_IDLE_SEC", 1)
    monkeypatch.setattr(settings, "REAP_INTERVAL_SEC", 0.5)
    task_store.ensure_group(real_redis)
    tid = task_store.submit(real_redis, {"file_url": "https://x/a.wav"})
    assert task_store.claim(real_redis, "inst-dead") == tid  # 仅 claim 不处理，模拟崩溃
    pool = asr_worker.WorkerPool("inst-live", client=real_redis)
    pool.start()
    try:
        _wait_statuses(real_redis, [tid], "completed", timeout=15)
    finally:
        pool.stop(timeout=10)
    h = task_store.get(real_redis, tid)
    assert int(h["retry_count"]) >= 1  # 回收计入重试（毒任务熔断语义）


def test_lease_renew_prevents_false_reclaim(real_redis, monkeypatch):
    record = []

    def _slow(p, hotword=None, language=None):
        time.sleep(3)
        return _NANO

    _mock_io(monkeypatch, record, transcribe=_slow)
    monkeypatch.setattr(settings, "CLAIM_IDLE_SEC", 1)
    monkeypatch.setattr(settings, "REAP_INTERVAL_SEC", 0.5)
    monkeypatch.setattr(asr_worker, "HEARTBEAT_INTERVAL_SEC", 0.5)
    task_store.ensure_group(real_redis)
    tid = task_store.submit(real_redis, {"file_url": "https://x/a.wav"})
    pool_a = asr_worker.WorkerPool("inst-a", client=real_redis)
    pool_b = asr_worker.WorkerPool("inst-b", client=real_redis)  # b 的 reaper 持续尝试回收
    pool_a.start()
    pool_b.start()
    try:
        _wait_statuses(real_redis, [tid], "completed", timeout=15)
    finally:
        pool_a.stop(timeout=10)
        pool_b.stop(timeout=10)
    assert record == [tid]  # 续租生效，只执行一次
    assert task_store.get(real_redis, tid)["retry_count"] == "0"


def test_graceful_stop_no_stuck_processing(real_redis, monkeypatch):
    record = []
    release = threading.Event()
    stuck_path = {}

    def _maybe_stuck(p, hotword=None, language=None):
        if stuck_path.get("path") == p:
            # 一直卡到用例结束（finally 里 release.set()）：不给“等一会儿自己做完”留出口，
            # 否则在回收来得慢的机器上（如 CI）任务会由本 worker 以 retry_count=0 完成，断言随机器快慢而变。
            release.wait()
        return _NANO

    _mock_io(monkeypatch, record, transcribe=_maybe_stuck)
    monkeypatch.setattr(settings, "CLAIM_IDLE_SEC", 1)
    monkeypatch.setattr(settings, "REAP_INTERVAL_SEC", 0.5)
    task_store.ensure_group(real_redis)

    # 路 1：在途任务 stop(timeout 充足) → 完成后退出
    def _sleep1(p, hotword=None, language=None):
        time.sleep(1)
        return _NANO

    monkeypatch.setattr(asr_worker, "transcribe_local", _sleep1)
    t1 = task_store.submit(real_redis, {"file_url": "https://x/a.wav"})
    pool_a = asr_worker.WorkerPool("inst-a", client=real_redis)
    pool_a.start()
    _wait_statuses(real_redis, [t1], "processing", timeout=10)
    pool_a.stop(timeout=10)
    assert task_store.get(real_redis, t1)["status"] == "completed"

    # 路 2：stop(timeout=0) 留 processing → 池 B reap 后 completed
    monkeypatch.setattr(asr_worker, "transcribe_local", _maybe_stuck)
    t2 = task_store.submit(real_redis, {"file_url": "https://x/a.wav"})
    stuck_path["path"] = f"/tmp/{t2}.wav"
    pool_a2 = asr_worker.WorkerPool("inst-a2", client=real_redis)
    pool_a2.start()
    _wait_statuses(real_redis, [t2], "processing", timeout=10)
    pool_a2.stop(timeout=0)  # 立即返回，不 XACK
    # 不变量：未被停机池完成（processing；负载下本池 reaper 可能已回收为 pending）
    assert task_store.get(real_redis, t2)["status"] in ("processing", "pending")
    monkeypatch.setattr(asr_worker, "transcribe_local", lambda p, hotword=None, language=None: _NANO)
    pool_b = asr_worker.WorkerPool("inst-b", client=real_redis)
    pool_b.start()
    try:
        # 慢机器上回收可能要等好几轮领取超时，上限放宽到 30s；完成即返回，不拖慢快机器
        _wait_statuses(real_redis, [t2], "completed", timeout=30)
        assert int(task_store.get(real_redis, t2)["retry_count"]) >= 1
    finally:
        release.set()
        pool_b.stop(timeout=10)
        pool_a2.stop(timeout=10)


def test_redis_restart_aof_recovery(real_redis, redis_env, monkeypatch):
    record = []
    _mock_io(monkeypatch, record)
    task_store.ensure_group(real_redis)
    tids = [task_store.submit(real_redis, {"file_url": "https://x/a.wav"}) for _ in range(2)]
    subprocess.run(["docker", "restart", redis_env["cid"]], capture_output=True, timeout=60)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            real_redis.ping()
            break
        except Exception:
            time.sleep(0.3)
    else:
        pytest.fail("redis 重启后未在 15s 内就绪")
    for tid in tids:
        h = task_store.get(real_redis, tid)
        assert h is not None and h["status"] == "pending"  # AOF 恢复，在途永不过期
    pool = asr_worker.WorkerPool("inst-r", client=real_redis)
    pool.start()
    try:
        _wait_statuses(real_redis, tids, "completed", timeout=15)
    finally:
        pool.stop(timeout=10)