"""worker 单测（fakeredis + mock 下载/推理）：工序 / 重试分类 / 心跳续租 / 优雅停机。"""

import json
import os
import threading
import time

import fakeredis
import pytest

from app.services import file_utils, task_store
from app.services.file_utils import (
    DownloadConnectionError,
    DownloadHTTPError,
    DownloadTimeout,
    DownloadTooLarge,
    SSRFBlocked,
)
from app.services.nano_runtime import AudioDecodeError, EngineError
from app.workers import asr_worker


@pytest.fixture
def r():
    return fakeredis.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True)


def _submit_claim(r, instance_id="inst-a", **fields):
    task_store.ensure_group(r)  # 建组须先于 submit（id="$" 不投递建组前消息）
    f = {"file_url": "https://x/a.wav", "language": "zh", "hotword": ""}
    f.update(fields)
    tid = task_store.submit(r, f)
    assert task_store.claim(r, instance_id) == tid
    return tid


_NANO_OUT = {
    "key": "a",
    "text": "你好世界",
    "timestamp": [],
    "sentence_info": [
        {"text": "你好", "start": 0, "end": 2000, "timestamp": [], "spk": 0},
        {"text": "世界", "start": 60000, "end": 61000, "timestamp": [], "spk": 0},
    ],
}


def test_process_one_completes(r, monkeypatch, tmp_path):
    downloaded = tmp_path / "audio.wav"

    def _download(url, task_uuid):
        downloaded.write_bytes(b"fake")
        return str(downloaded)

    monkeypatch.setattr(asr_worker, "download_file", _download)
    monkeypatch.setattr(asr_worker, "transcribe_local", lambda p, hotword=None, language=None: _NANO_OUT)
    tid = _submit_claim(r)
    asr_worker.process_one(r, "inst-a", tid)
    h = task_store.get(r, tid)
    assert h["status"] == "completed"
    res = json.loads(h["result"])
    assert res["task_id"] == tid and res["task_status"] == "completed"
    assert res["segments"][0]["speaker"] is None
    assert res["language"] == "zh"  # 回显请求原值
    assert res["duration"] == pytest.approx(3.0)  # (2000 + 1000) / 1000
    assert res["segments"][1]["start"] == pytest.approx(60.0)
    assert not os.path.exists(downloaded)  # finally 清理


def test_retryable_classification():
    assert asr_worker._retryable(DownloadTimeout("t"))
    assert asr_worker._retryable(DownloadConnectionError("c"))
    assert asr_worker._retryable(EngineError("oom"))
    assert asr_worker._retryable(DownloadHTTPError(503, "u"))
    assert not asr_worker._retryable(DownloadHTTPError(404, "u"))
    assert not asr_worker._retryable(AudioDecodeError("bad"))
    assert not asr_worker._retryable(DownloadTooLarge("big"))
    assert not asr_worker._retryable(SSRFBlocked("x"))
    assert asr_worker._retryable(RuntimeError("unknown"))  # 保守可重试，毒任务由上限熔断


def test_process_one_non_retryable_fails_without_burn(r, monkeypatch):
    def _404(url, task_uuid):
        raise DownloadHTTPError(404, url)

    monkeypatch.setattr(asr_worker, "download_file", _404)
    tid = _submit_claim(r)
    asr_worker.process_one(r, "inst-a", tid)
    h = task_store.get(r, tid)
    assert h["status"] == "failed" and h["retry_count"] == "0"


def test_process_one_retryable_requeues(r, monkeypatch, tmp_path):
    monkeypatch.setattr(asr_worker, "download_file", lambda u, t: str(tmp_path / "a.wav"))

    def _oom(p, hotword=None, language=None):
        raise EngineError("CUDA OOM")

    monkeypatch.setattr(asr_worker, "transcribe_local", _oom)
    tid = _submit_claim(r)
    asr_worker.process_one(r, "inst-a", tid)
    h = task_store.get(r, tid)
    assert h["status"] == "pending" and h["retry_count"] == "1"


def test_heartbeat_renews_during_long_task(r, monkeypatch, tmp_path):
    calls = []
    orig_renew = task_store.renew

    def _counting(client, task_id, instance_id):
        calls.append(task_id)
        orig_renew(client, task_id, instance_id)

    monkeypatch.setattr(task_store, "renew", _counting)
    monkeypatch.setattr(asr_worker, "HEARTBEAT_INTERVAL_SEC", 0.05)
    monkeypatch.setattr(asr_worker, "download_file", lambda u, t: str(tmp_path / "a.wav"))

    def _slow(p, hotword=None, language=None):
        time.sleep(0.2)
        return _NANO_OUT

    monkeypatch.setattr(asr_worker, "transcribe_local", _slow)
    tid = _submit_claim(r)
    asr_worker.process_one(r, "inst-a", tid)
    assert len(calls) >= 2 and all(t == tid for t in calls)
    assert task_store.get(r, tid)["status"] == "completed"


def _wait_status(r, tid, status, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        h = task_store.get(r, tid)
        if h and h["status"] == status:
            return h
        time.sleep(0.02)
    raise AssertionError(f"task {tid} 未在 {timeout}s 内到达 {status}")


def test_pool_graceful_drain(r, monkeypatch, tmp_path):
    monkeypatch.setattr(asr_worker, "download_file", lambda u, t: str(tmp_path / "a.wav"))

    def _slow(p, hotword=None, language=None):
        time.sleep(0.3)
        return _NANO_OUT

    monkeypatch.setattr(asr_worker, "transcribe_local", _slow)
    task_store.ensure_group(r)
    tid = task_store.submit(r, {"file_url": "https://x/a.wav"})
    pool = asr_worker.WorkerPool("inst-p", client=r)
    pool.start()
    try:
        _wait_status(r, tid, "processing")
        pool.stop(timeout=5)  # 在途任务完成后退出
        assert task_store.get(r, tid)["status"] == "completed"
    finally:
        pool.stop(timeout=1)


def test_pool_stop_timeout_leaves_processing(r, monkeypatch, tmp_path):
    release = threading.Event()
    monkeypatch.setattr(asr_worker, "download_file", lambda u, t: str(tmp_path / "a.wav"))

    def _stuck(p, hotword=None, language=None):
        release.wait(5)
        return _NANO_OUT

    monkeypatch.setattr(asr_worker, "transcribe_local", _stuck)
    task_store.ensure_group(r)
    tid = task_store.submit(r, {"file_url": "https://x/a.wav"})
    pool = asr_worker.WorkerPool("inst-t", client=r)
    pool.start()
    try:
        _wait_status(r, tid, "processing")
        pool.stop(timeout=0.2)  # 超时返回，不 XACK，留给 reap
        h = task_store.get(r, tid)
        assert h["status"] == "processing"
        pending = r.xpending(task_store.settings.STREAM_KEY, task_store.settings.CONSUMER_GROUP)
        assert pending["pending"] == 1
    finally:
        release.set()  # 放行卡住的 worker 线程
        pool.stop(timeout=3)


# ===== Final review I2: 启动容错 + NOGROUP 自愈 =====


def test_pool_start_tolerates_redis_down(r, monkeypatch):
    import redis.exceptions

    def _down(client):
        raise redis.exceptions.ConnectionError("redis down at boot")

    monkeypatch.setattr(task_store, "ensure_group", _down)
    pool = asr_worker.WorkerPool("inst-boot", client=r)
    pool.start()  # Redis 启动期不可达不应让进程崩溃
    try:
        assert len(pool._threads) == task_store.settings.MAX_CONCURRENT_TASKS + 1
    finally:
        pool.stop(timeout=2)


def test_worker_loop_heals_nogroup(r):
    pool = asr_worker.WorkerPool("inst-heal", client=r)  # 故意不建组
    t = threading.Thread(target=pool._worker_loop, daemon=True)
    t.start()
    deadline = time.monotonic() + 3
    healed = False
    while time.monotonic() < deadline:
        try:
            r.xinfo_groups(task_store.settings.STREAM_KEY)
            healed = True
            break
        except Exception:
            time.sleep(0.05)
    pool._stop.set()
    t.join(timeout=6)
    assert healed, "claim 遇 NOGROUP 应自愈建组（组被删/FLUSHDB 后恢复）"


# ===== 直传：复用已落盘文件 / 终态才清理 / 文件丢失 =====


def _submit_claim_uploaded(r, path, instance_id="inst-a"):
    task_store.ensure_group(r)
    tid = task_store.submit(
        r, {"file_url": "", "file_path": str(path), "language": "zh", "hotword": ""}
    )
    assert task_store.claim(r, instance_id) == tid
    return tid


def _no_download(url, task_uuid):
    raise AssertionError("直传任务不应下载")


def test_process_one_uses_uploaded_file_without_download(r, monkeypatch, tmp_path):
    uploaded = tmp_path / "uploaded.wav"
    uploaded.write_bytes(b"fake")
    monkeypatch.setattr(asr_worker, "download_file", _no_download)
    transcribed = []

    def _transcribe(p, hotword=None, language=None):
        transcribed.append(p)
        return _NANO_OUT

    monkeypatch.setattr(asr_worker, "transcribe_local", _transcribe)
    tid = _submit_claim_uploaded(r, uploaded)
    asr_worker.process_one(r, "inst-a", tid)
    assert task_store.get(r, tid)["status"] == "completed"
    assert transcribed == [str(uploaded)]
    assert not uploaded.exists()  # 终态后清理


def test_process_one_keeps_uploaded_file_until_terminal(r, monkeypatch, tmp_path):
    uploaded = tmp_path / "uploaded.wav"
    uploaded.write_bytes(b"fake")

    def _oom(p, hotword=None, language=None):
        raise EngineError("CUDA OOM")

    monkeypatch.setattr(asr_worker, "transcribe_local", _oom)
    tid = _submit_claim_uploaded(r, uploaded)
    asr_worker.process_one(r, "inst-a", tid)  # 第 1 次：重试入队，文件须留给重试复用
    h = task_store.get(r, tid)
    assert h["status"] == "pending" and h["retry_count"] == "1"
    assert uploaded.exists()

    for _ in range(int(h["max_retries"])):  # 耗尽重试 → 终态 failed → 清理
        assert task_store.claim(r, "inst-a") == tid
        asr_worker.process_one(r, "inst-a", tid)
    assert task_store.get(r, tid)["status"] == "failed"
    assert not uploaded.exists()


def test_process_one_missing_uploaded_file_fails_without_retry(r, monkeypatch):
    monkeypatch.setattr(asr_worker, "download_file", _no_download)
    tid = _submit_claim_uploaded(r, "/nonexistent/uploaded.wav")
    asr_worker.process_one(r, "inst-a", tid)
    h = task_store.get(r, tid)
    assert h["status"] == "failed" and h["retry_count"] == "0"
    assert "missing" in h["error"]


def test_local_file_missing_not_retryable():
    assert not asr_worker._retryable(file_utils.LocalFileMissing("gone"))


# ===== CAM++ 说话人分离：enable_speaker 透传与 "Speaker N" 映射 =====


def test_process_one_with_speaker_diarization_formats_labels(r, monkeypatch, tmp_path):
    downloaded = tmp_path / "dialog.wav"

    def _download(url, task_uuid):
        downloaded.write_bytes(b"fake")
        return str(downloaded)

    received = {}

    def _transcribe(p, hotword=None, language=None, enable_speaker=False):
        received["enable_speaker"] = enable_speaker
        return {
            "key": "dialog",
            "text": "你好我是李雷",
            "timestamp": [],
            "sentence_info": [
                {"text": "你好", "start": 0, "end": 1500, "timestamp": [], "spk": 0},
                {"text": "我是李雷", "start": 2000, "end": 4000, "timestamp": [], "spk": 1},
            ],
        }

    monkeypatch.setattr(asr_worker, "download_file", _download)
    monkeypatch.setattr(asr_worker, "transcribe_local", _transcribe)
    tid = _submit_claim(r, enable_speaker=True)
    asr_worker.process_one(r, "inst-a", tid)
    assert received["enable_speaker"] is True
    res = json.loads(task_store.get(r, tid)["result"])
    assert [s["speaker"] for s in res["segments"]] == ["Speaker 1", "Speaker 2"]
    assert res["duration"] == pytest.approx(3.5)


def test_process_one_legacy_hash_without_enable_speaker_keeps_null(r, monkeypatch, tmp_path):
    """升级期存量任务：Hash 无 enable_speaker 键，且引擎返回旧格式 spk=0，仍不得误标 Speaker 1。"""
    downloaded = tmp_path / "legacy.wav"
    downloaded.write_bytes(b"fake")
    monkeypatch.setattr(asr_worker, "download_file", lambda u, t: str(downloaded))
    monkeypatch.setattr(asr_worker, "transcribe_local", lambda p, hotword=None, language=None: _NANO_OUT)
    tid = _submit_claim(r)
    r.hdel(task_store.task_key(tid), "enable_speaker")  # 模拟升级前存量任务
    asr_worker.process_one(r, "inst-a", tid)
    res = json.loads(task_store.get(r, tid)["result"])
    assert [s["speaker"] for s in res["segments"]] == [None, None]


def test_process_one_speaker_failure_is_retryable(r, monkeypatch, tmp_path):
    from app.services.speaker_diarization import SpkEngineError

    # nano_runtime 把 SpkEngineError 包装为 EngineError，worker 侧按可重试分类
    monkeypatch.setattr(asr_worker, "download_file", lambda u, t: str(tmp_path / "a.wav"))

    def _spk_fail(p, hotword=None, language=None, enable_speaker=False):
        raise EngineError("说话人模型初始化失败: missing weights")

    monkeypatch.setattr(asr_worker, "transcribe_local", _spk_fail)
    tid = _submit_claim(r, enable_speaker=True)
    asr_worker.process_one(r, "inst-a", tid)
    h = task_store.get(r, tid)
    assert h["status"] == "pending" and h["retry_count"] == "1"
    assert "说话人模型初始化失败" in h["error"]
    assert not issubclass(SpkEngineError, EngineError)  # 两层异常独立，由 runtime 转换