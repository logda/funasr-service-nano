"""API 契约测试（api-design §9 清单）：httpx TestClient + fakeredis，mock runtime 无 GPU。"""

import os

import pytest
import redis.exceptions

from app.core.config import settings
from app.services import task_store

SUBMIT = "/v1/audio/transcriptions-asyn/submit"
QUERY = "/v1/audio/transcriptions-asyn/query"
AUDIO = b"RIFF-fake-audio-bytes"


@pytest.fixture(autouse=True)
def _upload_dir(tmp_path, monkeypatch):
    # 每个用例独立上传目录：落盘文件不跨用例残留
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))


# ===== 直传 file 与 file_url 二选一 =====


def test_submit_neither_file_nor_url_400_no_record(client, auth_headers, fake_r):
    resp = client.post(SUBMIT, data={}, headers=auth_headers)
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Either file_url or file is required"
    assert fake_r.keys("task:*") == []  # 校验先于落库


def test_submit_file_and_url_both_400_no_record(client, auth_headers, fake_r):
    resp = client.post(
        SUBMIT,
        data={"file_url": "https://x/a.wav"},
        files={"file": ("a.wav", AUDIO, "audio/wav")},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Provide only one of file_url or file"
    assert fake_r.keys("task:*") == []
    assert not os.path.exists(settings.UPLOAD_DIR)  # 未落盘


def test_submit_file_upload_stores_local_path(client, auth_headers, fake_r):
    resp = client.post(
        SUBMIT, files={"file": ("rec.mp3", AUDIO, "audio/mpeg")}, headers=auth_headers
    )
    assert resp.status_code == 200
    tid = resp.json()["task_id"]
    h = task_store.get(fake_r, tid)
    assert h["status"] == "pending" and h["model"] == "fun-asr-nano"
    assert h["file_url"] == ""
    assert h["file_path"] == os.path.join(settings.UPLOAD_DIR, f"{tid}.mp3")  # 与任务原子写入
    with open(h["file_path"], "rb") as f:
        assert f.read() == AUDIO


def test_submit_file_too_large_413(client, auth_headers, fake_r, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0)
    resp = client.post(
        SUBMIT, files={"file": ("a.wav", AUDIO, "audio/wav")}, headers=auth_headers
    )
    assert resp.status_code == 413
    assert resp.json()["detail"] == "Uploaded file exceeds MAX_UPLOAD_MB"
    assert fake_r.keys("task:*") == []
    assert os.listdir(settings.UPLOAD_DIR) == []  # 半截文件已清理


def test_submit_file_removed_when_task_store_down(client, auth_headers, monkeypatch):
    def _down(*a, **k):
        raise redis.exceptions.ConnectionError("redis down")

    monkeypatch.setattr(client.app.state.redis, "eval", _down)
    resp = client.post(
        SUBMIT, files={"file": ("a.wav", AUDIO, "audio/wav")}, headers=auth_headers
    )
    assert resp.status_code == 503
    assert os.listdir(settings.UPLOAD_DIR) == []  # 登记失败不留孤儿文件


def test_submit_file_removed_when_backlog_full(client, auth_headers, monkeypatch):
    monkeypatch.setattr(settings, "MAX_PENDING_TASKS", 0)
    resp = client.post(
        SUBMIT, files={"file": ("a.wav", AUDIO, "audio/wav")}, headers=auth_headers
    )
    assert resp.status_code == 429
    assert os.listdir(settings.UPLOAD_DIR) == []


def test_submit_default_model(client, auth_headers, fake_r):
    resp = client.post(SUBMIT, data={"file_url": "https://x/a.wav"}, headers=auth_headers)
    assert resp.status_code == 200
    tid = resp.json()["task_id"]
    assert task_store.get(fake_r, tid)["model"] == "fun-asr-nano"


def test_submit_wrong_model_400_no_record(client, auth_headers, fake_r):
    resp = client.post(
        SUBMIT,
        data={"file_url": "https://x/a.wav", "model": "funasr-standard"},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert "asr-service-align" in resp.json()["detail"]
    assert fake_r.keys("task:*") == []  # 校验先于落库


def test_missing_auth_422(client):
    assert client.post(SUBMIT, data={"file_url": "https://x/a.wav"}).status_code == 422


def test_bad_bearer_401(client):
    resp = client.post(
        SUBMIT, data={"file_url": "https://x/a.wav"}, headers={"Authorization": "Basic abc"}
    )
    assert resp.status_code == 401


def test_wrong_key_401(client):
    resp = client.post(
        SUBMIT, data={"file_url": "https://x/a.wav"}, headers={"Authorization": "Bearer wrong"}
    )
    assert resp.status_code == 401


def test_submit_backlog_429(client, auth_headers, monkeypatch):
    monkeypatch.setattr(settings, "MAX_PENDING_TASKS", 0)
    resp = client.post(SUBMIT, data={"file_url": "https://x/a.wav"}, headers=auth_headers)
    assert resp.status_code == 429
    assert resp.json()["detail"] == "Too many pending tasks; retry later"


def test_query_invalid_uuid_400(client, auth_headers):
    resp = client.get(QUERY, params={"task_id": "not-a-uuid"}, headers=auth_headers)
    assert resp.status_code == 400 and resp.json()["detail"] == "Invalid task_id format"


def test_query_missing_404(client, auth_headers):
    resp = client.get(
        QUERY, params={"task_id": "00000000-0000-0000-0000-000000000000"}, headers=auth_headers
    )
    assert resp.status_code == 404 and resp.json()["detail"] == "Task not found"


def _non_none_keys(resp):
    return {k for k, v in resp.json().items() if v is not None}


def test_query_four_states_field_sets(client, auth_headers, seed_task):
    for status in ("pending", "processing"):
        tid = seed_task(status=status)
        resp = client.get(QUERY, params={"task_id": tid}, headers=auth_headers)
        assert resp.status_code == 200
        assert _non_none_keys(resp) == {"task_id", "task_status"}
        assert resp.json()["task_status"] == status

    tid = seed_task(status="completed")
    resp = client.get(QUERY, params={"task_id": tid}, headers=auth_headers)
    assert _non_none_keys(resp) == {"task_id", "task_status", "text", "language", "duration", "segments"}

    tid = seed_task(status="failed")
    resp = client.get(QUERY, params={"task_id": tid}, headers=auth_headers)
    assert _non_none_keys(resp) == {"task_id", "task_status", "error"}


def test_completed_speaker_null_and_language_echo(client, auth_headers, seed_task):
    tid = seed_task(status="completed", language="zh")
    resp = client.get(QUERY, params={"task_id": tid}, headers=auth_headers)
    body = resp.json()
    assert body["language"] == "zh"  # 回显原值而非内部映射"中文"
    assert all(seg["speaker"] is None for seg in body["segments"])


def test_completed_corrupt_result_fallback(client, auth_headers, seed_task, fake_r):
    tid = seed_task(status="completed")
    fake_r.hset(task_store.task_key(tid), "result", "{broken")
    resp = client.get(QUERY, params={"task_id": tid}, headers=auth_headers)
    assert resp.status_code == 200
    assert _non_none_keys(resp) == {"task_id", "task_status"}


def test_expired_task_404(client, auth_headers, seed_task, fake_r):
    tid = seed_task(status="completed")
    fake_r.delete(task_store.task_key(tid))  # 模拟 TTL 过期
    assert client.get(QUERY, params={"task_id": tid}, headers=auth_headers).status_code == 404


def test_redis_down_503(client, auth_headers, monkeypatch):
    def _down(*a, **k):
        raise redis.exceptions.ConnectionError("redis down")

    monkeypatch.setattr(client.app.state.redis, "eval", _down)
    monkeypatch.setattr(client.app.state.redis, "hgetall", _down)
    resp = client.post(SUBMIT, data={"file_url": "https://x/a.wav"}, headers=auth_headers)
    assert resp.status_code == 503 and resp.json()["detail"] == "Task store unavailable"
    resp = client.get(
        QUERY, params={"task_id": "00000000-0000-0000-0000-000000000000"}, headers=auth_headers
    )
    assert resp.status_code == 503


def test_redis_timeout_503(client, auth_headers, monkeypatch):
    """I1 回归：读超时（黑洞连接）与连接拒绝同映射 503，而非 500。"""

    def _timeout(*a, **k):
        raise redis.exceptions.TimeoutError("redis read timeout")

    monkeypatch.setattr(client.app.state.redis, "eval", _timeout)
    monkeypatch.setattr(client.app.state.redis, "hgetall", _timeout)
    resp = client.post(SUBMIT, data={"file_url": "https://x/a.wav"}, headers=auth_headers)
    assert resp.status_code == 503 and resp.json()["detail"] == "Task store unavailable"
    resp = client.get(
        QUERY, params={"task_id": "00000000-0000-0000-0000-000000000000"}, headers=auth_headers
    )
    assert resp.status_code == 503


def test_health_has_timestamp_available(client):
    body = client.get("/health").json()
    assert "timestamp_available" in body and "available" in body


def test_submit_enable_speaker_stored_in_redis(client, auth_headers, fake_r):
    resp = client.post(
        SUBMIT,
        data={"file_url": "https://x/a.wav", "enable_speaker": "true"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    h = task_store.get(fake_r, resp.json()["task_id"])
    assert h["enable_speaker"] == "1"


def test_submit_enable_speaker_default_off(client, auth_headers, fake_r):
    resp = client.post(SUBMIT, data={"file_url": "https://x/a.wav"}, headers=auth_headers)
    assert resp.status_code == 200
    assert task_store.get(fake_r, resp.json()["task_id"])["enable_speaker"] == "0"


def test_submit_enable_speaker_when_disabled_400_no_file_or_record(
    client, auth_headers, fake_r, monkeypatch
):
    monkeypatch.setattr(settings, "SPK_ENABLED", False)
    resp = client.post(
        SUBMIT,
        data={"enable_speaker": "true"},
        files={"file": ("a.wav", AUDIO, "audio/wav")},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert "SPK_ENABLED=false" in resp.json()["detail"]
    assert fake_r.keys("task:*") == []
    assert not os.path.exists(settings.UPLOAD_DIR)  # 校验先于落盘，无孤儿文件


def test_submit_enable_speaker_disabled_still_accepted(client, auth_headers, fake_r):
    """SPK_ENABLED=false 只拒绝显式开启的请求，默认请求不受影响。"""
    resp = client.post(SUBMIT, data={"file_url": "https://x/a.wav"}, headers=auth_headers)
    assert resp.status_code == 200
    assert task_store.get(fake_r, resp.json()["task_id"])["enable_speaker"] == "0"


def test_health_includes_speaker_available(client, monkeypatch):
    from app.api.v1.endpoints import asr as asr_ep
    from app.services import nano_runtime, speaker_diarization

    monkeypatch.setattr(asr_ep, "get_status", nano_runtime.get_status)
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: object())
    monkeypatch.setattr(speaker_diarization, "_spk_model", None)
    monkeypatch.setattr(speaker_diarization, "_spk_load_failed", False)
    monkeypatch.setattr(
        speaker_diarization,
        "_build_spk_model",
        lambda: (_ for _ in ()).throw(AssertionError("/health 不得触发 cam++ 冷加载")),
    )
    body = client.get("/health").json()
    assert body["speaker_available"] is True
    assert speaker_diarization._spk_model is None

    monkeypatch.setattr(speaker_diarization, "_spk_load_failed", True)
    assert client.get("/health").json()["speaker_available"] is False


def test_submit_ok_when_engine_unavailable(client, auth_headers, monkeypatch):
    from app.api.v1.endpoints import asr as asr_ep

    monkeypatch.setattr(
        asr_ep,
        "get_status",
        lambda: {"available": False, "model": settings.NANO_MODEL, "device": "cuda:0",
                 "hotword_supported": True, "timestamp_available": True},
    )
    resp = client.post(SUBMIT, data={"file_url": "https://x/a.wav"}, headers=auth_headers)
    assert resp.status_code == 200  # 登记与引擎可用性解耦


def test_live_no_deps(client, monkeypatch):
    from app.api.v1.endpoints import asr as asr_ep

    def _boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(asr_ep, "get_status", _boom)
    monkeypatch.setattr(client.app.state.redis, "ping", _boom)
    resp = client.get("/live")
    assert resp.status_code == 200 and resp.json() == {"status": "alive"}


def test_ready_reflects_engine_and_redis(client, monkeypatch):
    from app.api.v1.endpoints import asr as asr_ep

    assert client.get("/ready").status_code == 200  # 均正常

    def _unavailable():
        return {"available": False, "model": settings.NANO_MODEL, "device": "cuda:0",
                "hotword_supported": True, "timestamp_available": True}

    monkeypatch.setattr(asr_ep, "get_status", _unavailable)
    assert client.get("/ready").status_code == 503
    monkeypatch.undo()

    def _down(*a, **k):
        raise redis.exceptions.ConnectionError("down")

    monkeypatch.setattr(client.app.state.redis, "ping", _down)
    assert client.get("/ready").status_code == 503


def test_root_service_info(client):
    body = client.get("/").json()
    assert body["service"] == "ASR-Service-Nano" and body["docs"] == "/docs"