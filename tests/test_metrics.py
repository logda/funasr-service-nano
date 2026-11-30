"""/metrics 单测：submit/complete/failed/retry 计数与积压深度（断言增量，计数器全局共享）。"""

import fakeredis
import pytest
from prometheus_client import REGISTRY

from app.services import task_store
from app.services.file_utils import DownloadHTTPError
from app.services.nano_runtime import EngineError
from app.workers import asr_worker

SUBMIT = "/v1/audio/transcriptions-asyn/submit"

_NANO = {
    "key": "x",
    "text": "ok",
    "timestamp": [],
    "sentence_info": [{"text": "ok", "start": 0, "end": 1000, "timestamp": [], "spk": 0}],
}


def _val(name):
    return REGISTRY.get_sample_value(name) or 0.0


@pytest.fixture
def r():
    return fakeredis.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True)


def _submit_claim(r):
    task_store.ensure_group(r)
    tid = task_store.submit(r, {"file_url": "https://x/a.wav"})
    task_store.claim(r, "inst-m")
    return tid


def test_submit_increments_and_depth(client, auth_headers):
    before = _val("asr_tasks_submitted_total")
    resp = client.post(SUBMIT, data={"file_url": "https://x/a.wav"}, headers=auth_headers)
    assert resp.status_code == 200
    assert _val("asr_tasks_submitted_total") == before + 1
    m = client.get("/metrics")
    assert m.status_code == 200
    assert "asr_tasks_submitted_total" in m.text and "asr_pending_depth" in m.text
    assert _val("asr_pending_depth") == 1.0  # 新 FakeServer，stream 长度 1


def test_process_one_completed_counter(r, monkeypatch, tmp_path):
    before = _val("asr_tasks_completed_total")
    monkeypatch.setattr(asr_worker, "download_file", lambda u, t: str(tmp_path / "a.wav"))
    monkeypatch.setattr(asr_worker, "transcribe_local", lambda p, hotword=None, language=None: _NANO)
    asr_worker.process_one(r, "inst-m", _submit_claim(r))
    assert _val("asr_tasks_completed_total") == before + 1


def test_process_one_failed_counter(r, monkeypatch):
    before_f = _val("asr_tasks_failed_total")
    before_r = _val("asr_tasks_retried_total")

    def _404(u, t):
        raise DownloadHTTPError(404, u)

    monkeypatch.setattr(asr_worker, "download_file", _404)
    asr_worker.process_one(r, "inst-m", _submit_claim(r))
    assert _val("asr_tasks_failed_total") == before_f + 1  # 终态 failed 才计
    assert _val("asr_tasks_retried_total") == before_r


def test_process_one_retry_counter(r, monkeypatch, tmp_path):
    before_f = _val("asr_tasks_failed_total")
    before_r = _val("asr_tasks_retried_total")
    monkeypatch.setattr(asr_worker, "download_file", lambda u, t: str(tmp_path / "a.wav"))

    def _oom(p, hotword=None, language=None):
        raise EngineError("oom")

    monkeypatch.setattr(asr_worker, "transcribe_local", _oom)
    asr_worker.process_one(r, "inst-m", _submit_claim(r))
    assert _val("asr_tasks_retried_total") == before_r + 1
    assert _val("asr_tasks_failed_total") == before_f