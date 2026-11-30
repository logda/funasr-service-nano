"""pytest 全局配置：env 覆盖先于 app import；gpu 标记在无 CUDA 环境自动 skip。"""

import os
import tempfile

# 先于任何 app import 固定测试环境（避免读到开发机 .env 的真实密钥/Redis）
os.environ["ASR_API_KEY"] = "smoke-test-key"
os.environ["UPLOAD_DIR"] = tempfile.mkdtemp(prefix="nano-test-uploads-")
os.environ["REDIS_URL"] = "redis://localhost:6379/15"  # 占位；单测用 fakeredis 注入

import pytest  # noqa: E402


def pytest_collection_modifyitems(config, items):
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
    except Exception:
        cuda_ok = False
    if cuda_ok:
        return
    skip_gpu = pytest.mark.skip(reason="CUDA not available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)


# ===== API 契约测试 fixture（Task 9）：共享 FakeServer，mock runtime/worker =====


@pytest.fixture
def fake_server():
    import fakeredis

    return fakeredis.FakeServer()


@pytest.fixture
def fake_r(fake_server):
    import fakeredis

    return fakeredis.FakeRedis(server=fake_server, decode_responses=True)


@pytest.fixture
def auth_headers():
    from app.core.config import settings

    return {"Authorization": f"Bearer {settings.ASR_API_KEY}"}


@pytest.fixture
def client(fake_server, monkeypatch):
    import fakeredis
    import fakeredis.aioredis
    from fastapi.testclient import TestClient

    from app.api.v1.endpoints import asr as asr_ep
    from app.core.config import settings
    from app.services import task_store
    from app.workers import asr_worker

    fake_ar = fakeredis.aioredis.FakeRedis(server=fake_server, decode_responses=True)
    fake_sync = fakeredis.FakeRedis(server=fake_server, decode_responses=True)
    monkeypatch.setattr(task_store, "async_client", lambda: fake_ar)
    monkeypatch.setattr(task_store, "sync_client", lambda: fake_sync)
    monkeypatch.setattr(asr_worker, "start_workers", lambda: None)
    monkeypatch.setattr(asr_worker, "stop_workers", lambda: None)
    monkeypatch.setattr(
        asr_ep,
        "get_status",
        lambda: {
            "available": True,
            "model": settings.NANO_MODEL,
            "device": settings.NANO_DEVICE,
            "hotword_supported": True,
            "timestamp_available": True,
        },
    )

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def seed_task(fake_r):
    """直接经 task_store 写各状态任务；建组先于 submit（id="$" 语义）。"""
    from app.services import task_store

    def _seed(status="pending", language="zh", result=None, error=None):
        task_store.ensure_group(fake_r)
        tid = task_store.submit(fake_r, {"file_url": "https://x/a.wav", "language": language})
        if status in ("processing", "completed", "failed"):
            # 终态写入有 fencing（仅 processing）；Stream FIFO 可能先领到早先种子，循环直到目标
            for _ in range(10):
                if task_store.claim(fake_r, "seed-inst") == tid:
                    break
        if status == "completed":
            task_store.complete(
                fake_r,
                tid,
                result
                or {
                    "task_id": tid,
                    "task_status": "completed",
                    "text": "你好世界",
                    "language": language,
                    "duration": 3.0,
                    "segments": [
                        {"id": 0, "start": 0.0, "end": 2.0, "text": "你好", "speaker": None},
                        {"id": 1, "start": 60.0, "end": 61.0, "text": "世界", "speaker": None},
                    ],
                },
            )
        elif status == "failed":
            task_store.fail_or_retry(fake_r, tid, error or "boom", retryable=False)
        return tid

    return _seed