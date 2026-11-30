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