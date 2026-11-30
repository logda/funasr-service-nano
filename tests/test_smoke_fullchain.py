"""GPU 冒烟（目标机 make test-gpu）：真实引擎跑官方 example 音频全链路。

Mac/无 CUDA 环境由 conftest 自动 skip。
"""

from pathlib import Path

import pytest

from app.core.config import settings
from app.services import nano_runtime

pytestmark = pytest.mark.gpu


def _example_wav() -> Path:
    wav = Path(settings.MODELS_DIR) / settings.NANO_MODEL / "example" / "asr_example.wav"
    if not wav.exists():
        pytest.skip(f"示例音频不存在，先运行 scripts/download_models.py: {wav}")
    return wav


def test_fullchain_real_engine():
    out = nano_runtime.transcribe_local(str(_example_wav()))
    assert out["text"].strip() != ""
    assert out["key"] == "asr_example"
    total_ms = 0
    prev_end = -1
    for seg in out["sentence_info"]:
        assert seg["start"] >= prev_end  # 段时间单调递增
        assert seg["end"] > seg["start"]
        prev_end = seg["end"]
        total_ms += seg["end"] - seg["start"]
    assert total_ms > 0


def test_repeat_call_deterministic():
    # 架构 §8 风险 4：同音频连续两次调用结果一致（temperature=0.0）
    wav = str(_example_wav())
    first = nano_runtime.transcribe_local(wav)
    second = nano_runtime.transcribe_local(wav)
    assert first["text"] == second["text"]