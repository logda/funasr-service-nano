"""GPU 冒烟（目标机 make test-gpu）：真实引擎跑模型包 example 音频的全链路。

Mac/无 CUDA 环境由 conftest 自动 skip。
"""

from pathlib import Path

import pytest

from app.core.config import settings
from app.services import nano_runtime

pytestmark = pytest.mark.gpu


def _example(name: str = "zh") -> Path:
    audio = Path(settings.MODELS_DIR) / settings.NANO_MODEL / "example" / f"{name}.mp3"
    if not audio.exists():
        pytest.skip(f"示例音频不存在，先运行 scripts/download_models.py: {audio}")
    return audio


def test_fullchain_real_engine():
    out = nano_runtime.transcribe_local(str(_example()))
    assert out["text"].strip() != ""
    assert out["key"] == "zh"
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
    wav = str(_example())
    first = nano_runtime.transcribe_local(wav)
    second = nano_runtime.transcribe_local(wav)
    assert first["text"] == second["text"]


def test_concurrent_transcribe_isolated():
    """两个任务同时转写不同音频：LLM 解码并发进行，结果各归各，不串内容。"""
    from concurrent.futures import ThreadPoolExecutor

    def _run(name, hotword):
        return nano_runtime.transcribe_local(str(_example(name)), hotword=hotword)

    with ThreadPoolExecutor(max_workers=2) as ex:
        task_zh = ex.submit(_run, "zh", "开饭")
        task_en = ex.submit(_run, "en", None)
        out_zh = task_zh.result(timeout=600)
        out_en = task_en.result(timeout=600)

    assert out_zh["key"] == "zh" and out_en["key"] == "en"
    assert out_zh["text"].strip() and out_en["text"].strip()
    assert any("\u4e00" <= ch <= "\u9fff" for ch in out_zh["text"])  # 中文留在中文任务
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in out_en["text"])  # 英文任务里没有中文
