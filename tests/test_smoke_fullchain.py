"""GPU 冒烟（目标机 make test-gpu）：真实引擎跑模型包 example 音频的全链路。

Mac/无 CUDA 环境由 conftest 自动 skip。
"""

import time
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
    assert all(seg["spk"] is None for seg in out["sentence_info"])  # 默认路径不做说话人分离


def test_fullchain_with_speaker_diarization():
    """enable_speaker=True 真实链路：强制 VAD + cam++ 声纹聚类，每句都带 "Speaker N" 可映射的 spk 索引。"""
    from app.core.config import settings as cfg
    from app.services import speaker_diarization

    spk_dir = Path(cfg.MODELS_DIR) / cfg.FUNASR_SPK_MODEL
    if not spk_dir.is_dir() and "/" in cfg.FUNASR_SPK_MODEL:  # 远端模型 ID 且未预下载
        pytest.skip(f"CAM++ 模型未下载，先运行 scripts/download_models.py: {spk_dir}")
    audio = str(_example())
    t0 = time.perf_counter()
    baseline = nano_runtime.transcribe_local(audio)
    t_base = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = nano_runtime.transcribe_local(audio, enable_speaker=True)
    t_spk = time.perf_counter() - t0
    print(f"\n[spk-smoke] enable_speaker=False {t_base:.2f}s | enable_speaker=True {t_spk:.2f}s")
    assert out["sentence_info"], "开启说话人分离后不应无结果"
    assert out["text"].strip() != ""
    assert len(out["sentence_info"]) >= len(baseline["sentence_info"])  # 句级粒度不会比段级更粗
    spk_ids = []
    prev_start = -1
    for seg in out["sentence_info"]:
        assert isinstance(seg["spk"], int) and seg["spk"] >= 0
        assert seg["end"] >= seg["start"] >= prev_start  # 句级切分后时间仍单调
        prev_start = seg["start"]
        spk_ids.append(seg["spk"])
    assert spk_ids[0] == 0  # 按首次出现顺序从 0 编号
    assert set(spk_ids) == set(range(max(spk_ids) + 1))  # 连续不跳号
    assert speaker_diarization.is_available()  # 真实加载成功后 /health 如实反映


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
