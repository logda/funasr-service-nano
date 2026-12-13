"""nano_runtime 纯函数层单测：热词清洗 / language 映射 / 归一化 / 偏移 / CTC 降级。"""

from app.core.config import settings
from app.services.nano_runtime import (
    LANGUAGE_MAP,
    AudioDecodeError,
    EngineError,
    _normalize_hotword,
    _resolve_hotword,
    assemble_result,
    map_language,
    max_new_tokens_for,
    offset_timestamps,
)


def test_hotword_split_dedup_order():
    assert _normalize_hotword("希壤, 数智人，希壤;元宇宙|希壤") == ["希壤", "数智人", "元宇宙"]


def test_hotword_url_dropped():
    assert _normalize_hotword("https://evil/x http://a/b 正常词") == ["正常词"]


def test_hotword_empty():
    assert _normalize_hotword("") == []
    assert _normalize_hotword(None) == []


def test_hotword_truncation(monkeypatch):
    monkeypatch.setattr(settings, "MAX_HOTWORD_WORDS", 2)
    assert _normalize_hotword("a b c") == ["a", "b"]
    monkeypatch.setattr(settings, "MAX_HOTWORD_WORDS", 100)
    monkeypatch.setattr(settings, "MAX_HOTWORD_CHARS", 3)
    assert _normalize_hotword("ab cd ef") == ["ab"]


def test_hotword_disabled_and_default(monkeypatch):
    monkeypatch.setattr(settings, "DEFAULT_HOTWORDS", "兜底词")
    assert _resolve_hotword("") == ["兜底词"]
    assert _resolve_hotword("请求词") == ["请求词"]
    monkeypatch.setattr(settings, "HOTWORD_ENABLED", False)
    assert _resolve_hotword("任何") == []


def test_language_map():
    assert map_language("zh") == "中文" and map_language("") == "auto"
    assert map_language(None) == "auto" and map_language("fr") == "fr"
    assert LANGUAGE_MAP["yue"] == "粤语" and LANGUAGE_MAP["ko"] == "韩文"
    assert LANGUAGE_MAP["en"] == "English" and LANGUAGE_MAP["ja"] == "日文"


def test_max_new_tokens_cap():
    assert max_new_tokens_for(10) == 80 and max_new_tokens_for(3600) == 512
    assert max_new_tokens_for(0) == 1  # 下限保护


def test_offset_timestamps():
    assert offset_timestamps([[0, 100], [100, 250]], 60000) == [[60000, 60100], [60100, 60250]]
    assert offset_timestamps([], 60000) == []


def test_engine_timeout_sec():
    from app.services.nano_engine import engine_timeout_sec

    assert engine_timeout_sec(1) == 120.0  # 低于下限取下限
    assert engine_timeout_sec(5) == 300.0  # 超过下限后按段数累加
    assert engine_timeout_sec(60) == 3600.0  # 默认每段 60 秒


def test_engine_timeout_sec_follows_setting(monkeypatch):
    from app.services.nano_engine import engine_timeout_sec

    monkeypatch.setattr(settings, "ENGINE_TIMEOUT_PER_SEGMENT_SEC", 10)
    assert engine_timeout_sec(5) == 120.0
    assert engine_timeout_sec(20) == 200.0


def test_word_timestamps_ms():
    from app.services.nano_runtime import word_timestamps_ms

    res = {
        "timestamps": [
            {"token": "开", "start_time": 0.78, "end_time": 0.84, "score": 0.97},
            {"token": "饭", "start_time": 1.0, "end_time": 1.235},
        ]
    }
    assert word_timestamps_ms(res, 60000) == [[60780, 60840], [61000, 61235]]


def test_word_timestamps_ms_degrades_to_empty():
    from app.services.nano_runtime import word_timestamps_ms

    assert word_timestamps_ms({}, 0) == []
    assert word_timestamps_ms({"timestamps": None}, 0) == []
    assert word_timestamps_ms({"timestamps": [{"token": "开"}]}, 0) == []
    assert word_timestamps_ms({"timestamps": [{"start_time": "x", "end_time": 1}]}, 0) == []


def test_word_timestamps_ms_disabled(monkeypatch):
    from app.services.nano_runtime import word_timestamps_ms

    res = {"timestamps": [{"start_time": 0.0, "end_time": 1.0}]}
    assert word_timestamps_ms(res, 0) == [[0, 1000]]
    monkeypatch.setattr(settings, "TIMESTAMP_ENABLED", False)
    assert word_timestamps_ms(res, 0) == []


def test_assemble_result_shape():
    segs = [
        {"text": "你好", "start": 0, "end": 2000, "timestamp": [[0, 500], [500, 2000]]},
        {"text": "世界", "start": 60000, "end": 61000, "timestamp": []},
    ]
    out = assemble_result("audio", segs)
    assert out["key"] == "audio" and out["text"] == "你好世界"
    assert out["timestamp"] == [[0, 500], [500, 2000]]
    assert out["sentence_info"][1]["spk"] == 0
    assert out["sentence_info"][1]["start"] == 60000
    assert out["sentence_info"][0]["text"] == "你好"


def test_ctc_degraded_empty_word_timestamps():
    segs = [
        {"text": "段一", "start": 0, "end": 30000, "timestamp": []},
        {"text": "段二", "start": 60000, "end": 90000, "timestamp": []},
    ]
    out = assemble_result("k", segs)
    assert out["timestamp"] == []  # 不伪造字级
    assert out["sentence_info"][1]["end"] == 90000  # 段级保留


def test_typed_errors_exist():
    assert issubclass(AudioDecodeError, Exception)
    assert issubclass(EngineError, Exception)


# ===== Task 7: 引擎管线（mock 接缝，Mac 可跑）=====

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from app.services import nano_runtime  # noqa: E402


class _FakeEngine:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def generate(self, wavs, **kwargs):
        self.calls.append({"n_wavs": len(wavs), **kwargs})
        return self.results


def _wav(sec: float) -> np.ndarray:
    return np.zeros(int(sec * 16000), dtype=np.float32)


def test_transcribe_pipeline_offsets_and_params(monkeypatch):
    wav = _wav(90)
    fake = _FakeEngine(
        [
            {"text": "你好", "timestamp": [[0, 1000]]},
            {"text": "世界", "timestamp": [[0, 500]]},
        ]
    )
    monkeypatch.setattr(nano_runtime, "_load_waveform", lambda p: wav)
    monkeypatch.setattr(
        nano_runtime,
        "_vad_segments",
        lambda w: [(0, 30000, w[: 30 * 16000]), (60000, 90000, w[60 * 16000 :])],
    )
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: fake)
    out = nano_runtime.transcribe_local("/tmp/meeting.wav", hotword="希壤", language="zh")
    kw = fake.calls[0]
    assert kw["temperature"] == 0.0 and kw["repetition_penalty"] == 1.0
    assert kw["language"] == "中文" and kw["hotwords"] == ["希壤"]
    assert kw["max_new_tokens"] == 240  # 30s * 8
    assert kw["n_wavs"] == 2  # 批量一次调用
    assert out["key"] == "meeting" and out["text"] == "你好世界"
    assert out["sentence_info"][1]["timestamp"] == [[60000, 60500]]  # 偏移回加
    assert out["timestamp"] == [[0, 1000], [60000, 60500]]


def test_short_audio_single_segment_passthrough(monkeypatch):
    wav = _wav(5)
    fake = _FakeEngine([{"text": "短音频", "timestamp": [[0, 100]]}])

    def _no_vad(w):
        raise AssertionError("短音频不应触发 VAD 切段")

    monkeypatch.setattr(nano_runtime, "_load_waveform", lambda p: wav)
    monkeypatch.setattr(nano_runtime, "_vad_segments", _no_vad)
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: fake)
    out = nano_runtime.transcribe_local("/tmp/short.wav")
    assert len(fake.calls) == 1
    assert out["sentence_info"][0]["start"] == 0
    assert out["sentence_info"][0]["end"] == 5000
    assert "hotwords" not in fake.calls[0]  # 空热词不传 kwarg
    assert fake.calls[0]["language"] == "auto"


def test_ctc_degraded_keeps_segment_times(monkeypatch):
    wav = _wav(90)
    fake = _FakeEngine([{"text": "段一"}, {"text": "段二"}])  # 无字级 timestamp
    monkeypatch.setattr(nano_runtime, "_load_waveform", lambda p: wav)
    monkeypatch.setattr(
        nano_runtime,
        "_vad_segments",
        lambda w: [(0, 30000, w[: 30 * 16000]), (60000, 90000, w[60 * 16000 :])],
    )
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: fake)
    out = nano_runtime.transcribe_local("/tmp/x.wav")
    assert out["timestamp"] == []  # 不伪造字级
    assert out["sentence_info"][1]["start"] == 60000
    assert out["sentence_info"][1]["end"] == 90000


def test_decode_error_typed(monkeypatch):
    def _bad(p):
        raise AudioDecodeError("cannot decode")

    monkeypatch.setattr(nano_runtime, "_load_waveform", _bad)
    with pytest.raises(AudioDecodeError):
        nano_runtime.transcribe_local("/tmp/bad.wav")


def test_engine_failure_sets_unavailable(monkeypatch):
    monkeypatch.setattr(nano_runtime, "_engine", None)

    def _boom():
        raise RuntimeError("CUDA OOM")

    monkeypatch.setattr(nano_runtime, "_build_engine", _boom)
    with pytest.raises(EngineError):
        nano_runtime._get_engine()
    status = nano_runtime.get_status()
    assert status["available"] is False  # 不抛，如实反映


def test_get_status_shape(monkeypatch):
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: object())
    monkeypatch.setattr(nano_runtime, "_timestamp_available", True)
    status = nano_runtime.get_status()
    assert set(status) == {"available", "model", "device", "hotword_supported", "timestamp_available"}
    assert status["available"] is True and status["hotword_supported"] is True
    assert status["model"] == settings.NANO_MODEL


def test_concurrent_requests_independent(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    wav = _wav(5)
    fake = _FakeEngine([{"text": "一致", "timestamp": [[0, 100]]}])
    monkeypatch.setattr(nano_runtime, "_load_waveform", lambda p: wav)
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: fake)
    with ThreadPoolExecutor(max_workers=2) as ex:
        outs = list(ex.map(lambda _: nano_runtime.transcribe_local("/tmp/c.wav"), range(2)))
    assert len(fake.calls) == 2  # 每次请求独立 generate
    assert outs[0] == outs[1] and outs[0]["text"] == "一致"


def test_concurrent_generate_serialized(monkeypatch):
    """vLLM 离线 LLM.generate 非线程安全（共享请求队列）：并发进入会串任务输出。"""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    class _OverlapEngine:
        def __init__(self):
            self._guard = threading.Lock()
            self.active = 0
            self.max_active = 0

        def generate(self, wavs, **kwargs):
            with self._guard:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.05)
            with self._guard:
                self.active -= 1
            return [{"text": "x"} for _ in wavs]

    wav = _wav(5)
    fake = _OverlapEngine()
    monkeypatch.setattr(nano_runtime, "_load_waveform", lambda p: wav)
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: fake)
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda _: nano_runtime.transcribe_local("/tmp/c.wav"), range(4)))
    assert fake.max_active == 1  # 同一时刻只允许一个 generate 在引擎内