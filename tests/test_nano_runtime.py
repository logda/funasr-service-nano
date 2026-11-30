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