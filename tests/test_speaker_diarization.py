"""speaker_diarization 纯逻辑层 + 懒加载引擎层单测（Mac 无 GPU 可跑：重依赖全部 mock）。"""

import numpy as np
import pytest

from app.core.config import settings
from app.services.speaker_diarization import (
    assign_speakers,
    split_segment_by_punctuation,
)


def test_split_single_sentence_unchanged():
    ts = [
        {"token": "你", "start_time": 0.1, "end_time": 0.3},
        {"token": "好", "start_time": 0.3, "end_time": 0.6},
    ]
    out = split_segment_by_punctuation("你好。", 1000, 2000, ts)
    assert out == [
        {"text": "你好。", "start": 1000, "end": 2000, "timestamp": [[1100, 1300], [1300, 1600]]}
    ]


def test_split_multi_sentences_exact_token_alignment_and_quotes():
    ts = [
        {"token": "你", "start_time": 0.2, "end_time": 0.5},
        {"token": "好", "start_time": 0.5, "end_time": 0.9},
        {"token": "请", "start_time": 1.5, "end_time": 1.8},
        {"token": "讲", "start_time": 1.8, "end_time": 2.2},
    ]
    out = split_segment_by_punctuation("“你好！”请讲。", 10000, 13000, ts)
    assert [s["text"] for s in out] == ["“你好！”", "请讲。"]
    assert out[0]["start"] == 10200 and out[0]["end"] == 10900
    assert out[0]["timestamp"] == [[10200, 10500], [10500, 10900]]
    assert out[1]["start"] == 11500 and out[1]["end"] == 12200
    assert out[1]["timestamp"] == [[11500, 11800], [11800, 12200]]


def test_split_preserves_decimal_and_ellipsis_without_empty_clauses():
    ts = [
        {"token": "版", "start_time": 0.0, "end_time": 0.2},
        {"token": "本", "start_time": 0.2, "end_time": 0.4},
        {"token": "3", "start_time": 0.4, "end_time": 0.5},
        {"token": "14", "start_time": 0.5, "end_time": 0.7},
        {"token": "好", "start_time": 1.0, "end_time": 1.2},
    ]
    out = split_segment_by_punctuation("版本3.14……好！…", 0, 1500, ts)
    # 小数点不切句；末尾孤立标点“…”并入前句，不产生空句
    assert [s["text"] for s in out] == ["版本3.14……好！…"]


def test_split_english_keeps_inter_sentence_whitespace_and_quotes():
    ts = [
        {"token": "Hello", "start_time": 0.0, "end_time": 0.4},
        {"token": "world", "start_time": 0.4, "end_time": 0.9},
        {"token": "Next", "start_time": 1.0, "end_time": 1.3},
        {"token": "one", "start_time": 1.3, "end_time": 1.6},
        {"token": "he", "start_time": 2.0, "end_time": 2.2},
        {"token": "said", "start_time": 2.2, "end_time": 2.6},
    ]
    text = 'Hello world. Next one." He said.'
    out = split_segment_by_punctuation(text, 0, 3000, ts)
    # 句间空白归前一句末尾：segments 文本拼接后与模型直出全文完全一致
    assert [s["text"] for s in out] == ["Hello world. ", 'Next one." ', "He said."]
    assert "".join(s["text"] for s in out) == text
    assert out[1]["start"] == 1000 and out[1]["end"] == 1600
    assert out[2]["start"] == 2000 and out[2]["end"] == 2600


def test_split_english_sentence_ends_with_closing_quote_then_new_sentence():
    ts = [{"token": "Hi", "start_time": 0.0, "end_time": 0.3}]
    text = 'He said "hi." Then left.'
    out = split_segment_by_punctuation(text, 0, 1000, ts)
    # 英文句号前是字母而非数字：在 "hi." 处断句，闭合引号归属前句
    assert [s["text"] for s in out] == ['He said "hi." ', "Then left."]
    assert "".join(s["text"] for s in out) == text
    assert out[0]["start"] == 0 and out[1]["end"] == 1000


def test_split_token_count_mismatch_interpolates_monotonically():
    # LLM 文本 6 个有效字符，CTC 只有 2 个粗粒度 token
    ts = [
        {"token": "hello", "start_time": 0.5, "end_time": 1.5},
        {"token": "world", "start_time": 2.0, "end_time": 3.0},
    ]
    out = split_segment_by_punctuation("一二！三四？五六。", 0, 4000, ts)
    assert len(out) == 3
    for i, seg in enumerate(out):
        assert 0 <= seg["start"] <= seg["end"] <= 4000
        if i > 0:
            assert seg["start"] >= out[i - 1]["start"]


def test_split_degrades_when_timestamps_missing_or_disabled():
    assert split_segment_by_punctuation("甲。乙。", 500, 2500, None) == [
        {"text": "甲。乙。", "start": 500, "end": 2500, "timestamp": []}
    ]
    bad_ts = [{"token": "甲", "start_time": "bad", "end_time": 1.0}]
    assert split_segment_by_punctuation("甲。乙。", 500, 2500, bad_ts) == [
        {"text": "甲。乙。", "start": 500, "end": 2500, "timestamp": []}
    ]
    valid_ts = [
        {"token": "甲", "start_time": 0.1, "end_time": 0.2},
        {"token": "乙", "start_time": 0.3, "end_time": 0.4},
    ]
    assert split_segment_by_punctuation(
        "甲。乙。", 500, 2500, valid_ts, timestamp_enabled=False
    ) == [{"text": "甲。乙。", "start": 500, "end": 2500, "timestamp": []}]


def test_assign_speakers_cumulative_overlap_nearest_and_renumber():
    # 说话人 5 在两小段累计重叠 700ms > 说话人 2 单段 600ms；最后一句无重叠，就近归属；最终按出现顺序重编号 0, 1
    sd = [(0.0, 0.4, 5), (0.4, 1.0, 2), (1.0, 1.3, 5), (5.0, 6.0, 9)]
    sents = [
        {"text": "第一句", "start": 0, "end": 1300},
        {"text": "第二句", "start": 400, "end": 950},
        {"text": "边缘句", "start": 4800, "end": 4900},
    ]
    out = assign_speakers(sents, sd)
    assert [s["spk"] for s in out] == [0, 1, 2]  # 原始 5 -> 0, 2 -> 1, 9 -> 2


def test_assign_speakers_empty_sd_defaults_zero():
    sents = [{"text": "单句", "start": 0, "end": 1000}]
    assert assign_speakers(sents, [])[0]["spk"] == 0


# ===== Task 3: CAM++ 懒加载 / 噪声标签清洗 / diarize_segments 封装 =====

from app.services.speaker_diarization import (  # noqa: E402
    SpkEngineError,
    sanitize_cluster_labels,
)


def test_sanitize_cluster_labels_handles_noise_and_gaps():
    embs = np.array(
        [[1.0, 0.0], [0.95, 0.05], [0.0, 1.0], [0.05, 0.95], [0.9, 0.1]],
        dtype=np.float32,
    )
    # 含跳号簇 (0, 3) 与 HDBSCAN 噪声 (-1，靠近簇 0)
    raw = np.array([0, 0, 3, 3, -1], dtype=np.int64)
    clean = sanitize_cluster_labels(raw, embs)
    assert clean.tolist() == [0, 0, 1, 1, 0]

    # 全为 -1 时兜底全 0
    all_noise = sanitize_cluster_labels(np.array([-1, -1]), embs[:2])
    assert all_noise.tolist() == [0, 0]


def test_is_available_does_not_load_model_and_tracks_failure(monkeypatch):
    from app.services import speaker_diarization as sd

    called = []
    monkeypatch.setattr(sd, "_spk_model", None)
    monkeypatch.setattr(sd, "_spk_load_failed", False)
    monkeypatch.setattr(sd, "_build_spk_model", lambda: called.append(1) or object())

    assert sd.is_available() is True
    assert called == []  # 查询状态绝不触发冷加载

    monkeypatch.setattr(settings, "SPK_ENABLED", False)
    assert sd.is_available() is False
    monkeypatch.setattr(settings, "SPK_ENABLED", True)

    def _boom():
        raise RuntimeError("missing campplus weights")

    monkeypatch.setattr(sd, "_build_spk_model", _boom)
    with pytest.raises(SpkEngineError):
        sd._get_spk_model()
    assert sd.is_available() is False


def test_diarize_segments_pipeline_with_fakes(monkeypatch):
    from app.services import speaker_diarization as sd

    wav_a = np.zeros(16000 * 2, dtype=np.float32)
    wav_b = np.ones(16000 * 2, dtype=np.float32)

    class _FakeSpkModel:
        def generate(self, input, cache=None, is_final=True):
            return [
                {
                    "spk_embedding": np.array(
                        [[1.0, 0.0] if i == 0 else [0.0, 1.0]], dtype=np.float32
                    )
                }
                for i in range(len(input))
            ]

    monkeypatch.setattr(sd, "_get_spk_model", lambda: _FakeSpkModel())
    monkeypatch.setattr(
        sd,
        "_run_campplus_backend",
        lambda vad_segs, spk_model, merge_thr: [(0.0, 2.0, 0), (3.0, 5.0, 1)],
    )
    out = sd.diarize_segments([(0, 2000, wav_a), (3000, 5000, wav_b)])
    assert out == [(0.0, 2.0, 0), (3.0, 5.0, 1)]
    assert sd.diarize_segments([]) == []


def test_diarize_segments_wraps_engine_error(monkeypatch):
    from app.services import speaker_diarization as sd

    def _boom():
        raise RuntimeError("cuda error")

    monkeypatch.setattr(sd, "_get_spk_model", _boom)
    with pytest.raises(SpkEngineError, match="说话人分离失败"):
        sd.diarize_segments([(0, 2000, np.zeros(16000, dtype=np.float32))])


def test_run_campplus_backend_aligns_chunks_and_cleans_labels(monkeypatch):
    """真实 _run_campplus_backend 路径（torch/funasr 以假模块注入）：chunks 排序后与 embs/labels 下标对齐。"""
    import sys
    import types

    from app.services import speaker_diarization as sd

    captured = {}

    class _FakeTorch:
        @staticmethod
        def cat(parts, dim=0):
            return np.concatenate([np.asarray(p) for p in parts], axis=dim)

    class _FakeCluster:
        def __init__(self, merge_thr=0.78):
            captured["merge_thr"] = merge_thr
            self.spectral_cluster = lambda embs, k: np.array([0, 1, 0, 1, 1, 0])
            self.umap_hdbscan_cluster = lambda embs: np.array([0, 1, 0, 1, 1, 0])

        def merge_by_cos(self, labels, embs, thr):
            captured["labels_in"] = np.asarray(labels).tolist()
            return labels

    fake_utils = types.ModuleType("funasr.models.campplus.utils")
    fake_utils.sv_chunk = lambda vad_segs, fs=16000: [
        [1.0, 2.0, np.ones(16000, dtype=np.float32)],
        [0.0, 1.0, np.zeros(16000, dtype=np.float32)],
    ]
    fake_utils.postprocess = lambda chunks, vad, labels, embs: [
        [c[0], c[1], int(lab)] for c, lab in zip(chunks, labels)
    ]
    fake_backend = types.ModuleType("funasr.models.campplus.cluster_backend")
    fake_backend.ClusterBackend = _FakeCluster

    class _FakeSpkModel:
        def generate(self, input, cache=None, is_final=True):
            captured["input_starts"] = [float(w[0]) for w in input]
            return [{"spk_embedding": np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)}]

    for name, mod in {
        "torch": _FakeTorch,
        "funasr": types.ModuleType("funasr"),
        "funasr.models": types.ModuleType("funasr.models"),
        "funasr.models.campplus": types.ModuleType("funasr.models.campplus"),
        "funasr.models.campplus.utils": fake_utils,
        "funasr.models.campplus.cluster_backend": fake_backend,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(sd, "_cluster_embeddings", lambda cluster, embs, thr: np.array([1, 0]))
    out = sd._run_campplus_backend(
        [[0.0, 2.0, np.zeros(32000, dtype=np.float32)]], _FakeSpkModel(), 0.78
    )
    # chunks 按起始时间排序后再送入模型（zeros 片段先于 ones 片段），下标与 embs/labels 严格一一对应
    assert captured["input_starts"] == [0.0, 1.0]
    assert out == [(0.0, 1.0, 1), (1.0, 2.0, 0)]


def test_cluster_embeddings_dispatches_by_size(monkeypatch):
    from app.services import speaker_diarization as sd

    calls = []

    class _Cluster:
        spectral_cluster = None
        umap_hdbscan_cluster = None

        def merge_by_cos(self, labels, embs, thr):
            calls.append(("merge", thr))
            return labels

    c = _Cluster()
    c.spectral_cluster = lambda embs, k: (
        calls.append(("spectral", len(embs))),
        np.zeros(len(embs), dtype=int),
    )[1]
    c.umap_hdbscan_cluster = lambda embs: (
        calls.append(("umap", len(embs))),
        np.array([0] * (len(embs) // 2) + [1] * (len(embs) // 2 - 1) + [-1]),
    )[1]
    base = np.eye(2, dtype=np.float32)

    assert (
        sd._cluster_embeddings(c, np.tile(base, (5, 1)), 0.78).tolist() == [0] * 10
    )  # <20 直接全 0
    assert calls == []
    single = sd._cluster_embeddings(
        c, np.tile(base, (15, 1)), 0.78
    )  # 30 个样本走谱聚类，单簇不合并
    assert calls == [("spectral", 30)] and set(single.tolist()) == {0}
    long_embs = np.tile(base, (1100, 1))  # 2200 个样本走 umap+hdbscan，两簇 + 1 个 -1 噪声
    clean = sd._cluster_embeddings(c, long_embs, 0.78)
    assert calls[-2:] == [("umap", 2200), ("merge", 0.78)]
    assert clean.min() >= 0 and set(clean.tolist()) <= {0, 1}
    assert len(clean) == 2200
