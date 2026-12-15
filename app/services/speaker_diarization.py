"""CAM++ 说话人分离（spec: docs/superpowers/specs/2026-12-15-campp-speaker-diarization-design.md）。

分两层：
- 纯逻辑层（本模块顶层仅依赖标准库/numpy，Mac 无 GPU 可直接单测）：
  split_segment_by_punctuation 按句末标点 + CTC 字级时间戳把 VAD 段拆成句级；
  assign_speakers 把聚类出的说话人区间按累计重叠归属到每句并按首次出现重编号。
- 引擎层（torch/funasr 全部函数内懒 import）：懒加载 CAM++ 声纹模型、切窗提声纹、安全聚类。
"""

import re
import threading
import unicodedata
from pathlib import Path
from typing import Optional

import numpy as np

from app.core.config import settings

# 聚类后端分界（与 funasr ClusterBackend.forward 一致）：<20 不聚类；<2048 谱聚类；>=2048 umap+hdbscan
_SPECTRAL_MAX = 2048


class SpkEngineError(Exception):
    """说话人模型加载/推理失败——可重试（nano_runtime 转为 EngineError）。"""


# 句末标点（中英文）+ 其后紧跟的闭合标点；英文句号前后均不能是数字（不劈开 3.14）；“…”不作断点
_SENT_END_RE = re.compile(r".+?(?:[。！？!?；;]+|(?:(?<!\d)\.(?!\d))+)[”’」』\"'）)]*|.+$", re.S)


def _content_len(s: str) -> int:
    """去除标点与空白后的有效字符数（用于子句/token 的字符占比对齐）。"""
    return sum(1 for ch in s if not ch.isspace() and unicodedata.category(ch)[0] != "P")


def _merge_punct_only(clauses: list[str]) -> list[str]:
    """纯标点子句（如末尾孤立的“…”）并入前一句；出现在句首则并入后一句。"""
    merged: list[str] = []
    leading = ""
    for c in clauses:
        if _content_len(c) == 0:
            if merged:
                merged[-1] += c
            else:
                leading += c
        else:
            merged.append(leading + c)
            leading = ""
    if leading and merged:
        merged[-1] += leading
    return merged or ([leading] if leading else [])


def _parse_tokens(
    raw_timestamps: Optional[list], seg_start_ms: int
) -> Optional[list[tuple[int, int, int]]]:
    """CTC 字级时间戳 → [(有效字符数, start_ms, end_ms), ...]（已回加段偏移）。

    任一条缺少时间或非数字则整段视为无时间戳，返回 None。
    """
    if not raw_timestamps:
        return None
    toks: list[tuple[int, int, int]] = []
    for ts in raw_timestamps:
        try:
            s = round(float(ts["start_time"]) * 1000) + seg_start_ms
            e = round(float(ts["end_time"]) * 1000) + seg_start_ms
        except (KeyError, TypeError, ValueError):
            return None
        toks.append((_content_len(str(ts.get("token", ""))) or 1, s, max(e, s)))
    return toks


def split_segment_by_punctuation(
    text: str,
    seg_start_ms: int,
    seg_end_ms: int,
    raw_timestamps: Optional[list],
    *,
    timestamp_enabled: bool = True,
) -> list[dict]:
    """按句末标点把单个 VAD 段文本拆成句级片段，并用 CTC 字级时间戳对齐起止时间。

    返回 [{"text", "start", "end", "timestamp": [[s, e], ...]}]，时间均为全文件绝对毫秒。
    只有一个子句、时间戳关闭/缺失/非法时不切分，返回单条原 VAD 段（timestamp 为空）。
    """
    text = (text or "").strip()
    tokens = _parse_tokens(raw_timestamps, seg_start_ms) if timestamp_enabled else None
    clauses: list[str] = []
    for m in _SENT_END_RE.finditer(text):
        raw = m.group(0)
        lead = raw[: len(raw) - len(raw.lstrip())]
        if lead and clauses:
            clauses[-1] += lead  # 句间空白归前一句：拼接后的全文不丢空格
        core = raw.strip()
        if core:
            clauses.append(core)
    clauses = _merge_punct_only(clauses)
    if len(clauses) <= 1 or tokens is None:
        ts = [[s, e] for _, s, e in tokens] if tokens else []
        return [{"text": text, "start": seg_start_ms, "end": seg_end_ms, "timestamp": ts}]

    clause_lens = [_content_len(c) for c in clauses]
    total_clause = sum(clause_lens)
    n_tok = len(tokens)
    tok_cum_end = []
    acc = 0
    for length, _, _ in tokens:
        acc += length
        tok_cum_end.append(acc)

    def _containing(pos: int) -> int:
        for i, end in enumerate(tok_cum_end):
            if end > pos:
                return i
        return n_tok - 1

    exact = acc == total_clause

    def _token_range(cs: int, ce: int) -> tuple[int, int]:
        if exact:
            return _containing(cs), _containing(ce - 1)
        # LLM 文本与 CTC token 字符数不一致（如阿拉伯数字 vs 中文数字）：按字符占比映射 token 索引
        first = min(n_tok - 1, int(cs / total_clause * n_tok + 0.5))
        last = min(n_tok - 1, max(first, int(ce / total_clause * n_tok + 0.5) - 1))
        return first, last

    out: list[dict] = []
    cs = 0
    prev_raw: Optional[tuple[int, int]] = None
    for clause, length in zip(clauses, clause_lens):
        ce = cs + length
        first, last = _token_range(cs, ce)
        start, end = tokens[first][1], tokens[last][2]
        if start >= end or (start, end) == prev_raw:
            # 多个短句挤在同一 token（或 token 时间退化）：在父区间内按字符占比线性插值
            span = seg_end_ms - seg_start_ms
            start = seg_start_ms + round(span * cs / total_clause)
            end = seg_start_ms + round(span * ce / total_clause)
        else:
            prev_raw = (start, end)
        out.append(
            {
                "text": clause,
                "start": start,
                "end": end,
                "timestamp": [[tokens[i][1], tokens[i][2]] for i in range(first, last + 1)],
            }
        )
        cs = ce

    # 单调性与边界夹紧：首句 start >= seg_start、末句 end <= seg_end、每句 start <= end、start 不倒退
    prev_start = seg_start_ms
    for seg in out:
        s = min(max(seg["start"], prev_start), seg_end_ms)
        e = min(max(seg["end"], s), seg_end_ms)
        seg["start"], seg["end"] = s, e
        prev_start = s
    return out


def assign_speakers(
    sentences: list[dict], sd_time_list: list[tuple[float, float, int]] | list[list]
) -> list[dict]:
    """把说话人区间（秒）归属到每个句子（毫秒），原地写入 "spk" 并返回。

    取与该句累计重叠最大的说话人（而非 FunASR 原生 distribute_spk 的单区间 max_overlap）；
    全部零重叠时取距句中点最近的区间。最后按首次出现顺序重编号为 0, 1, 2, ...
    """
    if not sd_time_list:
        for s in sentences:
            s["spk"] = 0
        return sentences
    spans = [(float(st) * 1000, float(ed) * 1000, int(spk)) for st, ed, spk in sd_time_list]
    for s in sentences:
        s_st, s_ed = float(s.get("start", 0)), float(s.get("end", 0))
        overlap: dict[int, float] = {}
        for st, ed, spk in spans:
            ov = min(s_ed, ed) - max(s_st, st)
            if ov > 0:
                overlap[spk] = overlap.get(spk, 0.0) + ov
        if overlap:
            spk = max(overlap, key=overlap.get)
        else:
            mid = (s_st + s_ed) / 2
            spk = min(spans, key=lambda x: max(x[0] - mid, mid - x[1], 0.0))[2]
        s["spk"] = spk
    order: dict[int, int] = {}
    for s in sentences:
        raw = s["spk"]
        if raw not in order:
            order[raw] = len(order)
        s["spk"] = order[raw]
    return sentences


# ===== 引擎层：torch/funasr 全部函数内懒 import =====

_spk_model = None
_spk_load_failed = False
_spk_lock = threading.Lock()
_spk_infer_lock = threading.Lock()  # CAM++ 实例非线程安全，多 worker 共用单例时串行推理


def is_available() -> bool:
    """SPK_ENABLED 且未发生过加载失败；绝不触发模型冷加载。"""
    return bool(settings.SPK_ENABLED and not _spk_load_failed)


def _build_spk_model():
    """构造 CAM++ 声纹模型（仅在 _spk_lock 内调用）。"""
    from funasr import AutoModel

    local = Path(settings.MODELS_DIR) / settings.FUNASR_SPK_MODEL
    model = str(local) if local.is_dir() else settings.FUNASR_SPK_MODEL
    return AutoModel(model=model, device=settings.SPK_DEVICE, disable_update=True)


def _get_spk_model():
    """双检锁单例；构造失败置 _spk_load_failed 并抛 SpkEngineError（可重试）。"""
    global _spk_model, _spk_load_failed
    if _spk_model is not None:
        return _spk_model
    with _spk_lock:
        if _spk_model is not None:
            return _spk_model
        try:
            model = _build_spk_model()
        except Exception as exc:
            _spk_load_failed = True
            raise SpkEngineError(f"说话人模型初始化失败: {exc}") from exc
        _spk_load_failed = False
        _spk_model = model
        return model


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def sanitize_cluster_labels(labels: np.ndarray, embs: np.ndarray) -> np.ndarray:
    """消除 HDBSCAN 的 -1 噪声标签与跳号簇，输出连续的 0..K-1。

    -1 点按余弦相似度归入最近的有效簇中心；全为 -1 时统一置 0。
    不清洗直接送 merge_by_cos 会因空簇均值产生 NaN。
    """
    labels = np.asarray(labels).astype(np.int64)
    if labels.size == 0:
        return labels
    valid = labels >= 0
    if not valid.any():
        return np.zeros(labels.shape, dtype=np.int64)
    uniq = np.unique(labels[valid])
    centers = _l2_normalize(np.stack([embs[labels == u].mean(0) for u in uniq]))
    if not valid.all():
        sim = _l2_normalize(np.asarray(embs[~valid], dtype=np.float32)) @ centers.T
        labels[~valid] = uniq[np.argmax(sim, axis=1)]
    remap = {int(u): i for i, u in enumerate(uniq)}
    return np.array([remap[int(lab)] for lab in labels], dtype=np.int64)


def _cluster_embeddings(cluster, embs: np.ndarray, merge_thr: float) -> np.ndarray:
    """复刻 ClusterBackend.forward 的分派，但在 merge_by_cos 之前清洗噪声/跳号标签。"""
    n = embs.shape[0]
    if n < 20:
        return np.zeros(n, dtype=np.int64)
    if n < _SPECTRAL_MAX:
        labels = cluster.spectral_cluster(embs, None)
    else:
        labels = cluster.umap_hdbscan_cluster(embs)
    labels = sanitize_cluster_labels(labels, embs)
    if labels.max() >= 1:
        labels = np.asarray(cluster.merge_by_cos(labels, embs, merge_thr))
    return labels


def _run_campplus_backend(
    vad_segs: list, spk_model, merge_thr: float
) -> list[tuple[float, float, int]]:
    """sv_chunk 切窗 → 声纹提取 → 安全聚类 → postprocess 合并成说话人区间（秒）。"""
    from funasr.models.campplus.cluster_backend import ClusterBackend
    from funasr.models.campplus.utils import postprocess, sv_chunk

    # 先排序再推理：chunks / embs / labels 下标严格一一对应
    chunks = sorted(sv_chunk(vad_segs), key=lambda c: c[0])
    if not chunks:
        return []
    with _spk_infer_lock:
        spk_res = spk_model.generate(input=[ch[2] for ch in chunks], cache={}, is_final=True)
    parts = []
    for r in spk_res or []:
        emb = r["spk_embedding"]
        if hasattr(emb, "detach"):
            emb = emb.detach().cpu().numpy()
        emb = np.asarray(emb, dtype=np.float32)
        parts.append(emb.reshape(1, -1) if emb.ndim == 1 else emb)
    if not parts:
        return []
    embs = np.concatenate(parts, axis=0)
    if len(embs) != len(chunks):
        raise SpkEngineError(f"声纹数量 {len(embs)} 与切片数量 {len(chunks)} 不一致")
    labels = _cluster_embeddings(ClusterBackend(merge_thr=merge_thr), embs, merge_thr)
    sv_output = postprocess(chunks, None, labels, embs)
    return [(float(st), float(ed), int(spk)) for st, ed, spk in sv_output]


def diarize_segments(segments: list[tuple[int, int, np.ndarray]]) -> list[tuple[float, float, int]]:
    """VAD 段 [(start_ms, end_ms, wav_16k), ...] → 说话人区间 [(start_sec, end_sec, spk_id), ...]。

    spk_id 已按首次出现顺序从 0 连续编号（postprocess 内部 correct_labels）。
    """
    if not segments:
        return []
    vad_segs = [[s / 1000.0, e / 1000.0, w] for s, e, w in segments if len(w) > 0]
    if not vad_segs:
        return []
    try:
        model = _get_spk_model()
        return _run_campplus_backend(vad_segs, model, settings.SPK_MERGE_THR)
    except SpkEngineError:
        raise
    except Exception as exc:
        raise SpkEngineError(f"说话人分离失败: {exc}") from exc
