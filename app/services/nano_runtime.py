"""Fun-ASR-Nano 引擎 runtime（架构 §4.1/§4.2）。

对外契约与老服务 funasr_runtime 同构（api-design §8）：
- transcribe_local 返回 {key, text, timestamp, sentence_info}，时间单位毫秒；
- get_status 返回 {available, model, device, hotword_supported, timestamp_available, speaker_available}。

解码参数集中常量，API 层禁止透传覆盖（架构 §8 风险 1）。
funasr/torch 全部懒 import：服务层/单测环境（Mac，无 CUDA）不触碰引擎依赖。
"""

import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.services import speaker_diarization

logger = logging.getLogger(__name__)


class AudioDecodeError(Exception):
    """音频不可解码（ffmpeg 兜底后仍失败）——不可重试（架构 §4.5 规则 4）。"""


class EngineError(Exception):
    """引擎不可用 / OOM / 瞬时异常——可重试。"""


# 请求 language → 引擎入参映射（api-design §3.4）；未命中原样透传
LANGUAGE_MAP = {
    "": "auto",
    "zh": "中文",
    "en": "English",
    "ja": "日文",
    "yue": "粤语",
    "ko": "韩文",
}

# 热词允许的分隔符：空白、中英文逗号、顿号、分号、竖线（沿用老服务）
_HOTWORD_SPLIT_RE = re.compile(r"[\s,，、;；|]+")
# URL 形态热词一律丢弃，防 SSRF（沿用老服务）
_HOTWORD_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def map_language(lang: Optional[str]) -> str:
    if lang is None:
        return "auto"
    return LANGUAGE_MAP.get(lang, lang)


def _normalize_hotword(raw: Optional[str]) -> list[str]:
    """清洗热词串：多分隔符切分、去重保序、URL 丢弃、按词数与字数截断。

    Nano 走 LLM prompt 偏置（hotwords: list[str]），上限保守沿用老服务。
    """
    if not raw:
        return []
    words: list[str] = []
    seen = set()
    total = 0
    for word in _HOTWORD_SPLIT_RE.split(raw.strip()):
        word = word.strip()
        if not word or word in seen:
            continue
        if _HOTWORD_URL_RE.match(word):
            logger.warning("[hotword] 已丢弃 URL 形态的热词，防 SSRF")
            continue
        if len(words) >= settings.MAX_HOTWORD_WORDS:
            logger.warning(f"热词超过 {settings.MAX_HOTWORD_WORDS} 个，已截断")
            break
        if total + len(word) > settings.MAX_HOTWORD_CHARS:
            logger.warning(f"热词总字数超过 {settings.MAX_HOTWORD_CHARS}，已截断")
            break
        seen.add(word)
        words.append(word)
        total += len(word)
    return words


def _resolve_hotword(raw: Optional[str]) -> list[str]:
    """请求热词优先；为空时回退全局默认词表；总开关关闭返回空。"""
    if not settings.HOTWORD_ENABLED:
        return []
    return _normalize_hotword(raw) or _normalize_hotword(settings.DEFAULT_HOTWORDS)


def max_new_tokens_for(seg_sec: float) -> int:
    """按段长动态：段秒数 × 8 字/秒，封顶 MAX_NEW_TOKENS_CAP，下限 1。"""
    return min(settings.MAX_NEW_TOKENS_CAP, max(1, int(seg_sec * 8)))


def offset_timestamps(pairs: list[list[int]], offset_ms: int) -> list[list[int]]:
    """段内字级时间戳回加 VAD 段偏移 → 全文件绝对时间（毫秒）。"""
    return [[s + offset_ms, e + offset_ms] for s, e in pairs]


def assemble_result(key: str, segments: list[dict]) -> dict:
    """拼装与老服务同构的归一化 dict（架构 §4.1 阶段 5）。

    segments 元素：{"text", "start"(ms), "end"(ms), "timestamp"(字级毫秒对，降级时 []), "spk"(可选)}。
    未开启说话人分离时 spk 为 None；开启时为按首次出现顺序从 0 编号的 int。
    文本直接拼接，保留模型直出标点/空格，不做接缝修复（首版）。
    """
    sentence_info = []
    all_ts: list[list[int]] = []
    for seg in segments:
        ts = seg.get("timestamp") or []
        sentence_info.append(
            {
                "text": seg.get("text", ""),
                "start": seg.get("start", 0),
                "end": seg.get("end", 0),
                "timestamp": ts,
                "spk": seg.get("spk"),
            }
        )
        all_ts.extend(ts)
    return {
        "key": key,
        "text": "".join(s["text"] for s in sentence_info),
        "timestamp": all_ts,
        "sentence_info": sentence_info,
    }


def word_timestamps_ms(res: dict, offset_ms: int) -> list[list[int]]:
    """把 funasr 返回的字级时间戳（秒）转成毫秒对，并加上该段在整段音频中的起始位置。

    开关关闭、结果里没有时间戳、或任一条缺少时间/时间不是数字时，整段降级为 []，不伪造字级。
    """
    if not settings.TIMESTAMP_ENABLED:
        return []
    pairs: list[list[int]] = []
    try:
        for ts in res.get("timestamps") or []:
            pairs.append([round(float(ts["start_time"]) * 1000), round(float(ts["end_time"]) * 1000)])
    except (KeyError, TypeError, ValueError):
        return []
    return offset_timestamps(pairs, offset_ms)


# ===== 引擎管线（架构 §4.1/§4.2）：模块级单例懒加载，funasr/torch 全部函数内 import =====

_engine = None
_vad = None
_available = False
_timestamp_available = True
_engine_lock = threading.Lock()
_vad_lock = threading.Lock()

_SAMPLE_RATE = 16000


def _local_model_dir(model_id: str) -> str:
    """MODELS_DIR/<model_id> 存在即用本地目录，否则原样交给 funasr（远端 ID）。"""
    local = Path(settings.MODELS_DIR) / model_id
    return str(local) if local.is_dir() else model_id


def _build_engine():
    """构造 Nano 引擎（LLM 解码走 vLLM 在线引擎）。仅在 _get_engine 锁内调用。"""
    from app.services.nano_engine import build_nano_engine

    return build_nano_engine(
        model_dir=_local_model_dir(settings.NANO_MODEL),
        device=settings.NANO_DEVICE,
        gpu_memory_utilization=settings.GPU_MEMORY_UTILIZATION,
        tensor_parallel_size=settings.TENSOR_PARALLEL_SIZE,
        max_model_len=settings.MAX_MODEL_LEN,
    )


def _get_engine():
    """双检锁单例；构造失败置 _available=False 并抛 EngineError（可重试）。"""
    global _engine, _available, _timestamp_available
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is not None:
            return _engine
        try:
            engine = _build_engine()
        except Exception as exc:
            _available = False
            raise EngineError(f"引擎初始化失败: {exc}") from exc
        # 对齐能力：引擎同时具备 CTC 解码器和分词器才能产出字级时间戳（架构 §7.3）
        align_ready = (
            getattr(engine, "ctc_decoder", None) is not None
            and getattr(engine, "ctc_tokenizer", None) is not None
        )
        _timestamp_available = bool(align_ready)
        _engine = engine
        _available = True
        return _engine


def _get_vad():
    """fsmn-vad 单例（CPU），独立于主引擎。"""
    global _vad
    if _vad is not None:
        return _vad
    with _vad_lock:
        if _vad is not None:
            return _vad
        from funasr import AutoModel

        _vad = AutoModel(
            model=_local_model_dir("iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"),
            device=settings.VAD_DEVICE,
        )
        return _vad


def _load_waveform(path: str):
    """统一 16kHz mono float32；torchaudio 失败走 ffmpeg 兜底；仍失败 AudioDecodeError。"""
    import numpy as np

    try:
        import torchaudio

        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != _SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, _SAMPLE_RATE)
        return wav.squeeze(0).numpy().astype(np.float32)
    except Exception as exc:
        logger.warning(f"[audio] torchaudio 解码失败，尝试 ffmpeg 兜底: {exc}")
    try:
        import subprocess

        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(_SAMPLE_RATE), "-"],
            capture_output=True,
            check=True,
        )
        wav = np.frombuffer(proc.stdout, dtype=np.float32)
        if wav.size == 0:
            raise ValueError("ffmpeg 输出为空")
        return wav.copy()
    except Exception as exc:
        raise AudioDecodeError(f"音频不可解码: {path}: {exc}") from exc


def _hard_cut(wav, start_ms: int, end_ms: int) -> list[tuple[int, int]]:
    """超长段兜底硬切：在 MAX_SEGMENT_SEC 边界前 1s 内找能量最低的 100ms 窗切在静音处。"""
    import numpy as np

    # MAX_SEGMENT_SEC 单位是秒：秒 × 采样率即采样点数，不能再按毫秒除以 1000
    max_len = settings.MAX_SEGMENT_SEC * _SAMPLE_RATE
    bounds = []
    pos = start_ms * _SAMPLE_RATE // 1000
    end = end_ms * _SAMPLE_RATE // 1000
    while end - pos > max_len:
        target = pos + max_len
        lo = max(pos + 1, target - _SAMPLE_RATE)  # 边界前 1s 搜索窗
        win = _SAMPLE_RATE // 10  # 100ms
        energies = [
            float(np.mean(wav[i : i + win] ** 2)) for i in range(lo, target - win, win)
        ]
        cut = lo + int(np.argmin(energies)) * win if energies else target
        bounds.append((pos * 1000 // _SAMPLE_RATE, cut * 1000 // _SAMPLE_RATE))
        pos = cut
    bounds.append((pos * 1000 // _SAMPLE_RATE, end_ms))
    return bounds


def _vad_segments(wav) -> list[tuple[int, int, "np.ndarray"]]:  # noqa: F821
    """VAD 切段（dynamic_silence=True），单段 >MAX_SEGMENT_SEC 硬切兜底。"""
    result = _get_vad().generate(wav, dynamic_silence=True)
    spans = result[0].get("value", []) if result else []
    segments = []
    for start_ms, end_ms in spans:
        for s, e in _hard_cut(wav, int(start_ms), int(end_ms)):
            segments.append((s, e, wav[s * _SAMPLE_RATE // 1000 : e * _SAMPLE_RATE // 1000]))
    return segments


def transcribe_local(
    file_path: str,
    hotword: Optional[str] = None,
    language: Optional[str] = None,
    enable_speaker: bool = False,
) -> dict:
    """五阶段管线：加载重采样 → VAD 切段（短音频直通）→ 批量 generate → 偏移回加 → 归一化。

    enable_speaker=True 时强制走 VAD（静音不进声纹提取），vLLM 解码与 CAM++ 声纹聚类并发执行，
    再按句末标点 + CTC 字级时间戳二次切句并归属说话人（无时间戳时降级为 VAD 段级）。
    每次请求独立分段与 results，无请求级共享可变状态（架构 §8 风险 4）。
    """
    wav = _load_waveform(file_path)
    dur_ms = len(wav) * 1000 // _SAMPLE_RATE
    if not enable_speaker and dur_ms <= settings.MAX_SEGMENT_SEC * 1000:
        segments = [(0, dur_ms, wav)]  # 短音频直通，不付 VAD 开销
    else:
        segments = _vad_segments(wav)
    key = Path(file_path).stem
    if not segments:
        return assemble_result(key, [])

    engine = _get_engine()
    kwargs = {
        "language": map_language(language),
        "temperature": 0.0,
        "repetition_penalty": 1.0,
        # 批量一次调用：取各段最大需求（天然 ≤ cap）
        "max_new_tokens": max(max_new_tokens_for((e - s) / 1000) for s, e, _ in segments),
    }
    hotwords = _resolve_hotword(hotword)
    if hotwords:
        kwargs["hotwords"] = hotwords

    pool: Optional[ThreadPoolExecutor] = None
    spk_future = None
    sd_time_list = None
    if enable_speaker:
        # 单线程执行器：cam++（默认 CPU）与下方 GPU 上的 vLLM 解码并发
        pool = ThreadPoolExecutor(max_workers=1)
        spk_future = pool.submit(speaker_diarization.diarize_segments, segments)
    try:
        try:
            # 每个请求带独立编号，多个 worker 线程可以同时调用
            results = engine.generate([w for _, _, w in segments], **kwargs)
        except TimeoutError as exc:
            # 超时的请求已被中止；任务按可重试处理
            raise EngineError("推理超时") from exc
        except Exception as exc:
            raise EngineError(f"推理失败: {exc}") from exc
        if spk_future is not None:
            try:
                sd_time_list = spk_future.result()
            except speaker_diarization.SpkEngineError as exc:
                raise EngineError(str(exc)) from exc
    finally:
        if pool is not None:
            # 引擎失败时不等待 cam++ 收尾（不无谓阻塞任务重试）
            pool.shutdown(wait=sd_time_list is not None, cancel_futures=True)

    segs = []
    for (start, end, _), res in zip(segments, results):
        if enable_speaker:
            segs.extend(
                speaker_diarization.split_segment_by_punctuation(
                    res.get("text", ""),
                    start,
                    end,
                    res.get("timestamps"),
                    timestamp_enabled=settings.TIMESTAMP_ENABLED,
                )
            )
        else:
            segs.append(
                {
                    "text": res.get("text", ""),
                    "start": start,
                    "end": end,
                    "timestamp": word_timestamps_ms(res, start),
                }
            )
    if enable_speaker:
        speaker_diarization.assign_speakers(segs, sd_time_list)
    return assemble_result(key, segs)


def get_status() -> dict:
    """触发引擎加载（/ready 同一入口）；失败如实返回 available=False，不抛。

    speaker_available 只读配置与加载失败标记，绝不触发 cam++ 冷加载。
    """
    try:
        engine = _get_engine()
        # 引擎子进程崩溃后引擎对象仍在，但已不可用
        available = not bool(getattr(engine, "errored", False))
    except EngineError:
        available = False
    return {
        "available": available,
        "model": settings.NANO_MODEL,
        "device": settings.NANO_DEVICE,
        "hotword_supported": True,
        "timestamp_available": settings.TIMESTAMP_ENABLED and _timestamp_available,
        "speaker_available": speaker_diarization.is_available(),
    }