"""Fun-ASR-Nano 引擎 runtime（架构 §4.1/§4.2）。

对外契约与老服务 funasr_runtime 同构（api-design §8）：
- transcribe_local 返回 {key, text, timestamp, sentence_info}，时间单位毫秒；
- get_status 返回 {available, model, device, hotword_supported, timestamp_available}。

解码参数集中常量，API 层禁止透传覆盖（架构 §8 风险 1）。
funasr/torch 全部懒 import：服务层/单测环境（Mac，无 CUDA）不触碰引擎依赖。
"""

import logging
import re
from typing import Optional

from app.core.config import settings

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

    segments 元素：{"text", "start"(ms), "end"(ms), "timestamp"(字级毫秒对，降级时 [])}。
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
                "spk": 0,
            }
        )
        all_ts.extend(ts)
    return {
        "key": key,
        "text": "".join(s["text"] for s in sentence_info),
        "timestamp": all_ts,
        "sentence_info": sentence_info,
    }