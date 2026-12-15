from typing import List, Optional

from pydantic import BaseModel, Field


class SubmitResponse(BaseModel):
    task_id: str = Field(..., description="ASR task ID")


class SegmentItem(BaseModel):
    id: int
    start: float
    end: float
    text: str
    # 未开启 enable_speaker 时恒 null；开启时为 "Speaker 1" / "Speaker 2" ...（按首次出现顺序）
    speaker: Optional[str] = None


class TaskResult(BaseModel):
    task_id: str
    task_status: str
    text: Optional[str] = None
    language: Optional[str] = None
    duration: Optional[float] = None
    segments: Optional[List[SegmentItem]] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    available: bool
    model: str
    device: str
    hotword_supported: bool = False
    # CTC 字级时间戳路径是否可用（架构 §8 风险 5）；增量可选字段，不破坏老下游解析
    timestamp_available: bool = True
    # CAM++ 说话人分离是否可用（SPK_ENABLED 且未加载失败）；/health 不触发模型冷加载
    speaker_available: bool = False