from typing import List, Optional

from pydantic import BaseModel, Field


class SubmitResponse(BaseModel):
    task_id: str = Field(..., description="ASR task ID")


class SegmentItem(BaseModel):
    id: int
    start: float
    end: float
    text: str
    # nano 无 diarization，恒 null；需要说话人的业务路由老服务（api-design §6）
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