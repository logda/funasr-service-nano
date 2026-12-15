"""ASR 端点（api-design v1.0）：submit/query 契约与老服务同构，差异点见 ★ 注释。

任务层走 Redis（task_store），无 DB；/live 与 /ready 拆分（架构 §7.2）。
"""

import asyncio
import json
import logging
import uuid
from typing import List, Optional

import redis.exceptions
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status

from app.core.config import settings
from app.core.metrics import PENDING_DEPTH, TASKS_SUBMITTED
from app.core.security import verify_bearer
from app.schemas.asr import HealthResponse, SubmitResponse, TaskResult
from app.services import task_store
from app.services.file_utils import UploadTooLarge, remove_file, save_upload
from app.services.nano_runtime import get_status

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/live")
async def live():
    """进程存活探针：不触碰引擎/Redis（架构 §7.2 HEALTHCHECK）。"""
    return {"status": "alive"}


@router.get("/ready")
async def ready(request: Request):
    """就绪探针：引擎可用且 Redis 可达才 200；编排/Nginx 摘流依据。"""
    try:
        st = await asyncio.to_thread(get_status)
        await request.app.state.redis.ping()
    except Exception:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Not ready")
    if not st.get("available"):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Not ready")
    return {"status": "ready"}


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """引擎状态（保留懒加载触发语义）；★ 增量字段 timestamp_available / speaker_available（不触发 cam++）。"""
    return HealthResponse(**await asyncio.to_thread(get_status))


@router.post(
    "/v1/audio/transcriptions-asyn/submit",
    response_model=SubmitResponse,
    status_code=status.HTTP_200_OK,
)
async def submit_transcription(
    request: Request,
    # ★ 老服务必填；nano 可选：与直传 file 二选一（仅传 file_url 的老调用方不受影响）
    file_url: str = Form("", description="Audio file download URL; required unless file is uploaded"),
    file: Optional[UploadFile] = File(None, description="Direct audio upload; alternative to file_url"),
    # ★ 老服务必填；nano 可选且仅接受 fun-asr-nano（api-design §3.3）
    model: str = Form("fun-asr-nano", description="Only 'fun-asr-nano' is served"),
    response_format: str = Form("json", description="json | verbose_json | text"),
    language: str = Form("", description="Language code, e.g. zh, en"),
    hotword: str = Form(
        "",
        description="Contextual hotwords, separated by space/comma; "
        "empty falls back to DEFAULT_HOTWORDS",
    ),
    timestamp_granularities: List[str] = Form([], description="Currently only 'segment' is supported"),
    # ★ nano 新增：按需开启 CAM++ 说话人分离（segments[].speaker 输出 "Speaker N"）；SPK_ENABLED=false 时 400
    enable_speaker: bool = Form(False, description="Enable CAM++ speaker diarization"),
    _token: str = Depends(verify_bearer),
) -> SubmitResponse:
    """Submit an asynchronous ASR task."""
    if model != "fun-asr-nano":
        # 校验先于落库：被拒绝的请求不产生任务记录
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported model '{model}'. This service only serves 'fun-asr-nano'; "
                "route Paraformer/diarization tasks to asr-service-align (port 8001)."
            ),
        )
    if enable_speaker and not settings.SPK_ENABLED:
        # 先于文件落盘与 Redis 登记：被拒不留孤儿文件与任务记录
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Speaker diarization is disabled on this service (SPK_ENABLED=false).",
        )
    if not file_url and file is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either file_url or file is required",
        )
    if file_url and file is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide only one of file_url or file",
        )
    logger.info(
        f"[submit] file_url={file_url} upload={file is not None} model={model} "
        f"response_format={response_format} language={language} hotword_chars={len(hotword or '')} "
        f"enable_speaker={enable_speaker}"
    )
    fields = {
        "file_url": file_url,
        "model": model,
        "response_format": response_format or "json",
        "language": language or "",
        "hotword": (hotword or "").strip(),
        "enable_speaker": enable_speaker,
    }
    task_id: Optional[str] = None
    if file is not None:
        # 先定 task_id（落盘文件以它命名）；本地路径随任务原子写入，worker 领取即可见
        task_id = str(uuid.uuid4())
        try:
            fields["file_path"] = await save_upload(file, task_id)
        except UploadTooLarge:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Uploaded file exceeds MAX_UPLOAD_MB",
            )
    try:
        task_id = await task_store.submit_async(request.app.state.redis, fields, task_id=task_id)
    except task_store.BacklogFullError:
        remove_file(fields.get("file_path"))  # 登记失败不留孤儿文件
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many pending tasks; retry later",
        )
    except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError):
        remove_file(fields.get("file_path"))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Task store unavailable",
        )
    except Exception as e:
        remove_file(fields.get("file_path"))
        logger.error(f"[submit] failed to create task: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to submit task",
        )
    logger.info(f"[submit] task created: {task_id}")
    TASKS_SUBMITTED.inc()
    PENDING_DEPTH.set(await task_store.pending_depth_async(request.app.state.redis))
    return SubmitResponse(task_id=task_id)


@router.get(
    "/v1/audio/transcriptions-asyn/query",
    response_model=TaskResult,
)
async def query_transcription(
    request: Request,
    task_id: str,
    _token: str = Depends(verify_bearer),
) -> TaskResult:
    """Query the status / result of an asynchronous ASR task."""
    logger.info(f"[query] task_id={task_id}")
    try:
        uuid.UUID(task_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid task_id format",
        )

    try:
        h = await task_store.get_async(request.app.state.redis, task_id)
    except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Task store unavailable",
        )
    if h is None:  # 不存在或终态 TTL 过期
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found",
        )

    # 映射逻辑逐行沿用老服务（api-design §4.3）
    if h["status"] == "completed":
        if h.get("result"):
            try:
                data = json.loads(h["result"])
                return TaskResult(**data)
            except Exception:
                logger.exception("[query] failed to parse stored result")
                return TaskResult(task_id=task_id, task_status="completed")
        return TaskResult(task_id=task_id, task_status="completed")

    if h["status"] == "failed":
        resp = {"task_id": task_id, "task_status": "failed"}
        if h.get("error"):
            resp["error"] = h["error"]
        if h.get("result"):
            try:
                data = json.loads(h["result"])
                resp.update({k: v for k, v in data.items() if k not in resp})
            except Exception:
                pass
        return TaskResult(**resp)

    # pending / processing
    return TaskResult(task_id=task_id, task_status=h["status"])