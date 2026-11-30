"""FastAPI 入口（架构 §4.6）：lifespan 管 Redis 客户端 + worker 池。

Redis 不可达时容错启动（记 error，/ready 反映），不阻塞进程拉起。
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_client import make_asgi_app

from app.api.v1.api import api_router
from app.core.config import settings
from app.core.logging import setup_logging
from app.services import task_store
from app.workers import asr_worker

setup_logging(settings.LOG_LEVEL)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.PROJECT_NAME} instance={settings.INSTANCE_ID}")
    app.state.redis = task_store.async_client()
    try:
        task_store.ensure_group(task_store.sync_client())
        logger.info("Redis consumer group ready")
    except Exception as e:
        logger.error(f"Redis 不可达，建组失败（/ready 将反映）: {e}")

    asr_worker.start_workers()
    logger.info("ASR worker pool started")

    yield

    logger.info("Shutting down")
    asr_worker.stop_workers()
    await app.state.redis.aclose()


app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    description="Async ASR service backed by Fun-ASR-Nano (Redis-only task layer).",
    lifespan=lifespan,
)

app.include_router(api_router, prefix=settings.API_V1_STR)
app.mount("/metrics", make_asgi_app())  # 无鉴权，编排内网抓取


@app.get("/")
async def root():
    return {
        "service": settings.PROJECT_NAME,
        "version": "1.0.0",
        "docs": "/docs",
    }