"""Streams worker 池（架构 §4.3/§4.4）：领取→取音频→转写→组装→终态。

- 音频来源二选一：直传文件已随任务落盘则直接复用（终态后才清理），否则按 file_url 下载（用完即删）；
- 每实例 MAX_CONCURRENT_TASKS 个 worker 线程 + 1 个 reaper 线程（daemon）；
- 在途任务每 HEARTBEAT_INTERVAL_SEC 续租（renew），防被 reaper 误回收；
- 优雅停机：置停止标志→worker BLOCK 到期退出→join 上限 DRAIN_TIMEOUT_SEC；
  超时不 XACK，在途消息留给其它实例 reap。
"""

import logging
import os
import threading
import time
from typing import Optional

import redis.exceptions

from app.core.config import settings
from app.core.metrics import TASKS_COMPLETED, TASKS_FAILED, TASKS_RETRIED
from app.services import task_store
from app.services.file_utils import (
    DownloadConnectionError,
    DownloadHTTPError,
    DownloadTimeout,
    DownloadTooLarge,
    LocalFileMissing,
    SSRFBlocked,
    download_file,
    remove_file,
)
from app.services.nano_runtime import AudioDecodeError, EngineError, transcribe_local

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL_SEC = 30  # 远小于 CLAIM_IDLE_SEC=90（架构 §8 风险 14）


def _retryable(exc: Exception) -> bool:
    """异常分类（架构 §4.5 规则 4）：未知异常保守可重试，毒任务由 retry 上限熔断。"""
    if isinstance(exc, (DownloadTimeout, DownloadConnectionError, EngineError)):
        return True
    if isinstance(exc, DownloadHTTPError):
        return exc.status_code >= 500
    if isinstance(exc, (DownloadTooLarge, SSRFBlocked, AudioDecodeError, LocalFileMissing)):
        return False
    return True


def _remove_uploaded_when_terminal(client, task_id: str, file_path: str) -> None:
    """直传文件仅在任务终态后删除：重试/被回收重派时复用同一文件，不重复上传。"""
    try:
        h = task_store.get(client, task_id)
    except Exception as exc:
        logger.warning(f"[cleanup] 终态查询失败，保留直传文件 {file_path}: {exc}")
        return
    if h is None or h["status"] in ("completed", "failed"):
        remove_file(file_path)


class _Heartbeat:
    """在途续租线程：Event.wait 可中断，finally 必停。"""

    def __init__(self, client, instance_id: str, task_id: str):
        self._client = client
        self._instance_id = instance_id
        self._task_id = task_id
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=f"hb-{task_id[:8]}", daemon=True)

    def _loop(self):
        while not self._stop.wait(HEARTBEAT_INTERVAL_SEC):
            try:
                task_store.renew(self._client, self._task_id, self._instance_id)
            except Exception as exc:
                logger.warning(f"[heartbeat] renew 失败 task={self._task_id}: {exc}")

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)


def _build_result(task_id: str, data: dict, language: str, *, enable_speaker: bool = False) -> dict:
    """与老服务同构的 result。speaker 仅在任务开启说话人分离且引擎给出 spk 时为 "Speaker N"，否则 None。"""
    segments = []
    total_duration = 0.0
    for i, s in enumerate(data.get("sentence_info", [])):
        start_sec = (s.get("start", 0) or 0) / 1000.0
        end_sec = (s.get("end", 0) or 0) / 1000.0
        total_duration += max(0.0, end_sec - start_sec)
        spk = s.get("spk") if enable_speaker else None
        segments.append(
            {
                "id": i,
                "start": start_sec,
                "end": end_sec,
                "text": s.get("text", ""),
                "speaker": f"Speaker {int(spk) + 1}" if spk is not None else None,
            }
        )
    return {
        "task_id": task_id,
        "task_status": "completed",
        "text": data.get("text", ""),
        "language": language,
        "duration": total_duration,
        "segments": segments,
    }


def process_one(client, instance_id: str, task_id: str) -> None:
    """单任务工序：下载→转写→组装→complete；异常分类→fail_or_retry；finally 清理+停心跳。"""
    h = task_store.get(client, task_id)
    if h is None:
        logger.warning(f"[worker] task {task_id} 不存在（TTL 过期/幽灵），跳过")
        return
    msg_id = h.get("msg_id", "")  # fencing token：被回收重派后本 worker 的写入须为空操作
    heartbeat = _Heartbeat(client, instance_id, task_id)
    heartbeat.start()
    file_path: Optional[str] = None
    # 直传文件已随任务登记落盘（上传目录多实例共享）：存在即复用，否则回退 file_url 下载
    preplaced = h.get("file_path") or ""
    try:
        if preplaced and os.path.exists(preplaced):
            file_path = preplaced
        elif h.get("file_url"):
            file_path = download_file(h["file_url"], task_id)
            client.hset(task_store.task_key(task_id), "file_path", file_path)  # 观测用
        else:
            raise LocalFileMissing(f"audio file missing on this instance: {preplaced or '(none)'}")
        # 存量任务 Hash 无 enable_speaker 键 → 关闭；未开启时不传该参数，走原默认路径
        enable_speaker = h.get("enable_speaker") == "1"
        if enable_speaker:
            data = transcribe_local(
                file_path,
                hotword=h.get("hotword") or None,
                language=h.get("language") or None,
                enable_speaker=True,
            )
        else:
            data = transcribe_local(file_path, hotword=h.get("hotword") or None, language=h.get("language") or None)
        result = _build_result(task_id, data, h.get("language", ""), enable_speaker=enable_speaker)
        if task_store.complete(client, task_id, result, msg_id=msg_id):
            TASKS_COMPLETED.inc()
            logger.info(f"[worker] task completed: {task_id}")
        else:
            logger.warning(f"[worker] task {task_id} 已被回收/重派，丢弃过期完成结果")
    except Exception as exc:
        logger.error(f"[worker] task {task_id} failed: {exc}", exc_info=True)
        changed = task_store.fail_or_retry(client, task_id, str(exc), retryable=_retryable(exc), msg_id=msg_id)
        if changed:
            # 以落库后的真实状态计数（reap 并发下 retry_count 可能已变）
            after = task_store.get(client, task_id)
            if after and after["status"] == "failed":
                TASKS_FAILED.inc()
            else:
                TASKS_RETRIED.inc()
        else:
            logger.warning(f"[worker] task {task_id} 已被回收/重派，丢弃过期失败")
    finally:
        heartbeat.stop()
        if file_path is not None and file_path == preplaced:
            _remove_uploaded_when_terminal(client, task_id, file_path)
        else:
            remove_file(file_path)


class WorkerPool:
    """worker 线程池 + reaper；client 缺省 task_store.sync_client()。"""

    def __init__(self, instance_id: str, client=None):
        self.instance_id = instance_id
        self.client = client if client is not None else task_store.sync_client()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def _worker_loop(self):
        while not self._stop.is_set():
            try:
                task_id = task_store.claim(self.client, self.instance_id)
            except redis.exceptions.ResponseError as exc:
                # NOGROUP（组被删/FLUSHDB/建组前消息）：幂等建组自愈；文案各实现不一，一律尝试
                logger.warning(f"[worker] claim ResponseError，尝试自愈建组: {exc}")
                try:
                    task_store.ensure_group(self.client)
                except Exception as heal_exc:
                    logger.warning(f"[worker] 自愈建组失败（下轮重试）: {heal_exc}")
                self._stop.wait(1)
                continue
            except Exception as exc:
                logger.error(f"[worker] claim 异常: {exc}")
                self._stop.wait(1)  # Redis 抖动退避
                continue
            if task_id is None:
                continue  # BLOCK 到期或幽灵消息
            try:
                process_one(self.client, self.instance_id, task_id)
            except Exception as exc:
                logger.error(f"[worker] process_one 未捕获异常 task={task_id}: {exc}")

    def _reaper_loop(self):
        while not self._stop.wait(settings.REAP_INTERVAL_SEC):
            try:
                n = task_store.reap(self.client, self.instance_id, settings.CLAIM_IDLE_SEC)
                if n:
                    logger.info(f"[reaper] 回收 {n} 条超时在途消息")
            except Exception as exc:
                logger.error(f"[reaper] 异常（不退出）: {exc}")

    def start(self) -> None:
        try:
            task_store.ensure_group(self.client)
        except Exception as exc:
            # Redis 启动期不可达不应崩溃；worker 循环遇 NOGROUP 会自愈建组
            logger.warning(f"[pool] ensure_group 失败（worker 将自愈）: {exc}")
        for i in range(settings.MAX_CONCURRENT_TASKS):
            t = threading.Thread(target=self._worker_loop, name=f"worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        reaper = threading.Thread(target=self._reaper_loop, name="reaper", daemon=True)
        reaper.start()
        self._threads.append(reaper)
        logger.info(f"[pool] started instance={self.instance_id} workers={settings.MAX_CONCURRENT_TASKS}")

    def stop(self, timeout: Optional[float] = None) -> None:
        """置停止标志→join 上限；超时不 XACK，在途消息留给 reap。"""
        self._stop.set()
        limit = timeout if timeout is not None else settings.DRAIN_TIMEOUT_SEC
        deadline = time.monotonic() + limit
        for t in self._threads:
            t.join(max(0.0, deadline - time.monotonic()))
        logger.info(f"[pool] stopped instance={self.instance_id}")


_default_pool: Optional[WorkerPool] = None
_pool_lock = threading.Lock()


def start_workers() -> None:
    """模块级默认池（settings.INSTANCE_ID），幂等。"""
    global _default_pool
    with _pool_lock:
        if _default_pool is None:
            _default_pool = WorkerPool(settings.INSTANCE_ID)
            _default_pool.start()


def stop_workers() -> None:
    global _default_pool
    with _pool_lock:
        if _default_pool is not None:
            _default_pool.stop()
            _default_pool = None