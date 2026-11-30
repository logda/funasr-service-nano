"""Prometheus 指标（架构 §7 可观测）：/metrics 无鉴权，编排内网抓取。

计数点在 API/worker 侧，task_store 不依赖本模块（保持纯 Redis 层）。
"""

from prometheus_client import Counter, Gauge

TASKS_SUBMITTED = Counter("asr_tasks_submitted_total", "Total tasks accepted by submit API")
TASKS_COMPLETED = Counter("asr_tasks_completed_total", "Total tasks reached completed")
TASKS_FAILED = Counter("asr_tasks_failed_total", "Total tasks reached terminal failed")
TASKS_RETRIED = Counter("asr_tasks_retried_total", "Total task requeues (retry or reclaim)")
PENDING_DEPTH = Gauge("asr_pending_depth", "Stream length incl. unacked (approx queue depth)")