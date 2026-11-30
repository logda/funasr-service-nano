"""Redis 任务层（架构 §4.5）：Hash 唯一事实源 + Streams 消费者组。

Redis 5.0.0 standalone 兼容约束：仅使用 5.0 命令集（XREADGROUP/XPENDING 扩展形式/
XCLAIM/XADD/XGROUP CREATE MKSTREAM/EVAL/XTRIM MAXLEN ~），RESP2 协议。
守护规则：XADD 一律在状态写入之后、同一 Lua 脚本内；TTL 只设终态。
"""

import time
import uuid

import redis
import redis.asyncio as aioredis

from app.core.config import settings


class BacklogFullError(Exception):
    """待处理队列深度超过 MAX_PENDING_TASKS，API 层映射 429。"""


def task_key(task_id: str) -> str:
    return f"task:{task_id}"


def sync_client() -> redis.Redis:
    return redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


def async_client() -> aioredis.Redis:
    return aioredis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


# Lua 原子 submit：积压检查 + HSET + XADD 同脚本，杜绝双写断裂（架构 §8.2 风险 13）。
# KEYS[1]=stream, KEYS[2]=task hash；ARGV[1]=max_pending, ARGV[2]=task_id，其后 field/value 对。
_SUBMIT_LUA = """
if redis.call('XLEN', KEYS[1]) >= tonumber(ARGV[1]) then
  return 'BACKLOG_FULL'
end
redis.call('HSET', KEYS[2], unpack(ARGV, 3))
redis.call('XADD', KEYS[1], '*', 'task_id', ARGV[2])
return ARGV[2]
"""


def _submit_args(task_id: str, fields: dict) -> tuple[list, list]:
    now = str(time.time())
    mapping = {
        "status": "pending",
        "file_url": fields.get("file_url", ""),
        "model": fields.get("model", "fun-asr-nano"),
        "response_format": fields.get("response_format", "json"),
        "language": fields.get("language", ""),
        "hotword": fields.get("hotword", ""),
        "retry_count": "0",
        "max_retries": str(settings.MAX_RETRIES),
        "worker_id": "",
        "file_path": "",
        "result": "",
        "error": "",
        "created_at": now,
        "updated_at": now,
        "msg_id": "",
    }
    argv = [str(settings.MAX_PENDING_TASKS), task_id]
    for k, v in mapping.items():
        argv.extend([k, v])
    return [settings.STREAM_KEY, task_key(task_id)], argv


def submit(client, fields: dict) -> str:
    """原子登记任务：积压检查 → HSET pending → XADD。超限抛 BacklogFullError。"""
    task_id = str(uuid.uuid4())
    keys, argv = _submit_args(task_id, fields)
    ret = client.eval(_SUBMIT_LUA, len(keys), *keys, *argv)
    if ret == "BACKLOG_FULL":
        raise BacklogFullError(f"pending queue exceeds {settings.MAX_PENDING_TASKS}")
    return task_id


async def submit_async(aclient, fields: dict) -> str:
    task_id = str(uuid.uuid4())
    keys, argv = _submit_args(task_id, fields)
    ret = await aclient.eval(_SUBMIT_LUA, len(keys), *keys, *argv)
    if ret == "BACKLOG_FULL":
        raise BacklogFullError(f"pending queue exceeds {settings.MAX_PENDING_TASKS}")
    return task_id


def get(client, task_id: str) -> dict | None:
    """HGETALL，供 query 映射；key 不存在（含 TTL 过期）返回 None。"""
    h = client.hgetall(task_key(task_id))
    return h or None


async def get_async(aclient, task_id: str) -> dict | None:
    h = await aclient.hgetall(task_key(task_id))
    return h or None