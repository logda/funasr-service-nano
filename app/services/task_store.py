"""Redis 任务层（架构 §4.5）：Hash 唯一事实源 + Streams 消费者组。

Redis 5.0.0 standalone 兼容约束：仅使用 5.0 命令集（XREADGROUP/XPENDING 扩展形式/
XCLAIM/XADD/XGROUP CREATE MKSTREAM/EVAL/XTRIM MAXLEN ~/XDEL），RESP2 协议。
守护规则：XADD 一律在状态写入之后、同一 Lua 脚本内；TTL 只设终态；ACK 必伴 XDEL。
"""

import json
import logging
import time
import uuid

import redis
import redis.asyncio as aioredis

from app.core.config import settings

logger = logging.getLogger(__name__)

CLAIM_BLOCK_MS = 5000


class BacklogFullError(Exception):
    """待处理队列深度超过 MAX_PENDING_TASKS，API 层映射 429。"""


def task_key(task_id: str) -> str:
    return f"task:{task_id}"


def sync_client() -> redis.Redis:
    return redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


def async_client() -> aioredis.Redis:
    return aioredis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


# Lua 原子 submit：积压检查 + HSET + XADD 同脚本，杜绝双写断裂（架构 §8.2 风险 13）。
# XLEN 即未处理工作数（pending+processing）：终态/幽灵消息一律 XACK+XDEL，
# 否则已ACK消息只增不减，累计 MAX_PENDING_TASKS 后永久 429。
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


def ensure_group(client) -> None:
    """幂等建消费者组（MKSTREAM）；已存在（BUSYGROUP）忽略。"""
    try:
        client.xgroup_create(settings.STREAM_KEY, settings.CONSUMER_GROUP, id="$", mkstream=True)
    except redis.exceptions.ResponseError as e:
        if "BUSYGROUP" not in str(e):
            raise


def claim(client, instance_id: str) -> str | None:
    """XREADGROUP BLOCK 领取一条消息并置 processing；空队列返回 None。

    幽灵消息（Stream 有、Hash 无）：XACK 后返回 None，由调用方继续循环。
    """
    resp = client.xreadgroup(
        settings.CONSUMER_GROUP,
        instance_id,
        {settings.STREAM_KEY: ">"},
        count=1,
        block=CLAIM_BLOCK_MS,
    )
    if not resp:
        return None
    _stream, messages = resp[0]
    msg_id, payload = messages[0]
    task_id = payload.get("task_id", "")
    key = task_key(task_id)
    if not client.exists(key):
        logger.warning(f"[claim] ghost message {msg_id} (task {task_id} missing), acked+del")
        client.xack(settings.STREAM_KEY, settings.CONSUMER_GROUP, msg_id)
        client.xdel(settings.STREAM_KEY, msg_id)
        return None
    client.hset(
        key,
        mapping={
            "status": "processing",
            "worker_id": instance_id,
            "msg_id": msg_id,
            "updated_at": str(time.time()),
        },
    )
    return task_id


def complete(client, task_id: str, result: dict) -> None:
    """终态写入：HSET completed+result → EXPIRE（仅终态设 TTL）→ XACK。"""
    key = task_key(task_id)
    msg_id = client.hget(key, "msg_id") or ""
    client.hset(
        key,
        mapping={
            "status": "completed",
            "result": json.dumps(result, ensure_ascii=False),
            "updated_at": str(time.time()),
        },
    )
    client.expire(key, settings.TASK_TTL_SEC)
    if msg_id:
        client.xack(settings.STREAM_KEY, settings.CONSUMER_GROUP, msg_id)
        client.xdel(settings.STREAM_KEY, msg_id)


# Lua 原子 retry/fail：XACK 旧消息 + 状态写入 +（重试时）XADD 重入队同脚本。
# KEYS[1]=stream, KEYS[2]=hash；ARGV = task_id, error, retryable("1"/"0"), ttl, now, group名。
_RETRY_LUA = """
local h = redis.call('HGETALL', KEYS[2])
if #h == 0 then return 0 end
local m = {}
for i = 1, #h, 2 do m[h[i]] = h[i+1] end
local rc = tonumber(m['retry_count'] or '0')
local mx = tonumber(m['max_retries'] or '0')
if m['msg_id'] ~= '' then
  redis.call('XACK', KEYS[1], ARGV[6], m['msg_id'])
  redis.call('XDEL', KEYS[1], m['msg_id'])
end
if ARGV[3] == '1' and rc < mx then
  redis.call('HINCRBY', KEYS[2], 'retry_count', 1)
  redis.call('HSET', KEYS[2], 'status', 'pending', 'error', ARGV[2],
             'updated_at', ARGV[5], 'msg_id', '')
  redis.call('XADD', KEYS[1], '*', 'task_id', ARGV[1])
else
  redis.call('HSET', KEYS[2], 'status', 'failed', 'error', ARGV[2], 'updated_at', ARGV[5])
  redis.call('EXPIRE', KEYS[2], tonumber(ARGV[4]))
end
return 1
"""


def fail_or_retry(client, task_id: str, error: str, retryable: bool) -> None:
    """可重试且未耗尽 → retry_count+1 重置 pending 重入队；否则终态 failed + TTL。"""
    client.eval(
        _RETRY_LUA,
        2,
        settings.STREAM_KEY,
        task_key(task_id),
        task_id,
        error,
        "1" if retryable else "0",
        str(settings.TASK_TTL_SEC),
        str(time.time()),
        settings.CONSUMER_GROUP,
    )


def renew(client, task_id: str, instance_id: str) -> None:
    """在途续租：HSET updated_at + XCLAIM JUSTID 刷新消息 idle，防被误回收。"""
    key = task_key(task_id)
    msg_id = client.hget(key, "msg_id") or ""
    client.hset(key, "updated_at", str(time.time()))
    if msg_id:
        client.xclaim(
            settings.STREAM_KEY,
            settings.CONSUMER_GROUP,
            instance_id,
            min_idle_time=0,
            message_ids=[msg_id],
            justid=True,
        )


STREAM_MAXLEN_APPROX = 10000


def reap(client, instance_id: str, idle_sec: int) -> int:
    """回收 idle 超阈值的在途消息（5.0 兼容：XPENDING 扩展形式 + 客户端过滤 + XCLAIM）。

    回收计入 retry_count（毒任务熔断）；顺带 XTRIM MAXLEN ~ 控制 Stream 长度。
    """
    entries = client.xpending_range(
        settings.STREAM_KEY, settings.CONSUMER_GROUP, "-", "+", 100
    )
    threshold_ms = idle_sec * 1000
    stale = [e for e in entries if e["time_since_delivered"] > threshold_ms]
    reclaimed = 0
    for e in stale:
        msg_id = e["message_id"]
        claimed = client.xclaim(
            settings.STREAM_KEY,
            settings.CONSUMER_GROUP,
            instance_id,
            min_idle_time=threshold_ms,
            message_ids=[msg_id],
        )
        if not claimed:
            continue  # 其它实例已抢先回收（XCLAIM 原子）
        _cid, payload = claimed[0]
        task_id = payload.get("task_id", "")
        h = get(client, task_id)
        if h is None:
            client.xack(settings.STREAM_KEY, settings.CONSUMER_GROUP, msg_id)
            client.xdel(settings.STREAM_KEY, msg_id)
            continue
        if h["status"] in ("completed", "failed"):
            client.xack(settings.STREAM_KEY, settings.CONSUMER_GROUP, msg_id)
            client.xdel(settings.STREAM_KEY, msg_id)
            continue
        # 让 fail_or_retry 的 XACK 指向被回收的消息
        client.hset(task_key(task_id), "msg_id", msg_id)
        fail_or_retry(client, task_id, "Reclaimed after worker timeout", retryable=True)
        reclaimed += 1
    client.xtrim(settings.STREAM_KEY, maxlen=STREAM_MAXLEN_APPROX, approximate=True)
    return reclaimed


def pending_depth(client) -> int:
    """未处理消息数（pending+processing）；终态即 XACK+XDEL，XLEN 不残留。"""
    return client.xlen(settings.STREAM_KEY)


async def pending_depth_async(aclient) -> int:
    return await aclient.xlen(settings.STREAM_KEY)