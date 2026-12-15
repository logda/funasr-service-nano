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
    # socket_timeout 须 > CLAIM_BLOCK_MS（XREADGROUP BLOCK 5s），否则阻塞领取被误杀
    return redis.Redis.from_url(
        settings.REDIS_URL, decode_responses=True, socket_connect_timeout=3, socket_timeout=10
    )


def async_client() -> aioredis.Redis:
    # API 侧均为短命令；超时防黑洞连接挂死请求（映射 503）
    return aioredis.Redis.from_url(
        settings.REDIS_URL, decode_responses=True, socket_connect_timeout=3, socket_timeout=3
    )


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
        "enable_speaker": "1" if fields.get("enable_speaker") else "0",  # 存量任务缺键按 "0"
        "retry_count": "0",
        "max_retries": str(settings.MAX_RETRIES),
        "worker_id": "",
        "file_path": fields.get("file_path", ""),  # 直传文件已落盘路径；空则 worker 走下载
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


def submit(client, fields: dict, task_id: str | None = None) -> str:
    """原子登记任务：积压检查 → HSET pending → XADD。超限抛 BacklogFullError。

    task_id 缺省内部生成；直传场景由调用方先生成（落盘文件以它命名）并传入。
    """
    task_id = task_id or str(uuid.uuid4())
    keys, argv = _submit_args(task_id, fields)
    ret = client.eval(_SUBMIT_LUA, len(keys), *keys, *argv)
    if ret == "BACKLOG_FULL":
        raise BacklogFullError(f"pending queue exceeds {settings.MAX_PENDING_TASKS}")
    return task_id


async def submit_async(aclient, fields: dict, task_id: str | None = None) -> str:
    task_id = task_id or str(uuid.uuid4())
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


# Lua 原子 complete：fencing 校验（processing + msg_id 匹配）→ HSET 终态 → EXPIRE → XACK+XDEL。
# 任务被 reap 回收重派后，原 worker 持旧 msg_id 写入为空操作，不破坏新处理者状态。
# KEYS[1]=stream, KEYS[2]=hash；ARGV = result_json, msg_id fencing(空=不校验), now, ttl, group名。
_COMPLETE_LUA = """
local h = redis.call('HGETALL', KEYS[2])
if #h == 0 then return 0 end
local m = {}
for i = 1, #h, 2 do m[h[i]] = h[i+1] end
if m['status'] ~= 'processing' then return 0 end
if ARGV[2] ~= '' and m['msg_id'] ~= ARGV[2] then return 0 end
redis.call('HSET', KEYS[2], 'status', 'completed', 'result', ARGV[1], 'updated_at', ARGV[3])
redis.call('EXPIRE', KEYS[2], tonumber(ARGV[4]))
if m['msg_id'] ~= '' then
  redis.call('XACK', KEYS[1], ARGV[5], m['msg_id'])
  redis.call('XDEL', KEYS[1], m['msg_id'])
end
return 1
"""


def complete(client, task_id: str, result: dict, msg_id: str = "") -> bool:
    """终态写入（仅 processing 且 msg_id 匹配）；返回是否实际写入。"""
    ret = client.eval(
        _COMPLETE_LUA,
        2,
        settings.STREAM_KEY,
        task_key(task_id),
        json.dumps(result, ensure_ascii=False),
        msg_id,
        str(time.time()),
        str(settings.TASK_TTL_SEC),
        settings.CONSUMER_GROUP,
    )
    return bool(ret)


# Lua 原子 retry/fail：fencing 校验 + XACK/XDEL 旧消息 + 状态写入 +（重试时）XADD 重入队同脚本。
# KEYS[1]=stream, KEYS[2]=hash；ARGV = task_id, error, retryable("1"/"0"), ttl, now, group名, msg_id fencing(空=不校验)。
_RETRY_LUA = """
local h = redis.call('HGETALL', KEYS[2])
if #h == 0 then return 0 end
local m = {}
for i = 1, #h, 2 do m[h[i]] = h[i+1] end
if m['status'] ~= 'processing' then return 0 end
if ARGV[7] ~= '' and m['msg_id'] ~= ARGV[7] then return 0 end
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


def fail_or_retry(client, task_id: str, error: str, retryable: bool, msg_id: str = "") -> bool:
    """可重试且未耗尽 → retry_count+1 重置 pending 重入队；否则终态 failed + TTL。

    fencing：仅 processing 且 msg_id 匹配才写入；返回是否实际写入。
    """
    ret = client.eval(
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
        msg_id,
    )
    return bool(ret)


# Lua 原子 renew：仅 owner（worker_id 匹配且 processing）可续租，防被回收后原 worker 抢回消息。
# KEYS[1]=stream, KEYS[2]=hash；ARGV = instance_id, now, group名。
_RENEW_LUA = """
local h = redis.call('HGETALL', KEYS[2])
if #h == 0 then return 0 end
local m = {}
for i = 1, #h, 2 do m[h[i]] = h[i+1] end
if m['status'] ~= 'processing' or m['worker_id'] ~= ARGV[1] then return 0 end
redis.call('HSET', KEYS[2], 'updated_at', ARGV[2])
if m['msg_id'] ~= '' then
  redis.call('XCLAIM', KEYS[1], ARGV[3], ARGV[1], 0, m['msg_id'], 'JUSTID')
end
return 1
"""


def renew(client, task_id: str, instance_id: str) -> bool:
    """在途续租：HSET updated_at + XCLAIM JUSTID 刷新消息 idle；非 owner 空操作。"""
    ret = client.eval(
        _RENEW_LUA,
        2,
        settings.STREAM_KEY,
        task_key(task_id),
        instance_id,
        str(time.time()),
        settings.CONSUMER_GROUP,
    )
    return bool(ret)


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
        # 让 fail_or_retry 的 XACK 指向被回收的消息（fencing token 一并传入）
        client.hset(task_key(task_id), "msg_id", msg_id)
        fail_or_retry(client, task_id, "Reclaimed after worker timeout", retryable=True, msg_id=msg_id)
        reclaimed += 1
    client.xtrim(settings.STREAM_KEY, maxlen=STREAM_MAXLEN_APPROX, approximate=True)
    return reclaimed


def pending_depth(client) -> int:
    """未处理消息数（pending+processing）；终态即 XACK+XDEL，XLEN 不残留。"""
    return client.xlen(settings.STREAM_KEY)


async def pending_depth_async(aclient) -> int:
    return await aclient.xlen(settings.STREAM_KEY)