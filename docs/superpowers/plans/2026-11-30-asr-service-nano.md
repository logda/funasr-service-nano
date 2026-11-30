# asr-service-nano 实施计划（M1–M4）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 按 docs 设计实现 Fun-ASR-Nano 异步转写服务：Redis-only 任务层 + Streams 消费者组 + 多 worker 线程 + AutoModelVLLM 引擎，对外契约兼容老服务。

**Architecture:** FastAPI 单进程实例（每卡一实例），Redis 5.0.0 为唯一事实源（Hash 存任务 + Stream 队列 + Lua 原子 submit/retry + reaper 回收）。runtime 层五阶段管线（重采样→VAD 切段→批量推理→CTC 时间戳偏移→归一化），引擎依赖懒加载，Mac 开发机全程 mock 引擎跑测试。

**Tech Stack:** Python 3.12 / FastAPI / pydantic v2 / redis-py>=5（RESP2）/ fakeredis[lua] / pytest / uv；GPU 侧 vllm==0.19.1 + FunASR commit `e42443f55971d0c804dcf2973fdd2e6e09bd5611`（目标机安装）。

**Spec:** `asr-service-nano/docs/architecture-design.md`（v2.0）+ `asr-service-nano/docs/api-design.md`（v1.0）。执行者两份都必须读。老服务参考代码在 `asr-service-align/`（只读，不修改）。

## Global Constraints

- 工作目录：`asr-service-nano/`（独立 git 仓库，Task 1 初始化；所有路径相对此目录）。
- Python 3.12（`uv venv --python 3.12`，uv 自动下载）；老服务是 3.10，不沿用。
- Redis 服务端基线 **5.0.0 standalone**，命令白名单（架构 §4.5）：禁用 `XAUTOCLAIM`、`XPENDING ... IDLE`、`XADD ... NOMKSTREAM`、`HELLO 3`、Functions；idle 过滤在客户端做。
- 解码参数守死：`temperature=0.0`、`repetition_penalty=1.0`、`max_new_tokens = min(512, int(段秒数*8))`，API 层禁止透传覆盖。
- `model` 默认/仅接受 `"fun-asr-nano"`，其它值 400（校验先于落库）。
- TTL 只设终态（completed/failed），`TASK_TTL_SEC=604800`；pending/processing 永不过期。
- XADD 必须在状态写入之后、同一 Lua 脚本内（submit 与 retry 路径均是）。
- `segments[].speaker` 恒 `null`；runtime 内部时间毫秒，API 输出秒（÷1000）。
- `language` 回显请求原值；内部映射 `zh→中文, en→English, ja→日文, yue→粤语, ko→韩文, ""→auto`，其它原样透传。
- 热词上限 `MAX_HOTWORD_WORDS=100`、`MAX_HOTWORD_CHARS=2000`，URL 形态词条丢弃。
- 配置项全集与默认值**逐字**按架构 §5 实现（含 `PORT=8002`、`CLAIM_IDLE_SEC=90`、`REAP_INTERVAL_SEC=30`、`MAX_PENDING_TASKS=1000`、`DRAIN_TIMEOUT_SEC=120`、`MAX_CONCURRENT_TASKS=2`、`MAX_RETRIES=2`、`MAX_DOWNLOAD_MB=2048`、`DOWNLOAD_TIMEOUT_SEC=30`）。
- 每个 Task 结束跑 `make lint`（ruff）+ 该任务测试，绿后 commit。

## Review Focus

spec 隐含、最可能咬人的五类输入/故障（各已钉入对应任务的测试）：

1. **Redis 不可用时 submit/query**：应快速 503（`Task store unavailable`），不得挂死或 500 裸异常 → Task 9 测试。
2. **终态任务 TTL 过期后 query**：与"不存在"同响应 404 → Task 3 测试（fakeredis 手动 expire 模拟）。
3. **worker 崩溃/长任务**：崩溃任务被 reap 回收且计 retry、毒任务耗尽即 failed；在途长任务续租后不被误回收 → Task 4/8/10 测试。
4. **恶意/超大下载**：私网地址拒绝（白名单放行）、声明或实际超限即断、重定向每跳重查 → Task 5 测试。
5. **completed 但 result JSON 损坏 / 幽灵消息（Stream 有、Hash 无）**：query 兜底只返回前两字段；claim 遇幽灵消息 XACK 后跳过 → Task 9 / Task 3 测试。

## 与 spec 的两处显式偏离（执行时不再纠结）

1. **依赖锁定拆分**（架构 §6 要求单一 uv.lock 含 vllm）：vllm 无 macOS 轮子，Mac 上 `uv lock` 无法全域解析。决策：`pyproject.toml`/`uv.lock` 只锁服务层依赖；GPU 引擎依赖（vllm==0.19.1、torch==2.10.0、torchaudio==2.10.0、torchvision==0.25.0、FunASR git commit、safetensors/tiktoken/websockets/regex）写入 `requirements-gpu.txt`，目标机安装后 `pip freeze > environment.txt` 存档。`nano_runtime.py` 对 funasr/torch **全部懒 import**，服务层测试不触碰。
2. **解码失败重试语义**：api-design §7.2（v1.0）说解码失败耗尽重试；架构 v2.0 §4.5 规则 4 明确"音频解码失败/不支持格式 → 不可重试直接 failed"。**以 v2.0 为准**。

---

### Task 1: 项目骨架 + 配置 + 复用模块

**Files:**
- Create: `pyproject.toml`, `pytest.ini`, `ruff.toml`, `Makefile`, `.env.example`, `.gitignore`, `requirements-gpu.txt`
- Create: `app/__init__.py`, `app/core/__init__.py`, `app/core/config.py`, `app/core/security.py`, `app/core/logging.py`
- Create: `app/schemas/__init__.py`, `app/schemas/asr.py`, `app/services/__init__.py`, `app/api/__init__.py`, `app/api/v1/__init__.py`, `app/api/v1/endpoints/__init__.py`, `app/workers/__init__.py`
- Test: `tests/test_config_schemas.py`

**Interfaces:**
- Produces: `app.core.config.settings`（架构 §5 全字段）；`verify_bearer`（老服务原样）；`setup_logging(level)`；schemas `SubmitResponse / SegmentItem / TaskResult / HealthResponse`。
- `Settings.INSTANCE_ID: str = ""` 加 `model_validator(mode="after")`：为空时填 `f"{socket.gethostname()}-{os.getpid()}"`。
- `SegmentItem.speaker: Optional[str] = None`；`HealthResponse.timestamp_available: bool = True`、`hotword_supported: bool = False`（runtime 恒传 True）。其余 schema 与老服务逐字段一致。

- [ ] **Step 1: git init + 骨架文件**

`git init`；`.gitignore` 复制老服务并追加 `models/`、`uploads/`、`.venv/`、`dist/`、`environment.txt`。`security.py`/`logging.py` 从 `asr-service-align/app/core/` 原样复制。`ruff.toml` 原样复制但 `target-version = "py312"`。`pytest.ini`：注册 `gpu` marker（`gpu: 需 CUDA + 真实模型，目标机 make test-gpu 触发`），**无 addopts 过滤**（gpu 测试由 conftest 自动 skip，见 Task 7）。

`pyproject.toml`：name `asr-service-nano`，requires-python `>=3.12`，dependencies：`fastapi>=0.110.0`、`uvicorn[standard]>=0.27.0`、`pydantic>=2.5.0`、`pydantic-settings>=2.1.0`、`redis>=5.0`、`requests>=2.31.0`、`python-multipart>=0.0.9`、`numpy>=1.24.0`、`prometheus-client>=0.20`。dev 组：`pytest>=8.0`、`httpx>=0.27.0`、`ruff>=0.4.0`、`fakeredis[lua]>=2.23`。`[[index]]` 阿里镜像同老服务。

`requirements-gpu.txt`（注释注明目标机专用、Mac 不装）：
```
vllm==0.19.1
torch==2.10.0
torchaudio==2.10.0
torchvision==0.25.0
funasr @ git+https://github.com/modelscope/FunASR.git@e42443f55971d0c804dcf2973fdd2e6e09bd5611
safetensors
tiktoken
websockets
regex
soundfile
```

`Makefile`：以老服务为模板，改 `PROJECT_NAME=asr-service-nano`、`PORT?=8002`；删 build-cpu/smoke；新增：
```makefile
test-gpu: ## GPU 全链路验收（目标机）
	$(VENV_PY) -m pytest tests/ -m gpu -v
redis-dev: ## 开发机起 redis:5.0 容器（多实例测试用）
	docker run -d --rm --name nano-redis-dev -p 6379:6379 redis:5.0-alpine redis-server --appendonly yes --appendfsync everysec
```

`.env.example`：按架构 §5 全字段生成（Redis 段、Nano 引擎段、任务/热词/下载段），`ASR_API_KEY=sk-your-nano-key`。

- [ ] **Step 2: 写失败测试** `tests/test_config_schemas.py`

```python
def test_settings_defaults(monkeypatch):
    # 直接构造 Settings(_env_file=None) 断言关键默认值
    s = Settings(_env_file=None)
    assert s.PORT == 8002 and s.MAX_CONCURRENT_TASKS == 2
    assert s.TASK_TTL_SEC == 604800 and s.CLAIM_IDLE_SEC == 90
    assert s.MAX_PENDING_TASKS == 1000 and s.STREAM_KEY == "asr:tasks"
    assert s.CONSUMER_GROUP == "nano-workers" and s.MAX_DOWNLOAD_MB == 2048
    assert s.INSTANCE_ID  # 缺省自动填 hostname-pid

def test_segment_speaker_optional():
    seg = SegmentItem(id=0, start=0.0, end=1.0, text="hi")
    assert seg.speaker is None

def test_health_timestamp_available_default():
    h = HealthResponse(available=True, model="m", device="cuda:0")
    assert h.timestamp_available is True
```

- [ ] **Step 3: 跑测试确认失败**（模块不存在）

Run: `uv venv --python 3.12 && uv sync && uv run pytest tests/test_config_schemas.py -v` → FAIL（ImportError）

- [ ] **Step 4: 实现 config.py + schemas/asr.py**

config 字段逐字按架构 §5（含注释语义），`class Config: case_sensitive=True; env_file=".env"; extra="ignore"`。schemas 按上文 Interfaces。

- [ ] **Step 5: 测试转绿 + lint + commit**

Run: `uv run pytest tests/ -v && uv run ruff check app tests` → PASS
`git add -A && git commit -m "feat: scaffold nano service config/schemas/toolchain"`

---

### Task 2: task_store — Lua 原子 submit + get + 积压保护

**Files:**
- Create: `app/services/task_store.py`
- Test: `tests/test_task_store.py`

**Interfaces:**
- Produces（后续所有任务依赖，签名固定）:
```python
class BacklogFullError(Exception): ...
def sync_client() -> redis.Redis          # from_url(settings.REDIS_URL, decode_responses=True)
def async_client() -> redis.asyncio.Redis # 同上 async 版
def submit(client, fields: dict) -> str   # 生成 uuid4；Lua 原子；积压抛 BacklogFullError
async def submit_async(aclient, fields: dict) -> str
def get(client, task_id: str) -> dict | None      # HGETALL task:{id}，空返回 None
async def get_async(aclient, task_id: str) -> dict | None
def task_key(task_id: str) -> str         # f"task:{task_id}"
```
- `fields` 入参：`file_url/model/response_format/language/hotword`（str，可空串）。submit 内部补齐 Hash 字段：`status="pending", retry_count="0", max_retries=str(settings.MAX_RETRIES), worker_id="", file_path="", result="", error="", created_at/updated_at=str(time.time()), msg_id=""`。
- Lua SUBMIT（算法，照写）：`KEYS[1]=STREAM_KEY, KEYS[2]=task:{id}`；`ARGV[1]=MAX_PENDING_TASKS, ARGV[2]=task_id`，其后为 field/value 对：
```lua
if redis.call('XLEN', KEYS[1]) >= tonumber(ARGV[1]) then
  return 'BACKLOG_FULL'
end
redis.call('HSET', KEYS[2], unpack(ARGV, 3))
redis.call('XADD', KEYS[1], '*', 'task_id', ARGV[2])
return ARGV[2]
```
客户端收到 `"BACKLOG_FULL"` 字符串 → raise BacklogFullError。sync/async 共用同一脚本常量（`client.eval` / `await aclient.eval`）。

- [ ] **Step 1: 写失败测试**

fixture：`fakeredis.FakeServer()` + `fakeredis.FakeRedis(server=srv, decode_responses=True)`（模块级 `fake_server` fixture + `r` fixture）。

```python
def test_submit_writes_hash_and_stream_atomically(r):
    tid = task_store.submit(r, {"file_url": "https://x/a.wav", "model": "fun-asr-nano",
                                "response_format": "json", "language": "zh", "hotword": ""})
    h = r.hgetall(f"task:{tid}")
    assert h["status"] == "pending" and h["retry_count"] == "0"
    assert h["max_retries"] == "2" and h["created_at"]
    entries = r.xrange(settings.STREAM_KEY)
    assert entries[0][1]["task_id"] == tid

def test_submit_backlog_full(r, monkeypatch):
    monkeypatch.setattr(settings, "MAX_PENDING_TASKS", 1)
    task_store.submit(r, {...})
    with pytest.raises(task_store.BacklogFullError):
        task_store.submit(r, {...})
    assert r.xlen(settings.STREAM_KEY) == 1  # 被拒请求不产生 Hash/消息
    assert len(r.keys("task:*")) == 1

def test_get_missing_returns_none(r):
    assert task_store.get(r, "no-such-id") is None
```
另加 async 版 submit/get 各一条（`fakeredis.aioredis.FakeRedis(server=fake_server)`，`pytest.mark.asyncio` 不引入——用 `asyncio.run()` 包一层即可，不加 pytest-asyncio 依赖）。

- [ ] **Step 2: 跑测试确认失败** → FAIL（模块不存在）
- [ ] **Step 3: 实现 task_store.py 本任务部分**（Lua 常量 + 上列函数）
- [ ] **Step 4: 测试转绿 + commit**

Run: `uv run pytest tests/test_task_store.py -v` → PASS
`git commit -am "feat: atomic Lua submit with backlog guard"`

---

### Task 3: task_store — 建组 / claim / complete / TTL

**Files:**
- Modify: `app/services/task_store.py`
- Test: `tests/test_task_store.py`（追加）

**Interfaces:**
- Produces:
```python
def ensure_group(client) -> None
    # XGROUP CREATE STREAM_KEY CONSUMER_GROUP "$" MKSTREAM；ResponseError 含 "BUSYGROUP" 则忽略
def claim(client, instance_id: str) -> str | None
    # XREADGROUP GROUP group instance_id COUNT 1 BLOCK 5000 STREAMS key ">"
    # 领取后 HSET status=processing, worker_id=instance_id, msg_id=<消息id>, updated_at=now
    # Hash 不存在（幽灵消息）→ XACK 该消息并返回 None
def complete(client, task_id: str, result: dict) -> None
    # HSET status=completed, result=json.dumps(ensure_ascii=False), updated_at
    # → EXPIRE task:{id} settings.TASK_TTL_SEC → XACK msg_id（从 Hash 读）
```
- BLOCK 5000 写死常量 `CLAIM_BLOCK_MS = 5000`。

- [ ] **Step 1: 写失败测试**

```python
def test_ensure_group_idempotent(r):
    task_store.ensure_group(r); task_store.ensure_group(r)  # 第二次不抛

def test_claim_marks_processing(r):
    task_store.ensure_group(r)
    tid = task_store.submit(r, {...})
    got = task_store.claim(r, "inst-a")
    assert got == tid
    h = task_store.get(r, tid)
    assert h["status"] == "processing" and h["worker_id"] == "inst-a" and h["msg_id"]

def test_claim_empty_returns_none(r):
    task_store.ensure_group(r)
    assert task_store.claim(r, "inst-a") is None  # BLOCK 5s 后返回 None（测试容忍 5s）

def test_claim_ghost_message_acked(r):
    task_store.ensure_group(r)
    r.xadd(settings.STREAM_KEY, {"task_id": "ghost"})
    assert task_store.claim(r, "inst-a") is None
    # PEL 已清空：XPENDING summary count == 0

def test_complete_sets_ttl_and_acks(r):
    ...submit + claim...
    task_store.complete(r, tid, {"text": "你好"})
    h = task_store.get(r, tid)
    assert h["status"] == "completed" and json.loads(h["result"])["text"] == "你好"
    assert 0 < r.ttl(f"task:{tid}") <= settings.TASK_TTL_SEC
    # XACK 后 PEL 为空

def test_pending_has_no_ttl(r):
    tid = task_store.submit(r, {...}); assert r.ttl(f"task:{tid}") == -1

def test_expired_terminal_task_query_404_semantics(r):
    ...complete 后 r.delete(f"task:{tid}") 模拟 TTL 到期...
    assert task_store.get(r, tid) is None   # API 层据此 404（Task 9 钉 HTTP 断言）
```

- [ ] **Step 2: 确认失败** → FAIL
- [ ] **Step 3: 实现 ensure_group/claim/complete**
- [ ] **Step 4: 转绿 + commit** `git commit -am "feat: stream claim/complete with terminal-only TTL"`

---

### Task 4: task_store — fail_or_retry / renew / reap

**Files:**
- Modify: `app/services/task_store.py`
- Test: `tests/test_task_store.py`（追加）

**Interfaces:**
- Produces:
```python
def fail_or_retry(client, task_id: str, error: str, retryable: bool) -> None
def renew(client, task_id: str, instance_id: str) -> None
    # HSET updated_at=now + XCLAIM key group instance_id 0 <msg_id> JUSTID（刷新 idle）
def reap(client, instance_id: str, idle_sec: int) -> int   # 返回回收条数
def pending_depth(client) -> int                          # XLEN，metrics 用
```
- Lua RETRY（算法，照写；`KEYS[1]=stream, KEYS[2]=hash`；`ARGV = task_id, error, retryable("1"/"0"), ttl, now, group名`）：
```lua
local h = redis.call('HGETALL', KEYS[2])
if #h == 0 then return 0 end
local m = {}
for i = 1, #h, 2 do m[h[i]] = h[i+1] end
local rc = tonumber(m['retry_count'] or '0')
local mx = tonumber(m['max_retries'] or '0')
if m['msg_id'] ~= '' then
  redis.call('XACK', KEYS[1], ARGV[6], m['msg_id'])  -- ARGV[6]=group 名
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
```
（ARGV 顺序实现时可调整，但**XACK 旧消息必须在 XADD 新消息前后同脚本内**，且重试路径 HSET 先于 XADD。）
- `reap` 流程：`XPENDING key group - + 100` 扩展形式 → **客户端**过滤 `idle_ms > idle_sec*1000` → 逐条 `XCLAIM key group instance_id idle_sec*1000 <msg_id>`（原子，抢不到返回空则跳过）→ 读 Hash：status 已终态则仅 XACK；否则 `HSET msg_id=<claimed_id>` 后调 `fail_or_retry(retryable=True, error="Reclaimed after worker timeout")`（计一次 retry，毒任务熔断）。结尾 `XTRIM key MAXLEN ~ 10000`（常量 `STREAM_MAXLEN_APPROX = 10000`）。

- [ ] **Step 1: 写失败测试**

```python
def test_retryable_requeues_and_increments(r):
    ...submit+claim...
    task_store.fail_or_retry(r, tid, "timeout", retryable=True)
    h = task_store.get(r, tid)
    assert h["status"] == "pending" and h["retry_count"] == "1"
    assert r.xlen(settings.STREAM_KEY) == 2          # 重入队
    # 旧消息已 XACK：XPENDING summary == 1（新消息未被领取则 PEL 为 0，
    # 断言方式：claim 再次领到同一 tid）
    assert task_store.claim(r, "inst-b") == tid

def test_non_retryable_fails_immediately(r):
    ...submit+claim...
    task_store.fail_or_retry(r, tid, "404 not found", retryable=False)
    h = task_store.get(r, tid)
    assert h["status"] == "failed" and h["retry_count"] == "0"
    assert 0 < r.ttl(f"task:{tid}") <= settings.TASK_TTL_SEC

def test_poison_task_exhausts_retries(r):
    ...submit+claim...
    for _ in range(settings.MAX_RETRIES):
        task_store.fail_or_retry(r, tid, "boom", retryable=True)
        task_store.claim(r, "inst-a")
    task_store.fail_or_retry(r, tid, "boom", retryable=True)
    assert task_store.get(r, tid)["status"] == "failed"

def test_reap_reclaims_idle_and_counts_retry(r):
    ...submit+claim("inst-dead")...
    # 模拟 idle：直接改写 PEL 不可行，用 monkeypatch time 或 XCLAIM min-idle=0 路径：
    # 测试里调 reap(r, "inst-live", idle_sec=0) → 立即回收
    n = task_store.reap(r, "inst-live", idle_sec=0)
    assert n == 1
    h = task_store.get(r, tid)
    assert h["status"] == "pending" and h["retry_count"] == "1"

def test_reap_skips_terminal(r):
    ...submit+claim+complete...
    assert task_store.reap(r, "inst-live", idle_sec=0) == 0

def test_renew_refreshes_idle(r):
    ...submit+claim...
    task_store.renew(r, tid, "inst-a")
    # XPENDING 该消息 idle 重置（< 1000ms），且 updated_at 变化
```

- [ ] **Step 2: 确认失败** → FAIL
- [ ] **Step 3: 实现三个函数 + Lua RETRY**
- [ ] **Step 4: 转绿 + commit** `git commit -am "feat: retry/fail classification, lease renew, reaper"`

---

### Task 5: file_utils 加固（大小上限 / SSRF / 重定向 / 类型化异常）

**Files:**
- Create: `app/services/file_utils.py`（以老服务为底重写）
- Test: `tests/test_file_utils.py`

**Interfaces:**
- Produces:
```python
class DownloadError(Exception): ...
class DownloadTimeout(DownloadError): ...          # 可重试
class DownloadConnectionError(DownloadError): ...  # 可重试
class DownloadHTTPError(DownloadError):            # status_code>=500 可重试
    def __init__(self, status_code: int, url: str): self.status_code = status_code
class DownloadTooLarge(DownloadError): ...         # 不可重试
class SSRFBlocked(DownloadError): ...              # 不可重试
def download_file(file_url: str, task_uuid: str) -> str   # 与老服务同签名
def remove_file(file_path: str | None) -> None            # 原样复用
```
- 实现要点：`requests.get(stream=True, allow_redirects=False, timeout=(settings.DOWNLOAD_TIMEOUT_SEC, settings.DOWNLOAD_TIMEOUT_SEC))` 手动重定向循环 ≤3 跳，**每跳重新做 SSRF 检查**；SSRF：`socket.getaddrinfo(host, port)` 解析全部地址，`ipaddress` 判 `is_loopback/is_private/is_link_local/is_reserved` → SSRFBlocked；host 在 `DOWNLOAD_ALLOW_HOSTS`（逗号分隔）中则放行；Content-Length 声明 > `MAX_DOWNLOAD_MB*1024*1024` → DownloadTooLarge；流式写入计数超限即断（删除半截文件）→ DownloadTooLarge；`requests.Timeout` → DownloadTimeout，`ConnectionError/DNS` → DownloadConnectionError，非 2xx → DownloadHTTPError。文件名/落盘路径逻辑沿用老服务（`{task_uuid}{ext}`）。

- [ ] **Step 1: 写失败测试**

测试用真实本地 HTTP：`http.server.ThreadingHTTPServer` 起在 `127.0.0.1` 随机端口（fixture），并 `monkeypatch.setattr(settings, "DOWNLOAD_ALLOW_HOSTS", "127.0.0.1")` 放行——这同时验证白名单路径。

```python
def test_download_ok(http_srv, tmp_uploads):        # 200 返回文件路径且内容一致
def test_content_length_precheck_rejects(http_srv, monkeypatch):
    monkeypatch.setattr(settings, "MAX_DOWNLOAD_MB", 0)  # 0MB 上限
    with pytest.raises(DownloadTooLarge): download_file(url, "t1")
def test_stream_cap_interrupts(http_srv, monkeypatch):
    # handler 不发 Content-Length、发 2MB 数据；MAX_DOWNLOAD_MB=1 → DownloadTooLarge
    # 且 uploads 目录无残留半截文件
def test_http_404_typed(http_srv):
    with pytest.raises(DownloadHTTPError) as ei: ...
    assert ei.value.status_code == 404
def test_ssrf_loopback_blocked_without_allowlist(http_srv, monkeypatch):
    monkeypatch.setattr(settings, "DOWNLOAD_ALLOW_HOSTS", "")
    with pytest.raises(SSRFBlocked): download_file(url, "t")
def test_redirect_rechecked_each_hop(http_srv, monkeypatch):
    # 白名单只放行 127.0.0.1，handler 302 → http://10.0.0.1/x → SSRFBlocked
def test_redirect_limit(http_srv):
    # handler 无限 302 自指 → 第 4 跳抛 DownloadError
def test_timeout_typed(monkeypatch):
    # monkeypatch requests.get 抛 requests.Timeout → DownloadTimeout
```

- [ ] **Step 2: 确认失败** → FAIL
- [ ] **Step 3: 实现 file_utils.py**
- [ ] **Step 4: 转绿 + commit** `git commit -am "feat: hardened downloader with SSRF guard and typed errors"`

---

### Task 6: nano_runtime 纯函数层（热词 / language / 归一化 / 偏移 / 降级）

**Files:**
- Create: `app/services/nano_runtime.py`（本任务只写模块级常量与纯函数，引擎部分 Task 7）
- Test: `tests/test_nano_runtime.py`

**Interfaces:**
- Produces:
```python
class AudioDecodeError(Exception): ...   # 不可重试
class EngineError(Exception): ...        # 可重试（含引擎不可用/OOM/瞬时异常）
LANGUAGE_MAP = {"": "auto", "zh": "中文", "en": "English", "ja": "日文", "yue": "粤语", "ko": "韩文"}
def map_language(lang: str | None) -> str          # 未命中原样透传；None→"auto"
def _normalize_hotword(raw: str | None) -> list[str]  # 老服务框架，返回 list（含 strip 每词）
def _resolve_hotword(raw: str | None) -> list[str]    # 开关/默认词表回退；关闭返回 []
def max_new_tokens_for(seg_sec: float) -> int         # min(settings.MAX_NEW_TOKENS_CAP, max(1, int(seg_sec * 8)))
def assemble_result(key: str, segments: list[dict]) -> dict
    # segments 元素：{"text": str, "start": int, "end": int, "timestamp": [[int,int],...]}
    # 返回架构 §4.1 归一化 dict：key/text(拼接)/timestamp(全文件字级 flatten)/
    #   sentence_info(每段 + "spk": 0)
def offset_timestamps(pairs: list[list[int]], offset_ms: int) -> list[list[int]]
```
- 热词清洗规则逐条沿用老服务 `_normalize_hotword`（分隔符正则 `[\s,，、;；|]+`、去重保序、URL 丢弃、词数/字数截断），仅返回类型改 list。
- **本文件顶层不得 import funasr/torch/numpy 之外的重依赖**（numpy 可顶层）。

- [ ] **Step 1: 写失败测试**

```python
def test_hotword_split_dedup_order():
    assert _normalize_hotword("希壤, 数智人，希壤;元宇宙|希壤") == ["希壤", "数智人", "元宇宙"]
def test_hotword_url_dropped():
    assert _normalize_hotword("https://evil/x http://a/b 正常词") == ["正常词"]
def test_hotword_truncation(monkeypatch):
    monkeypatch.setattr(settings, "MAX_HOTWORD_WORDS", 2)
    assert _normalize_hotword("a b c") == ["a", "b"]
    monkeypatch.setattr(settings, "MAX_HOTWORD_WORDS", 100)
    monkeypatch.setattr(settings, "MAX_HOTWORD_CHARS", 3)
    assert _normalize_hotword("ab cd ef") == ["ab"]
def test_hotword_disabled_and_default(monkeypatch):
    monkeypatch.setattr(settings, "DEFAULT_HOTWORDS", "兜底词")
    assert _resolve_hotword("") == ["兜底词"]
    monkeypatch.setattr(settings, "HOTWORD_ENABLED", False)
    assert _resolve_hotword("任何") == []
def test_language_map():
    assert map_language("zh") == "中文" and map_language("") == "auto"
    assert map_language(None) == "auto" and map_language("fr") == "fr"
def test_max_new_tokens_cap():
    assert max_new_tokens_for(10) == 80 and max_new_tokens_for(3600) == 512
def test_offset_timestamps():
    assert offset_timestamps([[0, 100], [100, 250]], 60000) == [[60000, 60100], [60100, 60250]]
def test_assemble_result_shape():
    segs = [{"text": "你好", "start": 0, "end": 2000, "timestamp": [[0, 500], [500, 2000]]},
            {"text": "世界", "start": 60000, "end": 61000, "timestamp": []}]
    out = assemble_result("audio", segs)
    assert out["key"] == "audio" and out["text"] == "你好世界"
    assert out["timestamp"] == [[0, 500], [500, 2000]]
    assert out["sentence_info"][1]["spk"] == 0
    assert out["sentence_info"][1]["start"] == 60000
def test_ctc_degraded_empty_word_timestamps():
    # 所有段 timestamp=[] → 全局 timestamp==[]，sentence_info 保留段级 start/end
```

- [ ] **Step 2: 确认失败** → FAIL
- [ ] **Step 3: 实现纯函数层**
- [ ] **Step 4: 转绿 + commit** `git commit -am "feat: nano runtime pure layer (hotword/language/normalize)"`

---

### Task 7: nano_runtime 引擎管线 + get_status + 模型下载脚本 + GPU 冒烟

**Files:**
- Modify: `app/services/nano_runtime.py`
- Create: `scripts/download_models.py`, `tests/conftest.py`, `tests/test_smoke_fullchain.py`
- Test: `tests/test_nano_runtime.py`（追加，mock 引擎）

**Interfaces:**
- Produces:
```python
def transcribe_local(file_path: str, hotword: str | None = None,
                     language: str | None = None) -> dict   # 契约见 api-design §8
def get_status() -> dict   # {available, model, device, hotword_supported: True, timestamp_available}
# 内部可 mock 接缝（测试 monkeypatch 这些名字）：
def _get_engine()          # 双检锁单例 AutoModelVLLM；失败置 _available=False 并 raise EngineError
def _get_vad()             # funasr.AutoModel(model=本地vad目录, device="cpu") 单例
def _load_waveform(path) -> "np.ndarray"   # 16k mono float32；ffmpeg 兜底；失败 AudioDecodeError
def _vad_segments(wav) -> list[tuple[int, int, "np.ndarray"]]  # (start_ms, end_ms, 段波形)
```
- 管线实现（架构 §4.1 五阶段）：`_load_waveform` → 短音频（总长 ≤ MAX_SEGMENT_SEC 且 VAD 单段）直通 → `_vad_segments`（`dynamic_silence=True`，单段 >60s 按静音兜底硬切）→ 逐段组 `generate` 入参：`language=map_language(language)`、`temperature=0.0`、`repetition_penalty=1.0`、`max_new_tokens=max_new_tokens_for(段秒)`、`hotwords=_resolve_hotword(hotword)`（空列表不传该 kwarg）→ 批量 `engine.generate(段波形列表, ...)` → 每段字级时间戳 `offset_timestamps(seg_ts, start_ms)`；CTC 降级（引擎无字级输出）时段时间戳取 VAD 区间、字级 `[]` → `assemble_result(Path(file_path).stem, segs)`。
- 所有 funasr/torch import 在函数体内（懒加载）。`_get_engine` 用 `threading.Lock` 双检锁；`AutoModelVLLM(model=本地目录, gpu_memory_utilization=settings.GPU_MEMORY_UTILIZATION, tensor_parallel_size=settings.TENSOR_PARALLEL_SIZE, max_model_len=settings.MAX_MODEL_LEN, device=settings.NANO_DEVICE)`。本地目录解析：`MODELS_DIR/FunAudioLLM/Fun-ASR-Nano-2512`（存在即用，不存在把 settings.NANO_MODEL 原样交给 funasr）。`timestamp_available = settings.TIMESTAMP_ENABLED and 引擎未报 CTC 禁用`（加载后探测引擎属性/警告标志，探测不到默认 True）。
- `get_status()` 触发 `_get_engine()`（捕获 EngineError 返回 available=False，不抛）；`model` 字段回显 `settings.NANO_MODEL`。
- `tests/conftest.py`：顶部 env 覆盖（`ASR_API_KEY="smoke-test-key"`、`UPLOAD_DIR=tmp`、`REDIS_URL` 指占位）先于 app import；`pytest_collection_modifyitems`：gpu 标记测试在 `torch.cuda.is_available()` 为 False（含 ImportError）时 `pytest.skip("CUDA not available")`。client/auth_headers/seed fixture 在 Task 9 补。
- `tests/test_smoke_fullchain.py`：`pytestmark = pytest.mark.gpu`；真实引擎跑官方 example 音频 → `transcribe_local` 断言 text 非空、sentence_info 时间单调递增、Σ段时长 >0；同音频连续 2 次调用 text 一致（架构 §8 风险 4）。
- `scripts/download_models.py`：ModelScope snapshot 下载 `FunAudioLLM/Fun-ASR-Nano-2512`（`--revision` 可选，缺省读 settings.NANO_MODEL_REVISION）+ `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch@v2.0.4` 到 `models/<id>`；`--local-dir SRC` 离线拷贝模式；下载后校验目录含 `config.yaml` 与 `model.pt`，缺 `Qwen3-0.6B-vllm/` 时打印"需预热抽取"警告（不报错）。

- [ ] **Step 1: 写失败测试（mock 接缝，Mac 可跑）**

```python
def test_transcribe_pipeline_offsets_and_params(monkeypatch):
    # mock _load_waveform 返回 90s 假波形；_vad_segments 返回两段
    #   [(0, 30000, w1), (60000, 90000, w2)]
    # mock _get_engine 返回 FakeEngine，generate 记录 kwargs 并返回
    #   两段结果（text + 段内字级 timestamp [[0,1000]] 等）
    out = nano_runtime.transcribe_local("/tmp/meeting.wav", hotword="希壤", language="zh")
    kw = fake_engine.calls[0]
    assert kw["temperature"] == 0.0 and kw["repetition_penalty"] == 1.0
    assert kw["language"] == "中文" and kw["hotwords"] == ["希壤"]
    assert kw["max_new_tokens"] == 240          # 30s * 8
    assert out["key"] == "meeting"
    assert out["sentence_info"][1]["timestamp"][0][0] >= 60000  # 偏移回加
def test_short_audio_single_segment_passthrough(monkeypatch):
    # 5s 单段：generate 只调一次，段 start/end 即 VAD 区间
def test_ctc_degraded_keeps_segment_times(monkeypatch):
    # generate 返回无字级 timestamp → 全局 timestamp==[]，段级 start/end 保留
def test_decode_error_typed(monkeypatch):
    # _load_waveform 抛 AudioDecodeError 原样上抛（worker 据此不重试）
def test_engine_failure_sets_unavailable(monkeypatch):
    # _get_engine 内部构造抛异常 → get_status()["available"] is False，不抛
def test_get_status_shape():
    # mock 引擎成功 → 五字段齐全，hotword_supported is True
```

- [ ] **Step 2: 确认失败** → FAIL
- [ ] **Step 3: 实现引擎管线 + get_status + conftest gpu-skip + 下载脚本 + fullchain 文件**
- [ ] **Step 4: 转绿（fullchain 在 Mac 显示 skipped）+ commit**

Run: `uv run pytest tests/ -v` → 非 gpu 全 PASS，gpu skipped
`git commit -am "feat: nano engine pipeline with lazy load, model download script, gpu smoke"`

---

### Task 8: worker 骨架（WorkerPool / process_one / 心跳续租 / reaper / 优雅停机）

**Files:**
- Create: `app/workers/asr_worker.py`
- Test: `tests/test_worker.py`

**Interfaces:**
- Consumes: task_store 全部函数（Task 2–4）、`download_file/remove_file` + 异常类型（Task 5）、`transcribe_local` + `AudioDecodeError/EngineError`（Task 6–7）。
- Produces:
```python
def process_one(client, instance_id: str, task_id: str) -> None
    # 下载→transcribe_local(path, hotword, language)→组装 result→complete
    # 异常→_retryable(e) 分类→fail_or_retry；finally remove_file + 停心跳
class WorkerPool:
    def __init__(self, instance_id: str, client=None): ...  # client 缺省 task_store.sync_client()
    def start(self) -> None   # ensure_group + MAX_CONCURRENT_TASKS 个 worker 线程 + 1 reaper 线程（daemon）
    def stop(self, timeout: float | None = None) -> None
    # 置停止标志→worker BLOCK 到期退出→join 上限 settings.DRAIN_TIMEOUT_SEC；超时不 XACK 留给 reap
def start_workers() -> None   # 模块级默认池（settings.INSTANCE_ID），幂等
def stop_workers() -> None
def _retryable(exc: Exception) -> bool
```
- result 组装与老服务同构但 `speaker=None`：`{"task_id", "task_status": "completed", "text", "language": 请求原值, "duration": Σ段秒, "segments": [{"id", "start", "end", "text", "speaker": None}]}`。
- `_retryable`：`DownloadTimeout/DownloadConnectionError/EngineError` → True；`DownloadHTTPError` → `status_code >= 500`；`DownloadTooLarge/SSRFBlocked/AudioDecodeError` → False；未知异常 → True（保守，毒任务由 retry 上限熔断）。
- 心跳：process_one 期间起 `_Heartbeat` 线程（每 30s `task_store.renew`，`threading.Event.wait(30)` 可中断），finally 停止。worker 领到任务后 `HSET file_path`（下载完成后，供观测）。
- reaper 线程：每 `REAP_INTERVAL_SEC` 调 `task_store.reap(client, instance_id, settings.CLAIM_IDLE_SEC)`，异常捕获记日志不退出。

- [ ] **Step 1: 写失败测试**（fakeredis + monkeypatch `app.workers.asr_worker.transcribe_local` / `download_file`）

```python
def test_process_one_completes(r, monkeypatch):
    # mock download 写临时文件返回路径；mock transcribe 返回固定归一化 dict（两段）
    tid = submit + claim
    asr_worker.process_one(r, "inst-a", tid)
    h = task_store.get(r, tid); res = json.loads(h["result"])
    assert h["status"] == "completed"
    assert res["segments"][0]["speaker"] is None
    assert res["language"] == "zh"                 # 回显原值
    assert res["duration"] == pytest.approx(Σ(end-start)/1000)
    assert not os.path.exists(downloaded_path)     # finally 清理
def test_retryable_classification():
    assert _retryable(DownloadTimeout("t")) and _retryable(EngineError("oom"))
    assert _retryable(DownloadHTTPError(503, "u")) and not _retryable(DownloadHTTPError(404, "u"))
    assert not _retryable(AudioDecodeError("bad")) and not _retryable(SSRFBlocked("x"))
    assert _retryable(RuntimeError("unknown"))
def test_process_one_non_retryable_fails_without_burn(r, monkeypatch):
    # mock download 抛 DownloadHTTPError(404) → status=failed, retry_count=="0"
def test_process_one_retryable_requeues(r, monkeypatch):
    # mock transcribe 抛 EngineError → pending, retry_count=="1"
def test_heartbeat_renews_during_long_task(r, monkeypatch):
    # mock transcribe sleep 0.2s；心跳间隔 monkeypatch 为 0.05s
    # 记录 renew 调用次数 ≥ 2（monkeypatch task_store.renew 计数包装）
def test_pool_graceful_drain(r, monkeypatch):
    # WorkerPool("inst-p", client=r)；mock transcribe sleep 0.3s
    # 提交 1 任务→start→等 processing→stop(timeout=5)→任务 completed（在途完成）
def test_pool_stop_timeout_leaves_processing(r, monkeypatch):
    # mock transcribe sleep 5s；stop(timeout=0.2) 返回后任务仍 processing 且未 XACK
```

- [ ] **Step 2: 确认失败** → FAIL
- [ ] **Step 3: 实现 asr_worker.py**
- [ ] **Step 4: 转绿 + commit** `git commit -am "feat: streams worker pool with lease heartbeat and graceful drain"`

---

### Task 9: API 端点 + main lifespan + 契约测试

**Files:**
- Create: `app/api/v1/api.py`, `app/api/v1/endpoints/asr.py`, `app/main.py`
- Modify: `tests/conftest.py`（补 client/auth/seed fixture）
- Test: `tests/test_smoke_api.py`

**Interfaces:**
- Consumes: `task_store.submit_async/get_async/async_client/ensure_group/BacklogFullError`；`nano_runtime.get_status`；`start_workers/stop_workers`。
- Produces: FastAPI `app.main:app`；路由无前缀（`API_V1_STR=""`）。
- `main.lifespan`：`app.state.redis = task_store.async_client()` → `ensure_group`（用 sync_client，容错：Redis 不可达时记 error 继续启动，/ready 反映）→ `start_workers()` → yield → `stop_workers()` → `await app.state.redis.aclose()`。
- endpoints：
  - `GET /live` → 200 `{"status": "alive"}`（不触碰引擎/Redis）。
  - `GET /ready` → `await asyncio.to_thread(get_status)` 且 `await request.app.state.redis.ping()` 均成功 → 200 `{"status": "ready"}`；否则 503 `{"detail": "Not ready"}`。
  - `GET /health` → `HealthResponse(**await asyncio.to_thread(get_status))`（保留懒加载触发语义）。
  - `POST /v1/audio/transcriptions-asyn/submit`：Form 字段同老服务，但 `model: str = Form("fun-asr-nano")`；`model != "fun-asr-nano"` → 400，detail 按 api-design §3.3 原文；`BacklogFullError` → 429 `"Too many pending tasks; retry later"`；`redis.exceptions.ConnectionError` → 503 `"Task store unavailable"`；其它异常 → 500 `"Failed to submit task"`。
  - `GET /v1/audio/transcriptions-asyn/query`：UUID 校验 400 `"Invalid task_id format"` → `get_async` None → 404 `"Task not found"` → 映射逻辑逐行沿用老服务（completed 解析 result JSON、损坏兜底两字段；failed 带 error；pending/processing 两字段）；Redis ConnectionError → 503。
  - `GET /` → `{"service": settings.PROJECT_NAME, "version": "1.0.0", "docs": "/docs"}`。
- conftest 补：monkeypatch `task_store.async_client` 返回 `fakeredis.aioredis.FakeRedis(server=共享FakeServer, decode_responses=True)`、`task_store.sync_client` 返回同 server 的同步 FakeRedis、`start_workers/stop_workers` 空操作、`app.api.v1.endpoints.asr.get_status` mock；`seed_task` fixture 直接调 `task_store.submit` + 可选 `complete/fail_or_retry` 写状态。

- [ ] **Step 1: 写失败测试**（api-design §9 清单全覆盖）

```python
def test_submit_default_model(client, auth_headers, fake_r):
    resp = client.post(SUBMIT, data={"file_url": "https://x/a.wav"}, headers=auth_headers)
    assert resp.status_code == 200
    tid = resp.json()["task_id"]
    assert task_store.get(fake_r, tid)["model"] == "fun-asr-nano"
def test_submit_wrong_model_400_no_record(client, auth_headers, fake_r):
    resp = client.post(SUBMIT, data={"file_url": "...", "model": "funasr-standard"}, ...)
    assert resp.status_code == 400 and "asr-service-align" in resp.json()["detail"]
    assert fake_r.keys("task:*") == []
def test_submit_missing_file_url_422 / test_missing_auth_422 / test_bad_bearer_401 / test_wrong_key_401
def test_submit_backlog_429(client, auth_headers, monkeypatch):
    monkeypatch.setattr(settings, "MAX_PENDING_TASKS", 0) → 429
def test_query_invalid_uuid_400 / test_query_missing_404
def test_query_four_states_field_sets(client, seed_task):
    # pending/processing 仅 {task_id, task_status}（其余字段 None 不出现或为 null，
    # 断言 resp.json() 的非 None 键集合）；completed 全字段；failed 带 error
def test_completed_speaker_null_and_language_echo(client, seed_task):
    # seed completed result（language="zh"）→ segments[].speaker is None；language=="zh"
def test_completed_corrupt_result_fallback(client, seed_task):
    # Hash result="{broken" → 200 且仅前两字段有值
def test_expired_task_404(client, seed_task, fake_r):
    # complete 后 fake_r.delete(key) → 404
def test_redis_down_503(client, auth_headers, monkeypatch):
    # mock app.state.redis 的方法抛 redis.exceptions.ConnectionError → submit/query 均 503
def test_health_has_timestamp_available(client):
    assert "timestamp_available" in client.get("/health").json()
def test_submit_ok_when_engine_unavailable(client, auth_headers, monkeypatch):
    # get_status mock available=False → submit 仍 200
def test_live_no_deps(client):        # /live 200（引擎/Redis 均 mock 为不可用也 200）
def test_ready_reflects_engine_and_redis(client, monkeypatch):  # 任一不可用 → 503
def test_root_service_info(client):
    assert client.get("/").json()["service"] == "ASR-Service-Nano"
```

- [ ] **Step 2: 确认失败** → FAIL
- [ ] **Step 3: 实现 api.py / asr.py / main.py + conftest fixture**
- [ ] **Step 4: 全量测试转绿 + commit**

Run: `uv run pytest tests/ -v` → 全 PASS（gpu skipped）
`git commit -am "feat: redis-backed API with live/ready split and contract tests"`

---

### Task 10: 多实例验收（真实 redis:5.0 容器，兼 5.0 命令兼容性验收）

**Files:**
- Create: `tests/test_multi_instance.py`

**Interfaces:**
- Consumes: `WorkerPool`、task_store 全部、`process_one`；monkeypatch `asr_worker.transcribe_local`/`download_file`（mock runtime，不占 GPU）。
- 模块级 fixture `real_redis`（session  scope）：探测 docker 可用（`subprocess.run(["docker", "info"])`），不可用 `pytest.skip("docker unavailable")`；`docker run -d --rm -p <随机空闲端口>:6379 redis:5.0-alpine redis-server --appendonly yes --appendfsync everysec` → 轮询 PING 就绪（≤15s）→ yield `redis.Redis.from_url(...)` → 容器 stop。每测试前 `FLUSHDB`。**本文件所有 Redis 操作走真实 5.0 服务端，白名单外命令在此直接报错。**

- [ ] **Step 1: 写测试**

```python
def test_competing_claims_no_duplicate(real_redis, monkeypatch):
    # 提交 20 任务；两个 WorkerPool("inst-a"/"inst-b", client=真实连接) 各 2 worker
    # mock transcribe 返回固定 dict 并记录 task_id（线程安全 list）
    # 等全部 completed（≤30s 轮询）→ 断言执行记录无重复、每任务 worker_id ∈ {a, b}
def test_crash_recovery(real_redis, monkeypatch):
    # inst-dead 仅 claim 不处理（模拟崩溃）；monkeypatch settings.CLAIM_IDLE_SEC=1
    # inst-live 池运行 reaper → 任务最终 completed 且 retry_count ≥ 1
def test_lease_renew_prevents_false_reclaim(real_redis, monkeypatch):
    # CLAIM_IDLE_SEC=1；inst-a process_one 处理 sleep 3s 任务（心跳 0.5s，monkeypatch 间隔）
    # 期间 inst-b reap 循环 → 断言任务只被执行一次
def test_graceful_stop_no_stuck_processing(real_redis, monkeypatch):
    # 池 A 处理 sleep 1s 任务中 stop(timeout=10) → completed；
    # 另一路 stop(timeout=0) → 任务留 processing → 池 B reap 后 completed
def test_redis_restart_aof_recovery(real_redis, ...):
    # 提交任务（不起 worker）→ docker restart 容器 → 等 PING →
    # 断言 Hash 仍在 → 起池 → completed
```

- [ ] **Step 2: 跑测试**（需 docker；无 docker 环境自动 skip）

Run: `uv run pytest tests/test_multi_instance.py -v` → PASS（或 skipped）

- [ ] **Step 3: 若真实 5.0 暴露命令兼容问题 → 修 task_store 后重跑至绿**
- [ ] **Step 4: commit** `git commit -am "test: multi-instance acceptance on real redis 5.0"`

---

### Task 11: /metrics 可观测

**Files:**
- Modify: `app/main.py`（mount `/metrics`）, `app/api/v1/endpoints/asr.py`（submit 计数）, `app/workers/asr_worker.py`（完成/失败计数）, `app/services/task_store.py`（如需）
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces: `app/core/metrics.py`：
```python
TASKS_SUBMITTED = Counter("asr_tasks_submitted_total", "...")
TASKS_COMPLETED = Counter("asr_tasks_completed_total", "...")
TASKS_FAILED = Counter("asr_tasks_failed_total", "...")   # 终态 failed 才计
TASKS_RETRIED = Counter("asr_tasks_retried_total", "...")
PENDING_DEPTH = Gauge("asr_pending_depth", "...")         # submit 后 set(pending_depth)
```
`main.py`：`app.mount("/metrics", make_asgi_app())`（prometheus_client，无鉴权）。计数点：submit 成功后、complete 后、fail_or_retry 落 failed 后/重试后（在 worker 侧计数，避免 task_store 依赖 metrics）。

- [ ] **Step 1: 写失败测试**：submit 一次 → `/metrics` 200 且含 `asr_tasks_submitted_total 1.0` 与 `asr_pending_depth`；process_one 成功/失败路径计数各断言一次。
- [ ] **Step 2: 确认失败** → FAIL
- [ ] **Step 3: 实现** 
- [ ] **Step 4: 转绿 + commit** `git commit -am "feat: prometheus metrics for queue depth and task outcomes"`

---

### Task 12: 交付物（Dockerfile.gpu / compose / 预热脚本 / 离线 wheels）

**Files:**
- Create: `Dockerfile.gpu`, `docker-compose.gpu.yml`, `scripts/preheat.py`, `wheels/download.sh`, `wheels/collect.sh`, `.dockerignore`
- Modify: `Makefile`（package 目标适配：镜像 tar + redis 镜像 tar + wheels + compose + deploy.sh）

**Interfaces:**
- Consumes: 全部前置任务产物。本任务无新 Python 接口（preheat 脚本除外）。
- `Dockerfile.gpu`（架构 §7.2）：基础 `python:3.12-slim-bookworm`（daocloud 镜像前缀同老服务）；apt 装 ffmpeg/curl（bookworm 阿里源）；`uv sync --frozen --no-dev`；`COPY requirements-gpu.txt wheels/` → `pip install --no-index --find-links wheels -r requirements-gpu.txt`（离线轮子由 wheels/download.sh 在联网机预下载；构建期无轮子时回退在线 pip）；`COPY app/ scripts/`；构建期跑 `python scripts/preheat.py --extract-only`（仅权重抽取，无 GPU 也可执行；模型目录构建期不存在则跳过并打印警告——生产模型卷必须已预热）；EXPOSE 8002；`HEALTHCHECK --start-period=300s CMD curl -fsS http://localhost:8002/live`；CMD uvicorn 端口 8002。
- `docker-compose.gpu.yml`（架构 §7.1 照写）：redis:5.0-alpine（AOF everysec + redis-data 卷 + restart always）；nano-0（CUDA_VISIBLE_DEVICES=0, PORT=8002, INSTANCE_ID=nano-0, REDIS_URL=redis://redis:6379/0，models 只读挂载 + uploads/inst0，GPU reservation，depends_on redis）；nano-1 与 nginx 以注释块提供。
- `scripts/preheat.py`：`--extract-only` 调 FunASR `prepare_vllm_model_dir()` 抽取 `Qwen3-0.6B-vllm/`；无该 flag 时追加单条示例音频推理（目标机 GPU 预热用）。懒 import，Mac 上 `--help` 可运行。
- `wheels/download.sh`：按 `uv export --no-dev` + requirements-gpu.txt 在 linux/amd64 + py312 平台下载轮子（`pip download --platform manylinux2014_x86_64 --python-version 312 --only-binary=:all:`，torch/vllm 走官方 CUDA 索引注释说明）；`collect.sh` 沿用老服务思路收集本地缓存。
- Makefile `package`：老服务模板改造——交付物加 `docker save redis:5.0-alpine`、compose 用仓库的 docker-compose.gpu.yml、deploy.sh 先 load 两个镜像再 compose up；README 注明持久性承诺（架构 §1.5：AOF everysec 最多丢 1s；卷丢失=历史丢失可空载重启）与"禁止生产首启抽取 Qwen3-0.6B-vllm"。

- [ ] **Step 1: 写全部交付文件**（本任务验证以静态检查为主，GPU 构建在目标机验收）
- [ ] **Step 2: 本机可验证项**

Run: `docker compose -f docker-compose.gpu.yml config -q` → 语法通过
Run: `uv run python scripts/preheat.py --help` → 正常输出（不触发引擎 import）
Run: `uv run pytest tests/ -v && uv run ruff check app scripts tests` → 全绿

- [ ] **Step 3: commit** `git commit -am "feat: gpu delivery artifacts (dockerfile/compose/preheat/offline wheels)"`

---

## Test Plan（最终验收）

1. 开发机：`make test` 全绿（gpu 测试 skipped）；`make lint` 无告警。
2. 开发机（有 docker）：`uv run pytest tests/test_multi_instance.py -v` 全绿 = Redis 5.0 命令兼容 + 竞争领取/崩溃回收/续租/优雅停机/AOF 恢复验收。
3. 目标机（M2/M4 时执行，不在本计划开发机范围）：`make models && uv pip install -r requirements-gpu.txt && make test-gpu`；`docker compose -f docker-compose.gpu.yml up -d` 后 `/ready` 绿、curl submit→query 出 text+segments。
4. 回归对照/稳定性/性能压测（架构 §9.2 第 4–6 条）为目标机人工验收项，产出 `docs/benchmark.md`，不阻塞代码交付。

## Assumptions

- vllm==0.19.1 / torch==2.10.0 / FunASR commit 按 spec 原文写入 requirements-gpu.txt；若目标机解析失败，按架构 §6 纪律在目标机重新锁定并记录 environment.txt，不改服务层代码。
- Mac 开发机不安装 GPU 依赖；所有引擎相关测试 mock 接缝（Task 7 定义的可 monkeypatch 函数名）。
- `redis:5.0-alpine` 镜像可拉取（Docker Hub 或内网镜像源）；拉取失败时 multi_instance 测试 skip 并在交付前于有镜像的环境补跑。
- 老服务目录 `asr-service-align/` 只读参考，不做任何修改。