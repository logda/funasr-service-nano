# asr-service-nano 架构设计方案

> 版本：v2.0（2026-11）——Redis-only 任务层重写版
> 上游服务：`asr-service-align`（SeACo-Paraformer，下称"老服务"）
> 模型：FunAudioLLM/Fun-ASR-Nano-2512（0.8B，SenseVoice 编码器 + Qwen3-0.6B LLM 解码）
> 推理路径：FunASR 拆分引擎（路径 A）；引擎为本服务的 `NanoAsyncEngine`（继承 funasr 的 `FunASRNanoVLLM`，LLM 解码走 vLLM 在线用法 `AsyncLLM`）
> 配套文档：[api-design.md](./api-design.md)（接口契约，待按 v2.0 同步增补）

**v2.0 相对 v1.0 的决策变更**（需求升级：生产级、同机多实例、并发 >1）：

| 项       | v1.0                   | v2.0                                                 | 理由                                                 |
| -------- | ---------------------- | ---------------------------------------------------- | ---------------------------------------------------- |
| 任务存储 | SQLite（复用老服务）   | **Redis Hash（唯一事实源）**                         | 同机多实例共享状态；历史任务丢失风险可容忍（已确认） |
| 任务受领 | 单 worker 线程轮询 DB  | **Redis Streams 消费者组**（领取/租约/回收原生语义） | 跨实例原子领取，崩溃任务自动转移                     |
| 并发模型 | MAX_CONCURRENT_TASKS=1 | 每实例多 worker 线程（默认 2）；多卡每卡一实例       | 单卡流水线重叠 + vLLM 连续批处理；多卡近线性扩展     |
| ORM/迁移 | SQLAlchemy + aiosqlite | **删除**（无 schema、无迁移）                        | 轻量化，离线 wheels 清单变短                         |
| 探活     | /health 兼任懒加载触发 | /live 与 /ready 拆分，/health 保留兼容               | 防编排误杀冷启动实例                                 |
| 结果保留 | 永久落库               | 终态任务 TTL（默认 7 天），过期 query 404            | 内存有界；契约语义变化，向下游声明                   |

---

## 1. 背景与目标

### 1.1 为什么另起服务（已定决策，不变）

- **依赖不可调和**：老服务锁定 `funasr==1.3.1` + `torch==2.6.0`，且 runtime 内含
  针对 funasr 1.3.1/1.4.x 内部符号的 monkeypatch；Nano 要求新版 funasr + vLLM，
  官方文档明确禁止在已验证 FunASR 环境上原地升级。
- **能力面不同**：Nano 原生无说话人分离（官方 TODO），时间戳依赖 CTC 权重；
  nano 服务的 diarization 靠按需挂载 CAM++ 补齐（见 §3.1 `enable_speaker`），
  效果与老服务 Paraformer 版不等价，老服务的 diarization/字级时间戳契约不能被
  Nano 完全平替，两服务仍是**并存路由**关系。
- **资源画像不同**：0.8B 自回归模型需 GPU + vLLM 批处理，与老服务 CPU 可跑的
  非自回归串行 worker 不匹配。

### 1.2 为什么选 AutoModelVLLM 拆分引擎而非原生 vllm serve（已定决策，不变）

| 需求                  | AutoModelVLLM（选用）               | 原生 vllm serve（不选） |
| --------------------- | ----------------------------------- | ----------------------- |
| segments + 时间戳契约 | CTC forced alignment 现成           | 仅纯文本，需自建        |
| 长音频                | 服务层动态 VAD（≤60s/段）现成       | 官方未做长音频验收      |
| 热词                  | `generate(hotwords=[...])` 原生支持 | OpenAI 接口无入口       |
| 集成形态              | Python 库，进程内替换 runtime 层    | 跨进程 HTTP，需补管线   |

多实例形态是"**每卡一进程**"，不是"引擎独立服务化"，路径 A 决策不受影响。

### 1.3 设计目标（v2.0 修订）

1. **对外契约兼容**：`submit/query` 接口路径、参数、响应结构与老服务一致，
   下游按 `model` 字段路由即可切换。增量差异仅三处：终态任务 TTL 过期 404、
   积压保护 429、`/live` `/ready` 新端点（见 §4.4 与 api-design.md）。
2. **生产级同机多实例**：多卡每卡一实例；单卡单实例提并发。
   共享 Redis 使 query 无状态——请求打到任意实例均可，入口可挂 Nginx 轮询。
3. **最小状态面**：全服务只有一个有状态组件（Redis），无数据库、无 MQ、无 ORM。
4. **环境完全隔离**：独立仓库、独立 uv.lock、独立 Docker 镜像、独立端口/Redis db/上传目录。
5. **离线可交付**：延续 wheels + 本地模型目录的内网部署模式，交付清单仅增加
   一个 Redis 官方镜像。
6. **Redis 兼容基线：5.0.0 / standalone**。Streams 与消费者组恰为 5.0 引入的能力，
   本设计仅使用 5.0 命令集（兼容约束见 §4.5）；不依赖集群/哨兵，
   `REDIS_URL` 单实例直连，可对接内网既有 Redis 5.0.0。

### 1.4 非目标（本期不做）

- 实时流式识别（`serve_realtime_ws.py` 场景）
- 说话人分离**默认路径**（`enable_speaker` 默认 false 时不加载 CAM++、不走 VAD；
  显式开启时按需挂载 CAM++，见 §3.1；`SPK_ENABLED=false` 可整体关闭）
- OpenAI Whisper 兼容同步接口（`/v1/audio/transcriptions`）
- 多卡 Tensor Parallel（预留参数，单卡起步；横向扩展走多实例而非 TP）
- 跨机部署 / Redis 高可用（哨兵/集群）：同机约束下不做，Redis 单点 + AOF 恢复
- 幂等提交（client_request_id 去重）：缓做，见附录 B

### 1.5 持久性承诺（明确写入运维文档）

- Redis 开 **AOF everysec**：进程崩溃最多丢失最后 1 秒的写入（含任务与结果）。
- Redis 数据卷损坏/丢失 = 全部任务历史丢失，服务可空载重启继续接新任务。
- 该承诺以"历史任务丢失风险不大"的业务确认为前提；若未来要求强持久，
  演进路径是任务层换 PostgreSQL（API 契约不变，仅 task_store 层替换）。

---

## 2. 总体架构

```
                        客户端
                          │  POST /v1/audio/transcriptions-asyn/submit
                          │  GET  /v1/audio/transcriptions-asyn/query?task_id=...
                          ▼
                 Nginx（可选：统一入口/TLS/轮询/限流）
                /                    |                    \
     ┌─────────────────┐  ┌─────────────────┐   ┌─────────────────┐
     │ nano-inst-0     │  │ nano-inst-1     │   │ nano-inst-N     │  ← 每卡一实例
     │ (GPU 0) :8002   │  │ (GPU 1) :8003   │   │ (GPU N) :800x   │    单卡则仅 inst-0
     │                 │  │                 │   │                 │
     │ FastAPI(asyncio)│  │   同构           │   │   同构           │
     │  ├ submit/query │  │                 │   │                 │
     │  ├ /live /ready │  │                 │   │                 │
     │  └ /health      │  │                 │   │                 │
     │                 │  │                 │   │                 │
     │ worker 线程 ×2  │  │                 │   │                 │
     │  └ XREADGROUP → │  │                 │   │                 │
     │    下载 → nano_ │  │                 │   │                 │
     │    runtime →    │  │                 │   │                 │
     │    HSET → XACK  │  │                 │   │                 │
     │ reaper 线程 ×1  │  │                 │   │                 │
     │  └ XPENDING/    │  │                 │   │                 │
     │    XCLAIM 回收  │  │                 │   │                 │
     └────────┬────────┘  └────────┬────────┘   └────────┬────────┘
              └────────────────────┼────────────────────┘
                                   ▼
              ┌────────────────────────────────────────┐
              │ Redis 5.0.0 standalone（AOF everysec 持久化卷）│
              │  ├ task:{uuid} Hash   任务状态+结果+TTL │
              │  └ asr:tasks Stream   消费者组 nano-workers │
              └────────────────────────────────────────┘

  每实例本地：models/（模型卷，可共享只读）+ uploads/asr（宿主 uploads/shared，多实例共享卷 ★）
```

要点：

- **实例 = uvicorn 单进程 + N 个 worker 线程 + 1 个 reaper 线程**。
  不用 `uvicorn --workers`（会复制 N 份引擎）；实例数 = GPU 数。
- **单卡不要开多实例**：每进程独立加载权重 + 独立 KV cache，
  `gpu_memory_utilization` 被迫对半砍，batch 容量反而下降（v1.0 §7.3 结论保留）。
  单卡提并发走实例内多 worker 线程：任务 A 在 GPU 解码时任务 B 在下载/VAD（CPU），
  vLLM 连续批处理自然合并两任务的段。
  注意：vLLM 离线用法 `LLM.generate()` 非线程安全，不能被多个线程同时调用，
  因此 LLM 解码必须走在线用法 `AsyncLLM`（每个请求带独立编号）。
- **Redis 是唯一事实源**：任务状态、结果、队列、租约全在 Redis；
  实例本地无持久状态，实例可随时增删。文件生命周期分两类：`file_url` 下载文件
  落盘在领取它的实例、用完即删；`file` 直传文件由接口落盘、随任务登记，须放在
  **多实例共享卷**（任务可被任意实例领取），仅在任务终态后删除（重试复用，见 §4.6）。
- **VAD 在 CPU**：与官方流式服务实践一致，避免与 GPU 推理抢资源；
  FSMN-VAD 模型可从老服务模型目录直接复制。
- **NanoAsyncEngine.generate() 不跑 VAD**：切段必须由 runtime 层显式完成，
  借鉴官方 `serve_vllm.py` 的 `process_audio()` 管线。

---

## 3. 目录结构

以老服务为模板，改动点标注 ★：

```
asr-service-nano/
├── app/
│   ├── api/v1/endpoints/asr.py      # 重写任务读写为 redis 调用；model 默认 "fun-asr-nano"；
│   │                                #   新增 /live /ready、429 积压保护 ★
│   ├── core/
│   │   ├── config.py                # 重写配置项（见 §5）★
│   │   ├── security.py              # 原样复用
│   │   └── logging.py               # 原样复用
│   ├── schemas/asr.py               # SegmentItem.speaker 改 Optional；HealthResponse
│   │                                #   增 timestamp_available / speaker_available ★
│   ├── services/
│   │   ├── file_utils.py            # 复用 + 加固：大小上限/私网地址黑名单/重定向限制 ★
│   │   ├── task_store.py            # 新写：Redis 任务层（Lua submit、状态迁移、
│   │   │                            #   query 映射、TTL、回收），见 §4.5 ★
│   │   ├── speaker_diarization.py   # 新写：标点切句 + 说话人归属（纯逻辑）、CAM++ 懒加载
│   │   │                            #   与安全聚类（引擎层懒 import）★
│   │   └── nano_runtime.py          # 新写，替换 funasr_runtime.py（与 v1.0 相同）★
│   ├── workers/asr_worker.py        # 重写执行骨架：XREADGROUP 领取 + 线程池并发 +
│   │                                #   reaper；删 DB 轮询/_run_async ★
│   └── main.py                      # lifespan 改为：建消费者组 → 起 worker/reaper →
│                                    #   优雅停机 drain ★
├── docs/
│   ├── architecture-design.md       # 本文档
│   └── api-design.md                # 接口契约（待同步 v2.0 增补）
├── scripts/
│   └── download_models.py           # 下载 Nano(ModelScope) + fsmn-vad + CAM++（--skip-spk 可跳过）★
├── tests/
│   ├── conftest.py                  # fakeredis fixture + GPU 探测自动 skip（无 CUDA 环境
│   │                                #   gpu 标记测试显示 skipped，不阻塞）★
│   ├── test_task_store.py           # Lua 原子性/TTL/重试分类/回收/积压 429 ★
│   ├── test_nano_runtime.py         # 归一化/偏移回加/热词清洗单测（mock 引擎）★
│   ├── test_smoke_api.py            # 契约测试（httpx + TestClient + fakeredis）★
│   ├── test_multi_instance.py       # 竞争领取/崩溃回收/续租/Redis 重启：
│   │                                #   真实 Redis + mock runtime，开发机（Mac）可跑 ★
│   └── test_smoke_fullchain.py      # 仅真实引擎链路，@pytest.mark.gpu，目标机跑 ★
├── wheels/                          # 离线 wheel 清单重做（删 sqlalchemy/aiosqlite，加 redis）★
├── models/                          # 本地模型目录（gitignore）
├── uploads/shared/                      # 宿主目录，挂载为各实例的 /app/uploads/asr ★
├── Dockerfile.gpu                   # 基于老服务模板改造（见 §7）★
├── docker-compose.gpu.yml           # 服务实例 ×N + redis + （可选）nginx ★
├── pyproject.toml / uv.lock         # 全新依赖锁定 ★
├── Makefile                         # lock/test/run 复用；新增 test-gpu（pytest -m gpu）★
├── .env.example
├── pytest.ini                       # 复用；注册 gpu marker ★
└── ruff.toml                        # 原样复用
```

**删除不移植**：`db/` 全部、`models/asr_task.py`（ORM 模型）、
`funasr_runtime.py` 全部内容（monkeypatch、SeACo 热词截断、接缝修复、ct-punc；
cam++ 不移植老补丁 `test_spk_cluster_patch.py`，改为在 `speaker_diarization.py` 内
以标签清洗复刻）、
`Dockerfile.cpu`、`test_postprocess.py`、`test_spk_cluster_patch.py`。

---

## 4. 模块设计

### 4.1 nano_runtime.py（核心引擎模块，与 v1.0 一致）

对外暴露与老服务同签名的函数，与任务层选型正交：

```python
def transcribe_local(file_path: str, hotword: str | None = None,
                     language: str | None = None) -> dict:
    """返回 {key, text, timestamp, sentence_info}，时间单位毫秒（与老服务一致）。"""

def get_status() -> dict:
    """{available, model, device, hotword_supported: True, timestamp_available}"""
```

内部流水线（五阶段）：

1. **加载与重采样**：统一转 16kHz mono 波形；沿用 ffmpeg 兜底非 wav 格式。
2. **VAD 切段**：独立 `funasr.AutoModel(model=fsmn-vad, device="cpu")`，
   `dynamic_silence=True` + `silence_schedule`（起点沿用官方 DEFAULT：
   5s→2000ms … 60s→200ms），单段上限 60s（超长段按静音兜底硬切）。
   产出 `[(start_ms, end_ms, waveform), ...]`。
   短音频（≤60s 且 VAD 单段）直通，不付切段开销。
3. **批量推理**：`NanoAsyncEngine.generate(段波形列表, ...)`（调用时限为 `max(120, 段数 × ENGINE_TIMEOUT_PER_SEGMENT_SEC)` 秒），解码参数守死：

   ```python
   common = dict(
       language=language or "auto",     # 请求 language 映射：zh→中文, en→English, ja→日文
       temperature=0.0,
       repetition_penalty=1.0,          # EmbedsPrompt 下必须中性值，否则 CUDA assert
       max_new_tokens=...,              # 按段长动态：段秒数 × 8 字/秒 上限，封顶 512
   )
   ```

   热词：`hotwords=清洗后的词列表`（见 4.2）。
4. **时间戳**：CTC forced alignment 输出字级毫秒时间戳，
   **逐段回加 VAD 段偏移**得到全文件绝对时间。
   若 checkpoint CTC 路径被禁用（FunASR 记 warning），降级为段级时间戳
   （start/end 取 VAD 区间），字级 `timestamp` 返回空列表，不伪造。
5. **归一化**：拼装与老服务同构的 dict：

   ```python
   {
     "key": 文件名去扩展,
     "text": 各段文本拼接（保留模型输出标点/空格，不做接缝修复）,
     "timestamp": [[start_ms, end_ms], ...],   # 字级；降级时为空
     "sentence_info": [
       {"text": 段文本, "start": 段start_ms, "end": 段end_ms,
        "timestamp": 段内字级时间戳, "spk": 0},
       ...
     ],
   }
   ```

初始化与并发安全：

- 模块级单例懒加载，首个 worker 线程调用时初始化；`/ready` 触发同一入口。
  冷启动含模型加载 + KV cache 分配 + CUDA Graph 预热，
  Docker HEALTHCHECK `start-period` 放宽（见 §7）。
- `NanoAsyncEngine(model_dir=本地目录, gpu_memory_utilization=0.8, tensor_parallel_size=1)`；
  首次运行自动 `prepare_vllm_model_dir()` 抽取 LLM 权重到 `Qwen3-0.6B-vllm/`，
  **离线交付在构建/预热阶段完成该抽取**。
- **多 worker 线程并发调用 `generate()`**：LLM 解码走 vLLM 在线引擎 `AsyncLLM`，每个请求带独立编号、结果按编号返回，引擎内部调度连续批处理；
  runtime 层保证每次请求独立 VAD 分段与 results，无请求级共享可变状态。
  引擎初始化用锁保护（双检锁），避免并发首请求重复加载。
- 加载失败置 `_available=False`，`/ready` 如实反映，任务走重试/失败路径。

### 4.2 热词机制（与 v1.0 一致）

- **保留**老服务 `_normalize_hotword` 清洗框架：多分隔符切分、去重保序、
  URL 形态丢弃（防 SSRF）、`HOTWORD_ENABLED` 总开关、`DEFAULT_HOTWORDS` 兜底。
- Nano 热词走 LLM prompt（`hotwords: list[str]`），非 SeACo 偏置编码器；
  上限保守沿用 `MAX_HOTWORD_WORDS=100`、`MAX_HOTWORD_CHARS=2000`，压测后调整。
- `_hotword_supported()` 恒 True。

### 4.3 输出契约（对下游的可见差异）

接口路径、submit 参数、TaskResult 结构不变。字段语义差异：

| 字段                   | 老服务            | nano 服务                      | 处理                                                  |
| ---------------------- | ----------------- | ------------------------------ | ----------------------------------------------------- |
| `segments[].speaker`   | "Speaker 1/2/..." | 默认 null；`enable_speaker=true` 时 "Speaker 1/2/..." | 按需开启 CAM++，开启时强制 VAD + 句级切分；`SPK_ENABLED=false` 时 400 |
| `segments[].start/end` | 句级（punc 切句） | 默认 VAD 段级（≤60s）；开启说话人时 LLM 标点切句 | 语义不变粒度默认变粗，文档声明             |
| 字级时间戳             | Paraformer 原生   | CTC 对齐；不可用降级段级       | API 层不暴露字级（与老服务一致），落结果 JSON 留存    |
| `language` 回显        | 透传请求值        | 透传请求值（内部映射 zh→中文） | 不变                                                  |
| `duration`             | Σ段时长           | Σ段时长                        | 不变                                                  |

v2.0 新增契约语义（api-design.md 需同步）：

- **结果保留期**：completed/failed 任务 TTL 默认 7 天，过期后 query 返回 404
  （与"任务不存在"同响应，下游不应假设结果永久可查）。
- **积压保护**：待处理队列深度超过 `MAX_PENDING_TASKS` 时 submit 返回 429。
- submit 的 `model` 字段：默认/仅接受 `"fun-asr-nano"`，其它值 400 提示路由错误。

### 4.4 API 层（endpoints/asr.py）

- submit/query 改为原生 async redis 调用（`redis.asyncio`），无 DB session。
- submit：校验 model → 调 `task_store.submit()`（Lua 原子：积压检查 + HSET + XADD）
  → 返回 task_id。429/400/401/422/500 语义见 api-design.md。
- query：`HGETALL task:{id}` → 映射 TaskResult（completed 解析 result JSON；
  failed 带 error；pending/processing 仅前两字段）。key 不存在 → 404。
- 探活拆分：
  - `GET /live`：进程存活即 200，不触碰引擎与 Redis（编排 liveness）；
  - `GET /ready`：引擎加载完成且 Redis PING 通才 200（编排 readiness / Nginx 摘流）；
  - `GET /health`：保留 v1.0 语义（触发懒加载，返回引擎状态详情），兼容既有探活。

### 4.5 task_store.py（新模块：Redis 任务层）

**数据结构**：

| Key           | 类型   | 内容                                                                                                                                                                  |
| ------------- | ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `task:{uuid}` | Hash   | status / file_url / model / response_format / language / hotword / retry_count / max_retries / worker_id / file_path / result(JSON) / error / created_at / updated_at |
| `asr:tasks`   | Stream | 消息体 `task_id=<uuid>`；消费者组 `nano-workers`，消费者名 = INSTANCE_ID                                                                                              |

`file_path` 语义：直传场景由 submit 在落盘后与任务在同一 Lua 脚本内写入（文件名即 `task_id`，
杜绝"文件已写、任务未登记"的竞态），worker 领取后直接复用；`file_url` 场景提交时为空，
worker 下载后回填到领取它的实例本地路径。两条路径的清理规则见 §4.6。

**核心操作**：

```python
def submit(fields: dict) -> str:
    """Lua 脚本原子执行：XLEN 积压检查(超限返回错误→API 429)
    → HSET task:{id} status=pending → XADD asr:tasks。
    HSET 与 XADD 同脚本，杜绝双写断裂。"""

def claim(instance_id: str) -> str | None:
    """XREADGROUP COUNT 1 BLOCK 5000 → HSET status=processing, worker_id。"""

def complete(task_id: str, result: dict) -> None:
    """HSET status=completed, result=JSON → EXPIRE TASK_TTL_SEC → XACK。"""

def fail_or_retry(task_id: str, error: str, retryable: bool) -> None:
    """retryable 且 retry_count < max_retries：
         HINCRBY retry_count → HSET pending → XADD 重入队 → XACK 旧消息
       否则：HSET status=failed, error → EXPIRE → XACK。"""

def reap(idle_sec: int) -> int:
    """XPENDING 扩展形式(- + count) → 客户端过滤 idle > idle_sec → XCLAIM 给本实例
    → 按 fail_or_retry 语义重置 pending 重新入队（计一次 retry）。
    XCLAIM 原子，多实例并发 reap 安全。顺带 XTRIM MAXLEN ~ 控制 Stream 长度。"""

def get(task_id: str) -> dict | None:
    """HGETALL，供 query 映射。"""
```

**守护规则**：

1. **XADD 一律在状态写入之后、同一 Lua/事务内**（submit 与 retry 路径均是），
   顺序反了会出现"队列里有、Hash 里没有"的幽灵任务。
2. **TTL 只设终态**（completed/failed）；pending/processing 永不过期，
   防在途任务被 Redis 蒸发。
3. **毒任务熔断**：reap 回收计入 retry_count，耗尽即 failed——
   反复弄崩 worker 的音频不会在实例间无限击鼓传花。
4. **重试分类**（file_utils/runtime 抛类型化异常）：
   - 可重试：下载超时、连接错误、5xx、引擎瞬时异常（OOM 等）；
   - 不可重试：下载 4xx、音频解码失败、不支持的格式、直传文件在本实例缺失
     （`LocalFileMissing`：上传卷未共享或被外部清理，重试同样找不到）→ 直接 failed，不烧重试。
5. Redis 整体丢失（卷损坏）= 任务历史丢失，服务空载自愈接新任务（§1.5 承诺），
   不做跨存储对账——单一事实源没有对账对象。

**Redis 5.0.0 兼容约束（命令白名单，standalone）**：

| 用途        | 选用（5.0 可用）                                                       | 禁用（高版本才引入）            |
| ----------- | ---------------------------------------------------------------------- | ------------------------------- |
| 领取        | `XREADGROUP ... BLOCK`                                                 | —                               |
| 回收        | `XPENDING key group - + count` 扩展形式 + `XCLAIM`（含 `JUSTID` 续租） | `XAUTOCLAIM`（6.2）             |
| idle 过滤   | XPENDING 返回逐条 idle，**客户端过滤**                                 | `XPENDING ... IDLE` 参数（6.2） |
| 入队        | `XADD`（可选 `MAXLEN ~` 近似裁剪）                                     | `XADD ... NOMKSTREAM`（6.2）    |
| 建组        | `XGROUP CREATE ... MKSTREAM`（幂等，BUSYGROUP 忽略）                   | —                               |
| 原子 submit | `EVAL` Lua（XLEN + HSET + XADD 同脚本）                                | Functions（7.0）                |
| 长度控制    | reaper 顺带 `XTRIM MAXLEN ~`（XACK 不删除消息，5.0 即如此）            | —                               |

- 连接协议走 RESP2（redis-py 默认），不发 `HELLO 3`；不使用 keyspace 通知、
  ACL、多 DB 事务等 5.0 之外或 standalone 不适用的特性；
- **兼容性验证**：fakeredis 实现的是较新命令集，暴露不了 5.0 兼容问题——
  `test_multi_instance.py` 必须用真实 `redis:5.0` 容器跑（见 §9.1）。

### 4.6 worker 执行骨架（asr_worker.py 重写）

```
启动（main.py lifespan）：
  1. XGROUP CREATE asr:tasks nano-workers $ MKSTREAM（已存在则忽略）
  2. 起 MAX_CONCURRENT_TASKS 个 worker 线程（daemon）
  3. 起 1 个 reaper 线程（每 REAP_INTERVAL_SEC 扫一次 XPENDING/XCLAIM）

worker 线程循环：
  task_id = claim(INSTANCE_ID)          # BLOCK 5s，即到即领，无轮询延迟
  → 取音频（二选一）：
      Hash.file_path 非空且本实例可见 → 直接复用（直传文件，跳过下载）
      否则 download_file(file_url)     # 加固版，见 §4.7，回填 file_path
      两者都不成立 → LocalFileMissing，不可重试
  → transcribe_local(path, hotword, language, enable_speaker)
  → 组装 segments（speaker 默认 None；开启时 "Speaker N"，毫秒→秒，与老服务同构）
  → complete(task_id, result)
  异常 → fail_or_retry(task_id, str(e), retryable=分类结果)
  finally → 清理：下载文件立即 remove_file；直传文件仅在任务已终态
           （completed/failed）时删除，pending（待重试）保留供下次领取复用；
           终态查询异常则保留并记 warning

接口侧 submit（直传分支）：先生成 task_id → save_upload 流式落盘
  `{UPLOAD_DIR}/{task_id}{ext}`（超过 MAX_UPLOAD_MB 删半截文件、413）
  → submit_async(fields 含 file_path, task_id) 同一 Lua 原子登记；
  登记 429/503/500 时删除已落盘文件，不留孤儿。

优雅停机（SIGTERM / lifespan shutdown）：
  1. 置停止标志，worker 不再 claim（BLOCK 到期自然退出）
  2. 等待在途任务完成，上限 DRAIN_TIMEOUT_SEC（默认 120s）
  3. 超时未完成的任务不 XACK → 其它实例 reaper 按 IDLE 阈值回收重跑
```

与老服务骨架的差异：删 `_run_async`/DB 轮询/信号量/`_reset_interrupted_tasks`
（其职责由 Streams PEL + reaper 原生承担）；保留下载→推理→组装→清理的工序
与重试/失败语义。

### 4.7 file_utils.py 加固（老服务裸 requests.get 的补课）

- 下载字节上限 `MAX_DOWNLOAD_MB`（默认 2048），流式写入时计数超限即断；
- Content-Length 预检（声明超限直接拒绝）；
- SSRF 防护：解析目标 host，拒绝环回/私网/链路本地地址（内网音源场景用
  `DOWNLOAD_ALLOW_HOSTS` 白名单显式放行）；重定向 ≤3 次且每跳重查；
- 超时沿用 `DOWNLOAD_TIMEOUT_SEC=30`（连接+读分别设置）；
- 异常类型化：`DownloadTimeout/DownloadHTTPError/DownloadTooLarge/SSRFBlocked`，
  供 §4.5 重试分类。
- 直传落盘 `save_upload()` ★：submit 的 `file` 字段不经过下载与 SSRF 校验，直接
  流式写入 `UPLOAD_DIR`（1MB 分块，累计超 `MAX_UPLOAD_MB` 即删文件抛 `UploadTooLarge`，
  接口映射 413）；文件名固定为 `{task_id}{ext}`，扩展名仅接受 `^\.[a-z0-9]{1,8}$`
  否则回退 `.wav`（防路径穿越）。

---

## 5. 配置设计（core/config.py）

```python
class Settings(BaseSettings):
    PROJECT_NAME: str = "ASR-Service-Nano"
    PORT: int = 8002                          # 实例 0；实例 n 用 8002+n
    ASR_API_KEY: str = ...                    # 独立密钥，多实例共享同一值
    UPLOAD_DIR: str = "./uploads/asr"         # 须挂载为多实例共享卷（直传文件随任务被任意实例领取）★
    MAX_UPLOAD_MB: int = 500                   # submit 直传 file 的大小上限，超出 413 ★

    # ===== Redis 任务层（v2.0 替代 DATABASE_URI；服务端基线 5.0.0 standalone）=====
    REDIS_URL: str = "redis://localhost:6379/0"   # 单实例直连，可指向内网既有 Redis 5.0.0
    TASK_TTL_SEC: int = 7 * 86400             # 终态任务保留期（过期 query 404）
    STREAM_KEY: str = "asr:tasks"
    CONSUMER_GROUP: str = "nano-workers"
    INSTANCE_ID: str = ""                     # 缺省 hostname-pid；消费者名/worker_id
    CLAIM_IDLE_SEC: int = 90                  # XCLAIM 回收阈值（> 最长单任务耗时无要求，
                                              #   处理中由 worker 定期 HSET updated_at 续租）
    REAP_INTERVAL_SEC: int = 30
    MAX_PENDING_TASKS: int = 1000             # 积压保护，submit 超限 429
    DRAIN_TIMEOUT_SEC: int = 120              # 优雅停机等待在途任务上限

    # ===== Nano 引擎 =====
    NANO_MODEL: str = "FunAudioLLM/Fun-ASR-Nano-2512"
    NANO_MODEL_REVISION: str = ""             # 固定 revision，离线部署必填
    FUNASR_VAD_MODEL: str = "fsmn-vad"
    MODELS_DIR: str = "./models"
    NANO_DEVICE: str = "cuda:0"               # 实例内固定 0 号可见卡，
                                              #   跨实例用 CUDA_VISIBLE_DEVICES 分卡
    VAD_DEVICE: str = "cpu"
    GPU_MEMORY_UTILIZATION: float = 0.8       # 独占整卡；单卡混部禁止（§2）
    TENSOR_PARALLEL_SIZE: int = 1
    MAX_MODEL_LEN: int = 4096
    MAX_NEW_TOKENS_CAP: int = 512
    MAX_SEGMENT_SEC: int = 60
    TIMESTAMP_ENABLED: bool = True

    # ===== 任务/热词/下载 =====
    MAX_CONCURRENT_TASKS: int = 2             # 每实例 worker 线程数；单卡建议 2~4 压测定
    MAX_RETRIES: int = 2
    HOTWORD_ENABLED: bool = True
    DEFAULT_HOTWORDS: str = ""
    MAX_HOTWORD_WORDS: int = 100
    MAX_HOTWORD_CHARS: int = 2000
    DOWNLOAD_TIMEOUT_SEC: int = 30
    MAX_DOWNLOAD_MB: int = 2048
    DOWNLOAD_ALLOW_HOSTS: str = ""            # SSRF 白名单（逗号分隔），内网音源必填
```

删除项（相对 v1.0）：`DATABASE_URI`、`POLL_INTERVAL_SEC`（Streams BLOCK 替代轮询）；
删除项（相对老服务）：`FUNASR_MODEL/VAD/PUNC/SPK` 四件套及 revision、`FUNASR_DEVICE`。

**续租说明**：`CLAIM_IDLE_SEC=90` 小于长任务耗时，因此 worker 处理期间每 30s
`HSET updated_at` 并向 Stream 该消息发 `XCLAIM ... JUSTID`（刷新 idle），
防止在途任务被其它实例误回收。这是 Streams 租约模型的标准做法。

---

## 6. 依赖与环境锁定

**独立环境，绝不复用/升级老服务锁文件。** 官方验证起点：

| 组件         | 版本/来源                                                     | 说明                                                                                                                  |
| ------------ | ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------             |
| Python       | 3.12                                                          | 官方拆分引擎验证环境（老服务是 3.10，不沿用）                                                                         |
| vllm         | ==0.13.0                                                      | FunASR 要求 numpy<2，vllm 0.14+ 要求 numpy>=2，故固定 0.13.0；实际 torch==2.9.0；GPU wheel 按目标机驱动核对 CUDA 构建 |
| FunASR       | 源码 commit `e42443f55971d0c804dcf2973fdd2e6e09bd5611`        | `pip install -e .` 或打包 wheel 进离线清单                                                                            |
| 附加         | safetensors, tiktoken, websockets, regex                      | 官方拆分引擎安装清单                                                                                                  |
| 服务框架     | fastapi / uvicorn / pydantic v2 / requests / python-multipart | 版本随新锁文件解析                                                                                                    |
| 任务层       | **redis>=5（redis-py，含 asyncio 与 Lua 支持）**              | 替代 sqlalchemy[asyncio] + aiosqlite；**服务端兼容基线 Redis 5.0.0 standalone**，RESP2，命令白名单见 §4.5             |
| Redis 服务端 | **5.0.0（standalone）**                                       | 内网既有版本形态；自建容器用 redis:5.0 镜像，AOF everysec                                                             |
| 测试         | fakeredis                                                     | 单测内存模拟 Redis（含 Streams/Lua），CI 无外部依赖                                                                   |
| 可观测       | prometheus-client                                             | /metrics：队列深度/任务时延/重试率（M4）                                                                              |

锁定流程沿用老服务 `make lock`（uv + 阿里 PyPI 镜像）：
`pyproject.toml` 声明 → `uv.lock` 冻结 → `pip freeze` 存档 `environment.txt`
（记录 GPU/驱动/Python/FunASR commit/模型 revision/Redis 版本）→ `python -m pip check`。

**验收纪律**（官方文档强调）：pip check 只查声明依赖，不证明 CUDA/音频算子可用；
必须跑单请求 → 真实长音频 → 目标并发三级验收。禁止在已验证环境单独升级
torch/torchaudio；升级即新建环境重新验收。

---

## 7. 部署设计

### 7.1 容器拓扑（docker-compose.gpu.yml）

```yaml
services:
  redis:
    image: redis:5.0-alpine          # 与服务端基线 5.0.0 一致；离线交付 docker save/load
                                     # 内网已有 Redis 5.0.0 standalone 时可不部署此容器，
                                     # 各实例 REDIS_URL 直接指向既有实例（独立 db 编号隔离）
    command: redis-server --appendonly yes --appendfsync everysec
    volumes: [redis-data:/data]
    restart: always
  nano-0:
    build: {dockerfile: Dockerfile.gpu}
    environment:
      CUDA_VISIBLE_DEVICES: "0"
      PORT: "8002"
      INSTANCE_ID: nano-0
      REDIS_URL: redis://redis:6379/0
      MAX_UPLOAD_MB: "500"          # 直传上限 MB，超出 413 ★
    volumes:
      - ./models:/app/models:ro      # 模型卷可多实例共享只读
      - ./uploads/shared:/app/uploads/asr   # 上传卷多实例共享：直传文件须对领取者可见 ★
    depends_on: [redis]
    restart: always
    # deploy.resources.reservations.devices: gpu 0
  nano-1:                            # 有第二张卡才启用，同构，CUDA_VISIBLE_DEVICES=1, PORT=8003
                                     # volumes 与 nano-0 同一宿主目录 uploads/shared ★
    ...
  # nginx（可选）：统一入口 8000 → 轮询 nano-0/1，TLS/限流在此层
```

- **Redis 必须先于服务实例就绪**；实例启动时 `XGROUP CREATE` 幂等建组。
- 单卡机器：只起 `nano-0`，`MAX_CONCURRENT_TASKS=2~4` 压测定值。
- 多实例共享模型卷只读挂载；`Qwen3-0.6B-vllm/` 预热产物在构建期生成进镜像
  或预热进模型卷（多实例同时首启会竞争写该目录，**必须预热，禁止生产首启抽取**）。

### 7.2 Dockerfile.gpu（仅 GPU，无 CPU 镜像）

基于老服务模板改造：

- 基础镜像 `python:3.12-slim-bookworm`（vLLM 0.13.0 manylinux 轮子要求较新 glibc）；
- CUDA runtime 依赖以 vLLM wheel 实际要求为准，优先 pip wheel 自带 CUDA 库；
- ffmpeg 保留（音频格式兜底）；
- `uv sync --frozen --no-dev`；FunASR 源码 commit 打包 wheel 与其它离线 wheel 一并安装；
- 端口 8002；HEALTHCHECK 指向 `/live`，`start-period=300s`；
  readiness 由编排/Nginx 查 `/ready`；
- 构建阶段执行模型预热脚本：`prepare_vllm_model_dir()` 权重抽取 + 单条示例音频推理。

### 7.3 模型交付（关键约束，不变）

- **必须用 ModelScope checkpoint**（`hub="ms"` 布局）。HF 版 `model.pt` 的
  CTC 权重不完整，FunASR 会禁用时间戳路径（上游修复跟踪 FunASR #3496）。
- `scripts/download_models.py`：ModelScope snapshot 下载
  `FunAudioLLM/Fun-ASR-Nano-2512`（固定 revision）+ `fsmn-vad`
  + CAM++ `speech_campplus_sv_zh-cn_16k-common`（`--skip-spk` 跳过，`SPK_ENABLED=false`
  部署可不下载）；支持 `--local-dir` 离线拷贝模式。
- `Qwen3-0.6B/` 子目录只是 LLM 配置 + tokenizer，不可单独作为 model 路径；
  `Qwen3-0.6B-vllm/` 由预热生成（§7.1）。

### 7.4 与老服务并存

|          | 老服务 align                         | 新服务 nano                               |
| -------- | ------------------------------------ | ----------------------------------------- |
| 端口     | 8001                                 | 8002 起（每实例 +1），可选 Nginx 统一入口 |
| 状态存储 | asr_service.db（SQLite）             | Redis db0（老服务不碰）                   |
| 设备     | CPU 可跑 / GPU                       | GPU 必须                                  |
| 场景路由 | 精确句级时间戳、CPU 部署、已验证的说话人分离 | 方言/口音/抗噪/垂直术语、高吞吐批量（说话人分离按需开启） |
| compose  | docker-compose.gpu.yml               | 独立文件，可同机共存                      |

老服务若同机占卡，nano 实例按 `CUDA_VISIBLE_DEVICES` 分卡；
**不推荐**生产单卡混部两个引擎服务。

---

## 8. 关键风险与守护清单

### 8.1 引擎侧（v1.0 保留）

| #   | 风险                                                            | 守护措施                                                                                  |
| --- | --------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| 1   | EmbedsPrompt + repetition_penalty≠1.0 → CUDA device-side assert | 解码参数 runtime 集中常量，API 层禁止透传覆盖                                             |
| 2   | vLLM FP16 decoder 退化重复输出                                  | 依赖 FunASR 自动 BF16 decoder；不支持 BF16 的硬件 dtype=fp32 重新验收                     |
| 3   | prompt embeds dtype 不匹配 → 连续标点/乱码                      | 走 FunASR 封装入口（内部已 `.float()`），不自行拼 EmbedsPrompt                            |
| 4   | 同音频第二次请求开始重复                                        | 每次请求独立 VAD 分段与 results；多 worker 并发下无共享可变状态；官方最小复现脚本纳入测试 |
| 5   | HF checkpoint CTC 权重缺失 → 时间戳静默禁用                     | 锁定 ModelScope 来源；启动日志检查 CTC warning，/health 暴露 timestamp_available          |
| 6   | 长音频 OOM / 超 max_model_len                                   | VAD 段 ≤60s 硬上限 + max_new_tokens 按段长封顶 + 下载大小上限                             |
| 7   | 冷启动慢导致编排误杀                                            | /live 与 /ready 拆分；HEALTHCHECK start-period 放宽；构建期预热                           |
| 8   | 社区转换 checkpoint 混入                                        | 只用官方 ModelScope 仓库；下载脚本校验目录布局                                            |
| 9   | 热词超量稀释 prompt                                             | 沿用清洗/截断框架，上限压测后调整                                                         |
| 10  | 段边界重复字                                                    | 首版不做接缝修复；老服务重叠去重函数作可选后处理                                          |

### 8.2 任务层（v2.0 新增）

| #   | 风险                                                                           | 守护措施                                                                                    |
| --- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| 11  | Redis 崩溃丢最后 1s 写入                                                       | AOF everysec 强制开启（compose command 固化）；持久性承诺写入运维文档（§1.5）               |
| 12  | Redis 单点故障 → submit/query 全 503                                           | restart: always + AOF 自动恢复；/ready 含 Redis PING，故障期 Nginx 摘流；同机约束下不做哨兵 |
| 13  | HSET/XADD 双写断裂 → 幽灵任务/卡死任务                                         | submit 与 retry 的写状态+入队均在同一 Lua 脚本内原子执行                                    |
| 14  | 在途长任务被 reaper 误回收 → 重复执行                                          | worker 每 30s XCLAIM JUSTID 续租；CLAIM_IDLE_SEC=90 远大于续租周期                          |
| 15  | 毒任务在实例间无限转移                                                         | 回收计入 retry_count，耗尽即 failed                                                         |
| 16  | 终态任务 TTL 过期 → 下游查不到结果                                             | 契约显式声明保留期（api-design.md）；TTL 可配；终态才设 TTL，在途永不过期                   |
| 17  | 队列无限积压                                                                   | Lua 内 XLEN 检查，超 MAX_PENDING_TASKS 返回 429                                             |
| 18  | 多实例同时首启竞争写 Qwen3-0.6B-vllm/                                          | 构建期/交付期预热固化，生产禁止首启抽取（§7.1）                                             |
| 19  | 下载 SSRF / 超大文件拖垮磁盘                                                   | 私网黑名单 + 白名单放行 + 字节上限 + 重定向限制（§4.7）                                     |
| 20  | 误用 6.2+/7.0 命令（XAUTOCLAIM、XPENDING IDLE、NOMKSTREAM 等）→ 5.0 服务端报错 | §4.5 命令白名单；test_multi_instance 用真实 redis:5.0 容器验证（fakeredis 暴露不了）        |

---

## 9. 测试与验收

### 9.1 执行矩阵（开发机 / CI / 目标机）

开发机为 macOS（无 CUDA，vLLM 无法启动），测试资产按执行地点分层：
**任务层与契约测试全部在开发机日常可跑；GPU 测试是交付验收脚本，
随仓库走、在目标机执行，开发机上自动 skip 不阻塞。**

| 测试文件                | 依赖                          | Mac 开发机               | CI（无 GPU）                | GPU 目标机        |
| ----------------------- | ----------------------------- | ------------------------ | --------------------------- | ----------------- |
| test_task_store.py      | fakeredis                     | ✅                        | ✅                           | ✅                 |
| test_nano_runtime.py    | mock 引擎                     | ✅                        | ✅                           | ✅                 |
| test_smoke_api.py       | TestClient + fakeredis        | ✅                        | ✅                           | ✅                 |
| test_multi_instance.py  | 真实 Redis 5.0 + mock runtime | ✅（docker 起 redis:5.0） | ✅（redis:5.0 service 容器） | ✅                 |
| test_smoke_fullchain.py | CUDA + vLLM + 真实模型        | ⏭️ 自动 skip              | ⏭️ 自动 skip                 | ✅ `make test-gpu` |

机制：

- `pytest.ini` 注册 `gpu` marker；`test_smoke_fullchain.py` 整文件
  `pytestmark = pytest.mark.gpu`；
- `conftest.py` 探测 `torch.cuda.is_available()`（ImportError 视为不可用），
  不可用时对 gpu 标记测试 `pytest.skip("CUDA not available")`；
- `make test`：全量收集，GPU 测试在开发机显示 skipped；
  `make test-gpu`：`pytest -m gpu`，目标机交付验收专用；
- 多实例测试**不需要 GPU**：mock 掉 `transcribe_local`（返回固定归一化 dict，
  可注入延时/异常模拟长任务与崩溃），验证对象是 Streams 任务层本身。

### 9.2 分层清单

1. **单测（fakeredis，无外部依赖）**：
   - task_store：Lua submit 原子性、积压 429、TTL 仅终态、重试分类、
     reap 回收计数、续租防误收；
   - nano_runtime：mock 引擎 → 归一化、VAD 偏移回加、热词清洗、language 映射、CTC 降级；
   - API 契约：httpx + TestClient + fakeredis，覆盖 api-design.md 契约测试清单。
2. **多实例任务层验收（真实 Redis 5.0 容器 + mock runtime，开发机可跑）**：
   兼作 **5.0 命令兼容性验收**（§4.5 白名单外的命令在此暴露）：
   - 竞争领取：批量提交 N 任务，断言无重复执行（结果 worker_id 唯一归属）；
   - 崩溃回收：kill 处理中的实例，断言任务在 CLAIM_IDLE_SEC 后被另一实例完成；
   - 续租：注入超过 CLAIM_IDLE_SEC 的长任务，断言不被误回收；
   - 优雅停机：SIGTERM 后在途任务完成或转移，无任务滞留 processing；
   - Redis 重启：AOF 恢复后 pending 任务继续被处理。
3. **GPU 冒烟（目标机，`make test-gpu`）**：官方 example 音频 →
   全链路 submit→worker→query，断言 text 非空、segments 时间单调、duration>0。
4. **回归对照（目标机）**：同一批真实业务音频（含方言/术语样本）双服务各跑一遍，
   人工评估 CER 与时间戳可用性；记录 docs/benchmark.md。
5. **稳定性（目标机）**：同音频连续 2 次请求输出一致；并发 worker 下交叉提交同样断言；
   长音频（>10min）切段数与内存有界。
6. **性能（目标机）**：冷启动/预热后单请求延迟、批量 RTFx、显存峰值、
   MAX_CONCURRENT_TASKS=1/2/4 吞吐曲线（定单卡最优并发数），附硬件与版本信息。

双实例功能验收在单卡开发/验证环境可跑（mock runtime 不占 GPU）；
**性能验收必须按 §2 拓扑**（每卡一实例），不得以单卡双引擎实例的数据外推。

---

## 10. 实施里程碑

| 阶段          | 内容                                                                                                   | 出口条件                                           |
| ------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------- |
| M1 骨架       | 复制老服务 → 删 db/ORM/Paraformer 专属模块 → task_store + worker 重写（fakeredis 单测）→ 配置/端口改名 | CI/开发机单测绿（runtime mock + fakeredis）        |
| M2 引擎接入   | 独立环境锁定（vllm 0.13.0 + FunASR commit）→ nano_runtime 五阶段 → GPU 冒烟                            | 目标机单文件全链路出 text+segments                 |
| M3 契约与容错 | 时间戳偏移/降级、热词列表、language 映射、重试分类、续租/回收、429/TTL、/live /ready                   | 开发机多实例任务层验收 + 目标机回归对照/稳定性通过 |
| M4 交付       | Dockerfile.gpu + compose（redis+实例×N+nginx）+ 离线 wheels/镜像 + 模型预热 + /metrics + 部署文档      | 内网离线一键起服务，ready 绿；单卡并发压测定值     |

---

## 附录 A：参考实现入口（官方源码）

- 拆分引擎 SDK：`funasr/auto/auto_model_vllm.py` → `AutoModelVLLM`（本服务不使用）
- 直接引擎：`funasr/models/fun_asr_nano/inference_vllm.py` → `FunASRNanoVLLM`（本服务的 `NanoAsyncEngine` 继承它，只替换构造过程）
- 离线服务管线（VAD+时间戳+SPK 参考）：`examples/industrial_data_pretraining/fun_asr_nano/serve_vllm.py` → `process_audio()`
- 动态 VAD 策略：`docs/vllm_guide_zh.md` §7（DEFAULT_SILENCE_SCHEDULE）
- 生产 API 稳定性清单：`docs/vllm_guide_zh.md` §4

## 附录 B：明确不做/缓做

- SPK 默认关闭：官方数据开启后 RTFx 102→46 且 Nano 上效果有限（#2944）。本期改为
  **按需开启**（`enable_speaker=true`，设计见 `superpowers/specs/2026-12-15-campp-speaker-diarization-design.md`）：
  默认路径零开销，开启时 CAM++ 与 vLLM 并发、结果非老服务等价；对说话人准确性要求高的业务仍留在老服务。
- 流式/partial 预览：本期离线文件转写不需要；未来如立项，评估 `serve_realtime_ws.py` 独立部署。
- 原生 vllm serve（路径 B）：待出现"纯文本 + OpenAI 协议直连 + 推理服务独立扩缩容"需求时再评估。
- 幂等提交（client_request_id）：上游超时重发会重复登记，缓做；
  实现路径为 submit Lua 内 `SET client_req:{id} task_id NX EX 86400` 去重。
- 跨机扩展 / Redis 哨兵 / PostgreSQL 任务层：同机约束解除或持久性要求升级时再评估，
  API 契约不变，替换面收敛在 task_store.py。