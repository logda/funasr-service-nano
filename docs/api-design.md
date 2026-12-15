# asr-service-nano 接口设计文档

> 版本：v1.0（2026-11）
> 配套文档：[architecture-design.md](./architecture-design.md)
> 契约基线：`asr-service-align`（老服务）的 submit/query 接口，本文档在其基础上
> 标注 nano 服务的差异点（★），未标注处即与老服务逐字段一致。

---

## 1. 接口总览

### 1.1 设计原则

1. **对外契约兼容**：路径、参数名、响应结构、状态机与老服务一致，
   下游只需改 Base URL + `model` 字段即可切换。
2. **异步任务模型**：submit 只登记任务立即返回 `task_id`；
   识别由后台 worker 执行，客户端轮询 query 获取结果。
3. **差异显式声明**：说话人分离默认关闭（`speaker=null`，`enable_speaker=true` 时按需开启）、
   段粒度默认为 VAD 段级（≤60s），见 §6 差异对照表。

### 1.2 端点清单

| 方法 | 路径 | 鉴权 | 说明 |
|---|---|---|---|
| GET | `/` | 无 | 服务信息（名称/版本/docs 入口） |
| GET | `/health` | 无 | 引擎健康检查（模型可用性） |
| POST | `/v1/audio/transcriptions-asyn/submit` | Bearer | 提交异步转写任务 |
| GET | `/v1/audio/transcriptions-asyn/query` | Bearer | 查询任务状态/结果 |

- Base URL：`http://<host>:8002`（老服务为 8001，两服务并存）。
- 路由无前缀（`API_V1_STR=""`，路径中的 `/v1` 是端点自身的一部分）。
- 交互式文档：`/docs`（Swagger UI）、`/openapi.json`。

### 1.3 本期不提供的接口（与架构 §1.4 对齐）

- 实时流式识别（WebSocket）
- OpenAI Whisper 兼容同步接口 `POST /v1/audio/transcriptions`
- 跨音频声纹注册 / 真实身份识别、预设说话人数（`oracle_num`）参数、实时流式说话人分离
  （单文件匿名 `Speaker N` 分离已按 `enable_speaker` 开启，见 §3.1）
- 任务取消 / 任务列表 / 结果回调（webhook）

---

## 2. 鉴权

与老服务 `core/security.py` 完全一致（原样复用）：

- submit / query 必须携带请求头：

  ```
  Authorization: Bearer <ASR_API_KEY>
  ```

- `ASR_API_KEY` 为 nano 服务**独立密钥**（`.env` 配置），与老服务密钥不通用。
- `/` 与 `/health`、`/live`、`/ready` 不鉴权（供负载均衡/容器编排探活）。

失败响应（HTTP 401，带 `WWW-Authenticate: Bearer` 头）：

| 场景 | detail |
|---|---|
| 缺失 Authorization 头 | FastAPI 422（Header 必填校验）★注意：头完全缺失时是 422 而非 401 |
| 头格式非 `Bearer ` 开头 | `Invalid authorization header. Expected 'Bearer <token>'.` |
| token 不匹配 | `Invalid API key` |

---

## 3. 提交任务

### 3.1 请求

```
POST /v1/audio/transcriptions-asyn/submit
Content-Type: multipart/form-data
Authorization: Bearer <ASR_API_KEY>
```

表单字段（`file_url` 路径 `application/x-www-form-urlencoded` 亦可；直传 `file` 必须
`multipart/form-data`）：

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `file_url` | string | 与 `file` 二选一 ★ | `""` | 音频文件下载 URL（http/https），worker 侧下载，超时 30s |
| `file` | binary ★ 新增 | 与 `file_url` 二选一 | — | 直接上传音频文件。服务端以 `{task_id}{ext}` 落盘，worker 直接读取，不经下载与 SSRF 校验。大小上限 `MAX_UPLOAD_MB`（默认 500MB，超出 413，见 §7.1） |
| `model` | string | 否 ★ | `"fun-asr-nano"` | 模型名。老服务此字段必填；nano 给默认值。仅接受 `"fun-asr-nano"`，其它值返回 400（见 §3.3） |
| `response_format` | string | 否 | `"json"` | `json \| verbose_json \| text`。与老服务一致：仅登记透传，当前所有格式均返回同一 JSON 结构 |
| `language` | string | 否 | `""` | 语言代码：`zh` / `en` / `ja` / `yue` / `ko` 等；空值 → 引擎 `auto` 自动检测。内部映射见 §3.4 |
| `hotword` | string | 否 | `""` | 热词串，空格/逗号等多分隔符切分；空值回退 `DEFAULT_HOTWORDS`。清洗规则见 §3.5 |
| `timestamp_granularities` | string[] | 否 | `[]` | 与老服务一致：仅登记，当前只支持段级输出；`word` 请求不会报错但不改变响应结构（字级时间戳在 runtime 内部产出，见 §6） |
| `enable_speaker` | bool ★ 新增 | 否 | `false` | 开启 CAM++ 说话人分离：`segments[].speaker` 输出 `"Speaker 1"`、`"Speaker 2"` …（按首次出现顺序编号），并按句末标点 + CTC 字级时间戳切为句级片段。服务端 `SPK_ENABLED=false` 时返回 400（见下表）。开启后单任务耗时与内存上升（声纹提取默认跑 CPU，与 GPU 解码并发） |

★ 与老服务的请求差异四处：`model` 变为可选且默认 `"fun-asr-nano"`；
`language` 新增内部映射（对调用方透明）；`file_url` 由必填改为与新增的 `file` 二选一
（老服务调用方只传 `file_url`，行为不变）；新增 `enable_speaker`（默认关闭，老调用方不受影响）。
其余字段名、类型、默认值不变。

`file_url` / `file` / `enable_speaker` 校验（★ 均先于落盘与任务登记，被拒绝的请求不产生任务记录、不留文件）：

| 情形 | HTTP | detail |
|---|---|---|
| 两者都未提供 | 400 | `Either file_url or file is required` |
| 两者同时提供 | 400 | `Provide only one of file_url or file` |
| `file` 超过 `MAX_UPLOAD_MB` | 413 | `Uploaded file exceeds MAX_UPLOAD_MB` |
| `enable_speaker=true` 且服务端 `SPK_ENABLED=false` | 400 | `Speaker diarization is disabled on this service (SPK_ENABLED=false).` |

直传文件扩展名取自上传文件名后缀并转小写；不符合 `^\.[a-z0-9]{1,8}$`
（含路径穿越字符、无后缀、超长后缀）时统一回退 `.wav`。音频格式仍由引擎侧
ffmpeg 兜底解码，服务端不做格式白名单。

### 3.2 成功响应（HTTP 200）

```json
{
  "task_id": "3f2b8c4e-9d1a-4f6b-8e2d-7c5a1b0f9e3d"
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `task_id` | string(uuid4) | 任务唯一标识，用于后续 query |

注意：200 仅表示**任务登记成功**，不代表 URL 可下载或音频可识别；
下载/识别失败在 query 的 `failed` 状态中体现。

### 3.3 model 校验（★ nano 新增行为）

防止下游把老服务任务误投到 nano：

- `model == "fun-asr-nano"` 或缺省 → 接受。
- 传入其它值（如老服务模型名 `funasr-standard`、SeACo 全名等）→ HTTP 400：

  ```json
  {
    "detail": "Unsupported model 'xxx'. This service only serves 'fun-asr-nano'; route Paraformer/diarization tasks to asr-service-align (port 8001)."
  }
  ```

校验发生在落库之前，被拒绝的请求不产生任务记录。

### 3.4 language 映射（★ 内部行为，对外透传不变）

| 请求值 | 引擎入参 | 说明 |
|---|---|---|
| `""`（缺省） | `auto` | 自动检测 |
| `zh` | `中文` | |
| `en` | `English` | |
| `ja` | `日文` | |
| `yue` | `粤语` | |
| `ko` | `韩文` | |
| 其它 | 原样透传 | 引擎不支持的值由引擎侧报错，走任务失败/重试路径 |

query 结果中的 `language` 字段**回显请求原值**（如 `zh`），与老服务一致，
不回显内部映射值。

### 3.5 热词规则

清洗框架沿用老服务 `_normalize_hotword`（架构 §4.2）：

1. 多分隔符切分：空格、中英文逗号、分号、换行等；
2. 去重保序；单词 strip；
3. URL 形态（`http://`、`https://` 开头）的词条丢弃（防 SSRF）；
4. `HOTWORD_ENABLED=false` 时忽略全部热词；
5. 请求热词为空时回退 `DEFAULT_HOTWORDS`（同样走清洗）；
6. 截断上限：`MAX_HOTWORD_WORDS=100` 个词、`MAX_HOTWORD_CHARS=2000` 字符，
   超出部分静默截断（不报错）。

★ 实现差异（对调用方透明）：清洗后以 `list[str]` 传入
`AutoModelVLLM.generate(hotwords=...)`（LLM prompt 偏置），
而非老服务的 SeACo 空格串偏置编码器。`/health` 的 `hotword_supported` 恒为 `true`。

### 3.6 curl 示例

```bash
curl -X POST "http://localhost:8002/v1/audio/transcriptions-asyn/submit" \
  -H "Authorization: Bearer $NANO_API_KEY" \
  -F "file_url=https://intranet.example.com/audio/meeting_001.wav" \
  -F "model=fun-asr-nano" \
  -F "language=zh" \
  -F "hotword=希壤,数智人,希壤元宇宙"
```

★ 直传录音文件（与 `file_url` 二选一，隔离环境/无内网音源时使用）：

```bash
curl -X POST "http://localhost:8002/v1/audio/transcriptions-asyn/submit" \
  -H "Authorization: Bearer $NANO_API_KEY" \
  -F "file=@/path/to/meeting_001.mp3" \
  -F "language=zh"

# 用返回的 task_id 轮询（§4.5），期望 task_status=completed 且 text 非空
```

★ 多人会议开启说话人分离（句级片段 + `"Speaker N"`）：

```bash
curl -X POST "http://localhost:8002/v1/audio/transcriptions-asyn/submit" \
  -H "Authorization: Bearer $NANO_API_KEY" \
  -F "file_url=https://intranet.example.com/audio/meeting_001.wav" \
  -F "language=zh" \
  -F "enable_speaker=true"

# 期望 segments[].speaker 为 "Speaker 1" / "Speaker 2" ...（未传该字段时恒为 null）
```

---

## 4. 查询任务

### 4.1 请求

```
GET /v1/audio/transcriptions-asyn/query?task_id=<uuid>
Authorization: Bearer <ASR_API_KEY>
```

| 参数 | 位置 | 类型 | 必填 | 说明 |
|---|---|---|---|---|
| `task_id` | query | string(uuid) | 是 | submit 返回的任务 ID |

### 4.2 任务状态机

与老服务一致（worker 骨架原样复用）：

```
pending ──worker 领取──▶ processing ──成功──▶ completed（终态）
   ▲                        │
   └────失败且未达重试上限────┘
                            │
              失败且 retry_count ≥ max_retries(2)
                            ▼
                         failed（终态）
```

- 服务重启时遗留的 `processing` 任务：未达重试上限 → 重置 `pending`；
  已达上限 → 置 `failed`（error=`Interrupted by service restart; retry limit exhausted`）。
- 并发：`MAX_CONCURRENT_TASKS=1`，其余任务排队（对外仍显示 `pending`）。
- 轮询建议：间隔 ≥2s（与 `POLL_INTERVAL_SEC` 对齐）；长音频（>10min）
  按 GPU 批量 RTFx 预估等待时间，无服务端超时上限承诺。

### 4.3 响应结构（TaskResult）

所有状态共用同一 schema，未完成时仅前两个字段有值：

| 字段 | 类型 | 出现条件 | 说明 |
|---|---|---|---|
| `task_id` | string | 总是 | 任务 ID |
| `task_status` | string | 总是 | `pending \| processing \| completed \| failed` |
| `text` | string \| null | completed | 全文文本（各段拼接，保留模型直出标点/空格，不做接缝修复） |
| `language` | string \| null | completed | 回显请求值（§3.4） |
| `duration` | float \| null | completed | Σ各段时长（秒），非文件物理时长 |
| `segments` | SegmentItem[] \| null | completed | 段级结果，见下表。未开启 `enable_speaker` 为 VAD 段级；开启后为句级（按句末标点 + 字级时间戳切分，无时间戳时降级为 VAD 段级） |
| `error` | string \| null | failed | 失败原因（下载失败/引擎异常等异常消息） |

SegmentItem：

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | int | 段序号，从 0 递增 |
| `start` | float | 段起点，**秒**（runtime 内部毫秒 ÷1000，与老服务一致） |
| `end` | float | 段终点，秒 |
| `text` | string | 段文本 |
| `speaker` | string \| null ★ | 未传 `enable_speaker`（默认）时**恒为 `null`**；`enable_speaker=true` 时为 `"Speaker 1"`、`"Speaker 2"` …（1-based，按音频中首次出现顺序编号，单文件内匿名，不做跨音频身份识别）。schema 由老服务的必填 `str` 改为 `Optional[str]=None`；下游解析必须容忍 null |

### 4.4 各状态响应示例

pending / processing（HTTP 200）：

```json
{
  "task_id": "3f2b8c4e-9d1a-4f6b-8e2d-7c5a1b0f9e3d",
  "task_status": "processing"
}
```

completed（HTTP 200）：

```json
{
  "task_id": "3f2b8c4e-9d1a-4f6b-8e2d-7c5a1b0f9e3d",
  "task_status": "completed",
  "text": "大家好，欢迎来到希壤元宇宙产品评审会。今天我们讨论三个议题。",
  "language": "zh",
  "duration": 18.42,
  "segments": [
    {
      "id": 0,
      "start": 0.32,
      "end": 9.87,
      "text": "大家好，欢迎来到希壤元宇宙产品评审会。",
      "speaker": null
    },
    {
      "id": 1,
      "start": 10.15,
      "end": 18.74,
      "text": "今天我们讨论三个议题。",
      "speaker": null
    }
  ]
}
```

completed 且提交时 `enable_speaker=true`（★ 句级片段 + 说话人标签）：

```json
{
  "task_id": "3f2b8c4e-9d1a-4f6b-8e2d-7c5a1b0f9e3d",
  "task_status": "completed",
  "text": "大家好，欢迎来到希壤元宇宙产品评审会。今天我们讨论三个议题。",
  "language": "zh",
  "duration": 18.42,
  "segments": [
    {"id": 0, "start": 0.32, "end": 2.10, "text": "大家好，", "speaker": "Speaker 1"},
    {"id": 1, "start": 2.10, "end": 9.87, "text": "欢迎来到希壤元宇宙产品评审会。", "speaker": "Speaker 1"},
    {"id": 2, "start": 10.15, "end": 18.74, "text": "今天我们讨论三个议题。", "speaker": "Speaker 2"}
  ]
}
```

failed（HTTP 200，任务级失败不是 HTTP 错误）：

```json
{
  "task_id": "3f2b8c4e-9d1a-4f6b-8e2d-7c5a1b0f9e3d",
  "task_status": "failed",
  "error": "HTTPSConnectionPool(host='intranet.example.com', port=443): Read timed out."
}
```

completed 但结果解析异常（兜底，与老服务一致）：仅返回
`{task_id, task_status: "completed"}`，其余字段缺省。

### 4.5 curl 示例

```bash
curl "http://localhost:8002/v1/audio/transcriptions-asyn/query?task_id=3f2b8c4e-9d1a-4f6b-8e2d-7c5a1b0f9e3d" \
  -H "Authorization: Bearer $NANO_API_KEY"
```

---

## 5. 辅助端点

### 5.1 GET /health

无鉴权。触发引擎懒加载入口（冷启动含模型加载 + KV cache 分配 + CUDA Graph
预热，可能耗时较长；Docker HEALTHCHECK `start-period=300s`）。

响应（HealthResponse）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `available` | bool | 引擎是否加载成功；失败后任务走重试/失败路径 |
| `model` | string | 模型标识，`FunAudioLLM/Fun-ASR-Nano-2512` |
| `device` | string | `cuda:0` |
| `hotword_supported` | bool | 恒 `true` ★（老服务按模型条件判断） |
| `timestamp_available` | bool ★ 新增 | CTC 字级时间戳路径是否可用。使用 HF checkpoint 或 `TIMESTAMP_ENABLED=false` 时为 `false`（架构 §8 风险 5） |
| `speaker_available` | bool ★ 新增 | CAM++ 说话人分离是否可用：`SPK_ENABLED` 且未发生过模型加载失败。**本端点不触发 cam++ 冷加载**（首次 `enable_speaker=true` 任务执行时才懒加载）；加载失败后如实变为 `false` |

```json
{
  "available": true,
  "model": "FunAudioLLM/Fun-ASR-Nano-2512",
  "device": "cuda:0",
  "hotword_supported": true,
  "timestamp_available": true,
  "speaker_available": true
}
```

★ `timestamp_available` / `speaker_available` 为**新增可选字段**（默认 `true` / `false`），
对老服务下游是纯增量，不破坏既有解析。编排探活只应依赖 `available`。

### 5.2 GET /

无鉴权，服务发现：

```json
{
  "service": "ASR-Service-Nano",
  "version": "1.0.0",
  "docs": "/docs"
}
```

---

## 6. 与老服务的契约差异对照（下游必读）

| # | 项 | 老服务 align | nano 服务 | 下游动作 |
|---|---|---|---|---|
| 1 | Base URL / 端口 | `:8001` | `:8002` | 改配置 |
| 2 | API Key | `ASR_API_KEY`（align） | 独立密钥 | 换密钥 |
| 3 | `model` 字段 | 必填，老服务模型名 | 可选，默认/仅接受 `fun-asr-nano`，误投 400 | 改字段值 |
| 4 | `segments[].speaker` | `"Speaker 1/2/..."` | 默认恒 `null`；`enable_speaker=true` 时同为 `"Speaker 1/2/..."`（按首次出现顺序） | 解析容忍 null；需说话人的请求加传 `enable_speaker=true`（服务端 `SPK_ENABLED=false` 时 400） |
| 5 | 段粒度 | punc 切句（句级，较短） | 默认 VAD 段级（≤60s）；`enable_speaker=true` 时按 LLM 标点 + CTC 字级时间戳切为句级（无时间戳降级段级） | 展示层如需细句：传 `enable_speaker=true` 或自行按标点二次切分 |
| 6 | 字级时间戳 | Paraformer 原生，稳定 | CTC 对齐；不可用时降级段级（`/health.timestamp_available=false`） | 依赖字级时间戳的业务先查 health 或路由老服务 |
| 7 | `text` 标点/接缝 | ct-punc 补标点 + 接缝修复 | LLM 直出标点，段间不做接缝修复（首版） | 容忍段边界可能的重复字 |
| 8 | `/health` | 4 字段 | +`timestamp_available`、+`speaker_available`（增量可选） | 无需改动 |
| 9 | `language` / `duration` / 状态机 / 重试语义 | — | 完全一致 | 无需改动 |

**API 层不暴露字级时间戳**：`TaskResult.segments` 结构与老服务同构，
runtime 产出的字级 `timestamp`（毫秒对）本期仅落库/日志留存，
不进 API 响应；如未来需要，走新增可选字段（如 `segments[].words`）的增量演进，
不改既有字段语义。

---

## 7. 错误码汇总

### 7.1 HTTP 层错误（FastAPI `{"detail": ...}` 格式）

| HTTP | 端点 | 触发条件 | detail 示例 |
|---|---|---|---|
| 400 | submit | `model` 非 `fun-asr-nano` ★ | `Unsupported model 'xxx'. ...` |
| 400 | submit | `file_url` 与 `file` 都未提供 ★ | `Either file_url or file is required` |
| 400 | submit | `file_url` 与 `file` 同时提供 ★ | `Provide only one of file_url or file` |
| 400 | submit | `enable_speaker=true` 且服务端 `SPK_ENABLED=false` ★ | `Speaker diarization is disabled on this service (SPK_ENABLED=false).` |
| 400 | query | `task_id` 非 UUID 格式 | `Invalid task_id format` |
| 401 | submit/query | Bearer 格式错误或密钥不匹配 | `Invalid API key` |
| 404 | query | 任务不存在（含跨服务查 ID：nano 任务层独立，老服务 task_id 在此必 404；含终态 TTL 过期） | `Task not found` |
| 413 | submit | 直传 `file` 超过 `MAX_UPLOAD_MB` ★ | `Uploaded file exceeds MAX_UPLOAD_MB` |
| 422 | submit/query | 必填字段缺失（`task_id`、Authorization 头） | FastAPI 标准校验错误体 |
| 429 | submit | 积压超过 `MAX_PENDING_TASKS` ★ | `Too many pending tasks; retry later` |
| 500 | submit | 任务登记失败 | `Failed to submit task` |
| 503 | submit/query | Redis 不可用 ★ | `Task store unavailable` |

★ 直传场景下 429/500/503 发生在文件落盘之后时，服务端同时删除已落盘文件，不留孤儿文件。

### 7.2 任务级失败（HTTP 200 + `task_status="failed"`）

不计入 HTTP 错误，`error` 字段携带原因，典型类别：

| 类别 | 示例 | 重试行为 |
|---|---|---|
| 下载失败 | 超时（30s）/ 4xx / 5xx / DNS 解析失败 | 自动重试至 `max_retries=2` 后置 failed |
| 音频不可解码 | ffmpeg 兜底后仍失败 | 同上（确定性失败也会耗尽重试，与老服务一致） |
| 引擎异常 | CUDA OOM / 加载失败（`available=false`）/ cam++ 说话人模型加载或推理失败（`enable_speaker=true` 时） | 同上 |
| 重启中断 | `Interrupted by service restart; retry limit exhausted` | 不重试，直接 failed |
| 直传文件缺失 ★ | `audio file missing on this instance: ...`（上传卷未共享或文件被外部清理） | 不重试，直接 failed；重新上传提交 |

客户端重试建议：`failed` 为终态，重新提交需再次调用 submit（生成新 task_id）；
对确定性失败（404 音源、格式损坏）不应盲目重投。

---

## 8. 内部接口契约（runtime 层，非 HTTP）

worker ↔ runtime 的函数签名，保证 worker 层近零改动（架构 §4.1/§4.4）：

```python
# app/services/nano_runtime.py

def transcribe_local(
    file_path: str,
    hotword: str | None = None,
    language: str | None = None,   # ★ 新增第三参，worker 调用处透传
    enable_speaker: bool = False,  # ★ 新增：开启 CAM++ 说话人分离（强制走 VAD）
) -> dict:
    """
    返回（时间单位毫秒，与老服务一致）：
    {
      "key": str,                      # 文件名去扩展
      "text": str,                     # 各段文本拼接
      "timestamp": [[start_ms, end_ms], ...],   # 字级；CTC 降级时为空列表
      "sentence_info": [
        {"text": str, "start": int, "end": int,
         "timestamp": [[int, int], ...], "spk": int | None},
        ...
      ],
    }
    spk：enable_speaker=False 恒 None；True 时为按首次出现顺序从 0 编号的 int，
    worker 层映射为 "Speaker {spk + 1}"。
    """

def get_status() -> dict:
    """{available, model, device, hotword_supported, timestamp_available, speaker_available}"""
```

约束（对应架构 §8 守护清单）：

- 解码参数（`temperature=0.0`、`repetition_penalty=1.0`、`max_new_tokens` 封顶）
  在 runtime 内集中定义为常量，**API 层任何字段不得透传覆盖**；
- 每次请求独立 VAD 分段与 results，不复用请求级可变状态（防重复输出）；
- 加载失败置 `_available=False` 并如实反映到 `/health`，不抛异常拖垮进程。

---

## 9. 契约测试清单（对应架构 §9 单测层）

用 httpx + TestClient（mock runtime，无 GPU）断言：

1. submit 缺省 `model` → 200，落库 model 为 `fun-asr-nano`；
2. submit 传老服务模型名 → 400，且不产生任务记录；
3. `file_url` 与 `file` 都缺 → 400、同时传 → 400，均不产生任务记录；缺/错 Authorization → 422/401；
3a. ★ 直传 `file` → 200，任务 `file_path` 为 `{UPLOAD_DIR}/{task_id}{ext}` 且文件内容一致、`file_url` 为空；
3b. ★ 直传超过 `MAX_UPLOAD_MB` → 413，无任务记录、上传目录无半截文件；
3c. ★ 直传后任务登记失败（Redis 不可用 503 / 积压 429）→ 已落盘文件被删除；
4. query 非法 UUID → 400；不存在 → 404；
5. pending/processing/completed/failed 四态响应字段集与 §4.3 一致；
6. completed 响应 `segments[].speaker` 为 `null` 且 schema 校验通过；★ `enable_speaker=true` 时 worker 把 `spk=0/1` 映射为 `"Speaker 1"/"Speaker 2"`，升级期存量任务（Hash 无该键、引擎返回旧格式 `spk=0`）仍为 `null`；
7. `language` 回显请求原值（`zh` 而非 `中文`）；
8. `/health` 含 `timestamp_available` 与 `speaker_available`（且不触发 cam++ 冷加载），`available=false` 时 submit 仍 200
   （登记成功、任务后续走失败路径）；
8a. ★ submit 默认落库 `enable_speaker="0"`、传 `true` 落库 `"1"`；`SPK_ENABLED=false` 时传 `true` → 400，无任务记录、无孤儿文件；
9. 热词清洗：URL 词条丢弃、去重保序、超限截断（单测直接测清洗函数）。