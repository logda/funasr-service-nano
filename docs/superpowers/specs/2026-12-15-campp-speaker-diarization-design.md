# asr-service-nano 集成 CAM++ 说话人分离设计文档

- 日期：2026-12-15
- 状态：已确认（Approved）
- 范围：API 提交参数、Redis 任务字段、Nano 推理管线（CAM++ 声纹分离 + 句级切分对齐）、Worker 结果组装、模型下载与健康检查

---

## 1. 背景与目标

### 1.1 为什么做
当前 `asr-service-nano` 为了追求高吞吐与轻量交付，在初版裁剪了说话人分离（`segments[].speaker` 恒为 `null`），需要区分说话人的业务被迫路由至老服务 `asr-service-align`（`:8001`）。用户希望在 `asr-service-nano` 中把 `cam++` 说话人分离集成回来，使单套服务即可覆盖普通转写与多人会议场景，同时不牺牲默认路径的高吞吐。

### 1.2 目标
1. **默认关闭、按需开启**：`submit` 接口默认不跑说话人分离，保持现有高吞吐与零额外内存开销；调用方传入 `enable_speaker=true` 时启用 `cam++` 说话人分离。
2. **契约兼容老服务**：开启后 `segments[].speaker` 输出 `"Speaker 1"`、`"Speaker 2"` …（按首次出现顺序 1-based 编号），未开启时仍为 `null`，老下游零破坏升级。
3. **多人紧凑对话不串台**：开启时利用 LLM 直出标点与 CTC 字级时间戳将长 VAD 段（≤60s）拆成细粒度短句，再做声纹重叠归属；CTC 时间戳不可用时优雅降级为 VAD 段级归属。
4. **单任务内双路并行**：vLLM 解码（GPU）与 `cam++` 声纹提取/聚类（默认 CPU）并发执行，最大限度隐藏 `cam++` 延迟。

### 1.3 非目标与反目标
- **非目标**：不引入 `ct-punc` 标点模型（Nano LLM 已直出标点）；不做跨音频的声纹注册/真实身份识别（仅单文件内匿名编号 `Speaker 1/2/...`）；不做实时流式说话人分离；不新增 `oracle_num`（预设说话人数）请求参数（首版全自动聚类，后续有需要可增量加字段）。
- **反目标（什么情况算失败）**：
  - 未传 `enable_speaker` 的常规请求吞吐下降或触发 `cam++` 加载；
  - `SPK_ENABLED=false` 时对 `enable_speaker=true` 静默返回 `speaker: null` 误导下游；
  - 长会议音频（>25 分钟，chunk ≥ 2048 触发 `UmapHdbscan`）因噪声标签 `-1` 导致聚类崩溃；
  - 破坏 Mac 无 GPU 开发机的单元测试运行能力。

---

## 2. 方案对比与选型

前期排除了“额外引入 `ct-punc` 复刻老服务四件套”的方案（Nano 已自带标点，多挂一个模型纯属冗余）。保留两个可行方案：

| 方案 | 做法 | 优点 | 权衡 |
|---|---|---|---|
| **方案 A（已选）** | `cam++` 与 vLLM 双路并发 + 按 LLM 句末标点与 CTC 字级时间戳二次切句对齐，无时间戳时降级段级 | 多人紧凑接话落在同一 60s VAD 段内也能准确切换说话人，体验最接近老服务；双路并发藏掉大部分耗时 | 需实现标点+字级时间戳切句对齐逻辑；开启/关闭 SPK 时 `segments` 粒度不同（句级 vs VAD 段级） |
| **方案 B** | `cam++` 与 vLLM 双路并发 + 仅按 VAD 段级归属（不切句） | 实现最简单、不依赖 CTC 字级时间戳 | 动态 VAD 单段最长 60s，会议快速轮替发言容易合并在同段导致串台 |

**选型结论**：用户选定 **方案 A**。

---

## 3. 详细设计

### 3.1 接口契约与 Schema 变更

#### 1. `POST /v1/audio/transcriptions-asyn/submit`（`app/api/v1/endpoints/asr.py`）
新增可选表单字段：
- `enable_speaker: bool = Form(False, description="Enable CAM++ speaker diarization")`

前置校验（先于文件落盘与 Redis 登记，被拒不留孤儿文件与任务记录）：
- 当 `enable_speaker` 为 `True` 且 `not settings.SPK_ENABLED` 时，返回 **HTTP 400**：
  ```json
  {"detail": "Speaker diarization is disabled on this service (SPK_ENABLED=false)."}
  ```
- 写入 `fields["enable_speaker"] = enable_speaker`。

#### 2. `GET /v1/audio/transcriptions-asyn/query` & `app/schemas/asr.py`
- `SegmentItem.speaker: Optional[str] = None` 保持不变：
  - `enable_speaker=False`：`speaker` 恒为 `null`。
  - `enable_speaker=True`：`speaker` 为 `"Speaker 1"`、`"Speaker 2"` …（1-based，按在音频中首次出现的顺序编号）。
- `HealthResponse` 增量增加可选字段（不破坏老下游）：
  - `speaker_available: bool = False`
  - 语义：`settings.SPK_ENABLED and not _spk_load_failed`。`/health` **不触发** `cam++` 冷加载（避免不使用说话人分离的实例白占内存），仅在首次 `enable_speaker=True` 任务执行时懒加载；若加载失败则置 `_spk_load_failed = True`，`/health` 如实反映为 `false`。

### 3.2 Redis 任务层（`app/services/task_store.py`）
- `_submit_args()` 的 `mapping` 新增字段：
  ```python
  "enable_speaker": "1" if fields.get("enable_speaker") else "0",
  ```
- 兼容升级期存量任务：Redis Hash 中缺少 `enable_speaker` 键时按 `"0"`（关闭）处理。
- 仍完全遵守 Redis 5.0.0 standalone 命令白名单。

### 3.3 新增模块：`app/services/speaker_diarization.py`

模块顶层仅导入标准库与 `numpy`（不导入 `torch` / `funasr` / `librosa` / `sklearn`），保证 Mac 无 GPU 环境可直接导入并运行全部单测。内部拆分为纯逻辑层与引擎调用层：

#### A. 标点 + CTC 字级时间戳二次切句：`split_segment_by_punctuation`
输入：单段文本 `text: str`、段区间 `seg_start_ms: int, seg_end_ms: int`、该段原始 CTC 对齐列表 `raw_timestamps: list[dict]`（每项含 `token`, `start_time`, `end_time`，单位秒；可能为空）以及可选开关 `timestamp_enabled: bool`。

规则：
1. **按句末标点切分子句**：
   - 使用正则按句末标点 `[。！？!?；;]+` 及其后紧跟的闭合标点 `[”’」』"'）)]*` 切分文本，去掉首尾空白，过滤空串。
   - 若切分后 `len(clauses) <= 1`，或 `not timestamp_enabled`，或 `raw_timestamps` 为空/格式无效 → **不切分**，返回单条原 VAD 段（保留原有的 `word_timestamps_ms` 结果）。
2. **Token 顺序对齐 + 线性插值兜底**：
   - 从 `raw_timestamps` 提取有效 token 序列 `[(norm_tok, start_ms, end_ms), ...]`（已回加 `seg_start_ms` 偏移，且过滤空/非数字条目；任一条非法则视为整段无时间戳，走上面不切分路径）。
   - 对每个子句去掉标点与空白得到纯文本长度 `L_i`（若某子句全是标点则并入前一句）。
   - 构造归一化字符游标：计算 `raw_timestamps` 中各 token 去除空白/标点后的累计字符位置，与各子句累计字符位置按比例对齐：
     - 精确路径：若 `total_token_chars == total_clause_chars`（中文/纯字母场景的绝大多数情况），直接按字符索引精确命中起止 token 的 `start_ms` / `end_ms`。
     - 偏差兜底（如 LLM 输出阿拉伯数字 `2026` 而 CTC token 为中文或英文子词差异）：按各子句字符占比映射到 token 索引（`round(cum_chars / total_clause_chars * len(tokens))`）取对应 token 时间；若某子句落入同一 token 导致 `start >= end`，按字符占比在父区间 `[seg_start_ms, seg_end_ms]` 内线性插值。
   - **单调性与边界夹紧**：确保首句 `start >= seg_start_ms`、末句 `end <= seg_end_ms`，且每句 `start <= end`、相邻句 `next.start >= prev.start`（绝不倒退）。
   - 每个子句同时切分归属其区间内的字级 `timestamp` 列表，保证内部 `assemble_result` 的全局 `timestamp` 与老契约一致。

#### B. 说话人重叠归属：`assign_speakers`
输入：句列表 `sentences: list[dict]`（每项含 `start`, `end`，单位毫秒）、聚类输出 `sd_time_list: list[tuple[float, float, int]]`（`(spk_st_sec, spk_ed_sec, spk_id)`）。

规则（修正 FunASR 原生 `distribute_spk` 的 `max_overlap` 累加 bug）：
1. 若 `sd_time_list` 为空，所有句子赋 `spk = 0`。
2. 将 `sd_time_list` 转为毫秒区间 `(st_ms, ed_ms, spk_id)`。
3. 对每句话 `[s_st, s_ed]`：
   - 计算它与每个 `spk_id` 的**累计总重叠毫秒数** `overlap_by_spk[spk_id]`，取总重叠最大的 `spk_id`。
   - 若所有说话人重叠均为 0（极短句落在静音边缘），取与该句中点距离最近的说话人区间对应的 `spk_id`。
4. **首次出现顺序重编号**：遍历所有句子，将原始 `spk_id` 按首次出现顺序重新映射为 `0, 1, 2, ...`，确保返回给调用方总是从 `Speaker 1` 开始连续递增（不出现跳号或 `Speaker 2` 先于 `Speaker 1`）。

#### C. CAM++ 声纹提取与聚类：`diarize_segments`
1. **懒加载单例 `_get_spk_model()`**：
   - 双检锁保护；调用 `funasr.AutoModel(model=_local_model_dir(settings.FUNASR_SPK_MODEL), device=settings.SPK_DEVICE, disable_update=True)`。
   - 成功置 `_spk_load_failed = False`；异常置 `_spk_load_failed = True` 并抛出 `EngineError(f"说话人模型初始化失败: {exc}")`（走可重试逻辑）。
2. **声纹切窗与推理**：
   - 将 VAD 段 `[(start_ms, end_ms, wav), ...]` 转为 `vad_segs = [[s / 1000.0, e / 1000.0, w] for s, e, w in segments]`。
   - 调用 `funasr.models.campplus.utils.sv_chunk(vad_segs, fs=16000)` 得到 1.5s 窗 / 0.75s 步的切片 `chunks`。若 `chunks` 为空则返回 `[]`。
   - 在 `_spk_infer_lock` 锁内调用 `spk_model.generate(input=[ch[2] for ch in chunks], cache={}, is_final=True)`，提取并拼接 `embs = torch.cat([r["spk_embedding"] for r in spk_res], dim=0).detach().cpu().numpy()`。
3. **聚类与噪声标签清洗**：
   - 使用 `funasr.models.campplus.cluster_backend.ClusterBackend(merge_thr=settings.SPK_MERGE_THR)` 在 CPU 上执行聚类：`labels = cluster(embs, oracle_num=None)`。
   - **长音频 `UmapHdbscan` `-1` 噪声标签保护**：当 `len(chunks) >= 2048` 时，`ClusterBackend` 内部走 `UmapHdbscan` 可能产出 `-1` 噪声标签（若直接进入 `merge_by_cos` 或空簇会引发 `NaN`/越界）。因此调用前/后做清洗：如果存在 `-1`，在有有效簇时按余弦相似度归入最近的有效簇中心；若全为 `-1`，统一置 `0`。
   - 为避免在 `ClusterBackend.forward()` 内部 `merge_by_cos` 就被 `-1` 炸掉，对 `len(chunks) >= 2048` 的路径我们封装安全聚类辅助函数 `_cluster_embeddings(embs, merge_thr)`：
     - `< 20`：返回全 0；
     - `< 2048`：调用 `cluster.spectral_cluster(embs, None)` + `cluster.merge_by_cos(...)`；
     - `>= 2048`：调用 `cluster.umap_hdbscan_cluster(embs)` → 清洗 `-1` 与空簇编号 → `cluster.merge_by_cos(...)`。
   - 按 `chunks` 起始时间排序后调用 `funasr.models.campplus.utils.postprocess(all_sorted, None, labels, embs)`，产出 `[(st_sec, ed_sec, int(spk)), ...]`。

### 3.4 核心推理管线改造（`app/services/nano_runtime.py`）

1. **`transcribe_local` 签名扩展**（向后兼容，新增默认参数）：
   ```python
   def transcribe_local(
       file_path: str,
       hotword: Optional[str] = None,
       language: Optional[str] = None,
       enable_speaker: bool = False,
   ) -> dict:
   ```
2. **执行分支**：
   - **`enable_speaker=False`（默认路径，行为 100% 不变）**：
     - 短音频（`dur_ms <= MAX_SEGMENT_SEC * 1000`）直通不跑 VAD；
     - 不触发 `cam++`，不做标点切句；
     - `sentence_info` 每项 `"spk": None`。
   - **`enable_speaker=True`**：
     - **强制走 `_vad_segments(wav)`**（即使 ≤60s 短音频），确保静音不进入声纹提取；若 VAD 返回空（纯静音），直接返回 `assemble_result(key, [])`。
     - **双路并发**：
       ```python
       with ThreadPoolExecutor(max_workers=1) as pool:
           spk_future = pool.submit(diarize_segments, segments)
           try:
               results = engine.generate([w for _, _, w in segments], **kwargs)
           except TimeoutError as exc:
               raise EngineError("推理超时") from exc
           except Exception as exc:
               raise EngineError(f"推理失败: {exc}") from exc
           sd_time_list = spk_future.result()
       ```
       - 注：vLLM 失败时立即抛出异常（不无谓等待），`cam++` 失败（如 `EngineError`）同样在 `spk_future.result()` 抛出走任务重试。
     - **切句与归属**：
       - 对每个 `(start, end, _), res` 调用 `split_segment_by_punctuation(...)` 展开成句级列表 `segs`。
       - 调用 `assign_speakers(segs, sd_time_list)` 给每句写入 `spk: int`。
     - **归一化**：`assemble_result(key, segs)`，保留每条的 `spk`（未提供则为 `None`）。
3. **`get_status()`**：
   - 返回字典新增 `"speaker_available": speaker_diarization.is_available()`。

### 3.5 Worker 结果组装（`app/workers/asr_worker.py`）

- `process_one()` 中读取 `enable_speaker = h.get("enable_speaker") == "1"` 并传给 `transcribe_local(..., enable_speaker=enable_speaker)`。
- `_build_result(task_id, data, language)`：
  ```python
  spk = s.get("spk")
  speaker = f"Speaker {int(spk) + 1}" if spk is not None else None
  ```
  - 未开启时 `spk` 为 `None` → `"speaker": None`；
  - 开启时 `spk` 为 `0, 1, ...` → `"speaker": "Speaker 1"`, `"Speaker 2"`, …。

### 3.6 配置、模型下载与离线交付

1. **`app/core/config.py` & `.env.example`** 新增配置：
   | 配置项 | 默认值 | 说明 |
   |---|---|---|
   | `SPK_ENABLED` | `True` | 服务端是否允许说话人分离；`False` 时拒绝 `enable_speaker=true`（HTTP 400） |
   | `FUNASR_SPK_MODEL` | `"iic/speech_campplus_sv_zh-cn_16k-common"` | CAM++ 模型 ID 或本地子目录名 |
   | `SPK_MODEL_REVISION` | `""` | 固定 revision（离线部署可选填） |
   | `SPK_DEVICE` | `"cpu"` | CAM++ 推理设备；默认 `cpu` 防抢占 vLLM 0.8 显存，富余时可改 `cuda:0` |
   | `SPK_MERGE_THR` | `0.78` | 声纹聚类余弦合并阈值（与 FunASR 官方 `serve_vllm.py` 默认一致） |
2. **`scripts/download_models.py`**：
   - 新增下载 `iic/speech_campplus_sv_zh-cn_16k-common`（支持 `--skip-spk` 跳过）；
   - 按模型类型分别校验必备文件：Nano 与 VAD 校验 `config.yaml` + `model.pt`；CAM++ 校验 `configuration.json`（或 `config.yaml`）+ `campplus_cn_common.bin`（或任意 `.pt`/`.bin` 权重文件）。
3. **依赖与 `Dockerfile.gpu`**：
   - 经核查锁定版本 FunASR（commit `e42443f55971d0c804dcf2973fdd2e6e09bd5611`）的 `setup.py`，`scipy`、`librosa`、`umap_learn`（及传递依赖 `scikit-learn`）均已在 FunASR 默认依赖中，无需新增 `requirements-gpu.txt` 条目；
   - 在 `Dockerfile.gpu` 构建期冒烟闸门中增加一条校验，确保 `scipy`、`sklearn`、`umap` 与 `ClusterBackend` 在 venv 中均可正常 import。
4. **文档同步**：
   - 更新 `docs/api-design.md`（新增 `enable_speaker` 参数、400 错误码、`/health.speaker_available`、`segments[].speaker` 行为说明与 curl 示例）；
   - 更新 `docs/architecture-design.md`（同步非目标与附录 B 的状态说明）。

---

## 4. 测试与验收

### 4.1 Mac 无 GPU 常规测试（`make test`）
1. **新增 `tests/test_speaker_diarization.py`**：
   - 标点切句：单句不切；中文/英文多句切分；紧跟闭合引号（`”。`、`！”`）不割裂；
   - 字级时间戳对齐：精确字符数匹配；LLM 文本与 CTC token 长度不一致时的比例插值兜底；时间单调且不越界；`timestamp_enabled=False` 或缺失时间戳时优雅降级不切句；
   - 重叠归属：多区间累计重叠取最大值（验证修复原生 bug）；零重叠边缘句就近归属；空 `sd_time_list` 回退 `spk=0`；按首次出现顺序重编号；
   - `-1` 噪声标签清洗：存在噪声点时归入最近有效簇；全 `-1` 时兜底为 `0`。
2. **更新 `tests/test_nano_runtime.py`**：
   - `enable_speaker=False` 保持短音频直通、不调用 `diarize_segments`、`spk=None`；
   - `enable_speaker=True` 时短音频也强制走 VAD，验证 vLLM 与 `diarize_segments` 并发执行，产出句级切分与 `spk`；
   - `enable_speaker=True` 且 CTC 时间戳缺失时降级为 VAD 段级 + 正确赋 `spk`；
   - `/health` 的 `speaker_available` 随 `SPK_ENABLED` 与加载失败标记变化，且 `/health` 不触发 `cam++` 加载。
3. **更新 `tests/test_smoke_api.py` & `tests/test_worker.py` & `tests/test_task_store.py`**：
   - `submit` 默认 `enable_speaker=False`、传 `enable_speaker=true` 落库 `"1"`；
   - `SPK_ENABLED=False` 时传 `enable_speaker=true` 返回 400 且不留任务与上传文件；
   - worker 将 `spk=0/1` 映射为 `"Speaker 1"` / `"Speaker 2"`，`spk=None` 映射为 `None`。

### 4.2 目标机 GPU 验收（`make test-gpu`）
- `tests/test_smoke_fullchain.py` 新增 `enable_speaker=True` 端到端用例，验证真实模型链路下 `segments` 非空且每段 `speaker` 符合 `"Speaker N"` 格式。
- 实测对比 `enable_speaker=False` vs `enable_speaker=True` 的耗时与显存占用，验证默认路径吞吐无回退。

---

## 5. 留给实施阶段的细节
- `split_segment_by_punctuation` 中中英文混排、连续省略号（`……`）、小数点（`3.14` 不应触发英文句号切句）的边界正则打磨；
- `download_models.py` 跳过下载时的本地权重存在性判定同步适配 `campplus_cn_common.bin`。
