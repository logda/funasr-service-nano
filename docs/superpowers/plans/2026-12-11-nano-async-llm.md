# Nano 引擎改为 AsyncLLM 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 Nano 引擎的 LLM 解码从 vLLM 离线 `LLM.generate()` 改为进程内 `AsyncLLM`，使多个 worker 线程可以同时调用引擎而不串结果。

**Architecture:** 新增 `app/services/nano_engine.py`，包含一个常驻事件循环线程、一个与离线 `generate` 同形的转接头、以及一个只替换构造过程的 funasr 引擎子类。`nano_runtime.py` 改用该子类，删除串行锁，接通字级时间戳，并按段数给引擎调用加时限。

**Tech Stack:** Python 3.12、asyncio、threading、vLLM 0.13.0（`AsyncLLM`）、funasr（固定提交）、pytest。

**Spec:** `docs/superpowers/specs/2026-12-11-nano-async-llm-design.md`

## Global Constraints

- 不新增依赖；vLLM 保持 0.13.0，funasr 保持 `requirements-gpu.txt` 中固定的提交。
- `app/services/nano_engine.py` 的模块顶层不得导入 `vllm`、`funasr`、`torch`，它们只能在函数内部导入（Mac 开发机的 `.venv` 没有这些包）。
- 接口的请求和返回格式不变；worker、Redis 任务层、音频切段、热词清洗不改。
- 代码风格：`ruff check` 通过（规则 E/F/I，行宽 100）；注释和文档用中文，写法与周围代码一致。
- 请求编号格式：`nano-<进程号>-<递增序号>`。
- 一次引擎调用的时限：`max(120, 段数 × ENGINE_TIMEOUT_PER_SEGMENT_SEC)` 秒；转接头等待的上限比时限多 30 秒。
- 新增配置项 `ENGINE_TIMEOUT_PER_SEGMENT_SEC`，默认值 60。
- 工作区里有用户尚未提交的改动（见“前置条件”）。每次提交只 `git add` 本任务列出的文件，不要使用 `git add -A` 或 `git commit -a`。

## 前置条件

执行前，工作区里与本次改动重叠的文件（`app/core/config.py`、`.env.example`、`app/services/nano_runtime.py`、`docs/architecture-design.md`、`tests/test_nano_runtime.py`）已有未提交的改动。开始第一个任务之前，必须先和用户确认这些改动的处理方式（用户先自行提交，或单独提交一次），避免它们被混进本计划的提交里。

## Review Focus

以下是设计文档没有明说、但实际使用中会遇到的情况。每一条都在对应任务里有测试。

1. 一次调用传入 0 段：应直接返回空列表，不接触引擎（任务 1）。
2. 同一批里有一个请求出错，其余请求还在进行：这个调用应报错，且不影响下一次调用（任务 1）。
3. 引擎返回的时间戳缺字段或不是数字：这一段的字级时间戳应为空列表，任务不失败（任务 2）。
4. 引擎子进程崩溃后：`/health` 应返回 `available=false`，而不是继续报告可用（任务 3）。
5. 在没有安装 funasr 和 vLLM 的环境里导入 `nano_engine`：不应报错（任务 3）。

---

### Task 1: 事件循环线程与转接头

**Files:**
- Create: `app/services/nano_engine.py`
- Create: `tests/test_nano_engine.py`

**Interfaces:**
- Produces:
  - `class LoopThread`，方法 `run(self, coro, timeout: float | None = None) -> Any`、`call_sync(self, fn: Callable[[], T]) -> T`
  - `def get_loop() -> LoopThread`：返回进程内唯一的 `LoopThread`
  - `class AsyncEngineAdapter`，构造参数 `__init__(self, engine, loop: LoopThread, timeout_for: Callable[[int], float])`，方法 `generate(self, prompts: list, sampling_params, use_tqdm: bool = False) -> list`
  - 被包装的引擎需要两个协程方法：`async def generate(self, prompt, sampling_params, request_id)`（异步生成器）和 `async def abort(self, request_ids)`

- [ ] **Step 1: 写失败的测试**

在 `tests/test_nano_engine.py` 中写以下用例。假引擎的 `generate` 按 `prompt` 决定延迟和是否出错，并产出携带 `prompt` 的对象；`abort` 把收到的编号列表记到 `self.aborted`。

```python
def test_generate_returns_in_order():  # 每个延迟不同，倒序更慢
    outs = adapter.generate(["a", "b", "c"], params)
    assert [o.prompt for o in outs] == ["a", "b", "c"]

def test_concurrent_calls_isolated():  # 4 个线程共用一个 adapter，各提交 3 个带自己标记的 prompt
    assert each thread gets exactly its own 3 prompts, in order

def test_empty_prompts_returns_empty_without_engine():
    assert adapter.generate([], params) == []  # 假引擎被调用则抛 AssertionError

def test_timeout_aborts_all_requests():  # timeout_for=lambda n: 0.05，延迟 1 秒
    with pytest.raises(TimeoutError): ...
    assert fake.aborted == [两个请求编号], 编号以 "nano-" 开头且互不相同
    assert 耗时 < 1.0 秒

def test_timeout_raised_even_if_abort_fails():  # abort 抛 RuntimeError
    with pytest.raises(TimeoutError): ...

def test_request_error_propagates_and_engine_still_usable():  # 一个编号出错
    with pytest.raises(ValueError): adapter.generate(["ok", "bad"], params)
    assert adapter.generate(["ok2"], params) 正常返回

def test_call_sync_runs_on_loop_thread_and_propagates_errors():
    assert loop.call_sync(lambda: threading.get_ident()) != threading.get_ident()
    with pytest.raises(RuntimeError): loop.call_sync(raiser)
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `uv run pytest tests/test_nano_engine.py -v`
Expected: 全部 FAIL，报 `ModuleNotFoundError: No module named 'app.services.nano_engine'`

- [ ] **Step 3: 实现 `LoopThread`、`get_loop`、`AsyncEngineAdapter`**

要点：

- `LoopThread` 在构造时启动一个守护线程，线程内新建事件循环并 `run_forever()`。`run` 用 `asyncio.run_coroutine_threadsafe(...).result(timeout)`；`call_sync` 用 `loop.call_soon_threadsafe` 执行并把返回值或异常带回调用线程。
- `get_loop()` 用双检锁保证单例。
- `AsyncEngineAdapter.generate`：`prompts` 为空直接返回 `[]`。否则为每个 prompt 分配请求编号，在 `loop.run(...)` 中执行一个协程：用 `asyncio.wait_for` 包住 `asyncio.gather`，时限为 `timeout_for(len(prompts))`；每个请求逐个读取引擎输出，返回最后一个。捕获到 `TimeoutError` 时先 `await engine.abort(编号列表)`（中止本身出错只记日志），再重新抛出。`loop.run` 的超时参数取时限加 30。
- 模块顶层只导入标准库和 `logging`。

- [ ] **Step 4: 运行测试，确认通过**

Run: `uv run pytest tests/test_nano_engine.py -v`
Expected: 7 passed

- [ ] **Step 5: 提交**

```bash
git add app/services/nano_engine.py tests/test_nano_engine.py
git commit -m "feat: AsyncLLM adapter with per-request ids, timeout and abort"
```

---

### Task 2: 时限计算与字级时间戳转换

**Files:**
- Modify: `app/services/nano_engine.py`（新增 `ENGINE_TIMEOUT_MIN_SEC`、`engine_timeout_sec`）
- Modify: `app/services/nano_runtime.py`（新增 `word_timestamps_ms`）
- Modify: `app/core/config.py`（`TIMESTAMP_ENABLED` 之后新增配置项，带中文注释）
- Modify: `.env.example`（`TIMESTAMP_ENABLED=true` 之后新增该项及说明）
- Modify: `tests/test_config_schemas.py`（默认值断言）
- Test: `tests/test_nano_runtime.py`

**Interfaces:**
- Produces:
  - `nano_engine.ENGINE_TIMEOUT_MIN_SEC = 120`
  - `nano_engine.engine_timeout_sec(n_segments: int) -> float`
  - `nano_runtime.word_timestamps_ms(res: dict, offset_ms: int) -> list[list[int]]`

- [ ] **Step 1: 写失败的测试**

`tests/test_nano_runtime.py`：

```python
def test_engine_timeout_sec():
    assert engine_timeout_sec(1) == 120.0      # 低于下限取下限
    assert engine_timeout_sec(5) == 120.0
    assert engine_timeout_sec(60) == 3600.0    # 默认每段 60 秒

def test_engine_timeout_sec_follows_setting(monkeypatch):
    monkeypatch.setattr(settings, "ENGINE_TIMEOUT_PER_SEGMENT_SEC", 10)
    assert engine_timeout_sec(5) == 120.0
    assert engine_timeout_sec(20) == 200.0

def test_word_timestamps_ms():
    res = {"timestamps": [{"token": "开", "start_time": 0.78, "end_time": 0.84, "score": 0.97},
                          {"token": "饭", "start_time": 1.0, "end_time": 1.235}]}
    assert word_timestamps_ms(res, 60000) == [[60780, 60840], [61000, 61235]]

def test_word_timestamps_ms_degrades_to_empty():
    assert word_timestamps_ms({}, 0) == []
    assert word_timestamps_ms({"timestamps": None}, 0) == []
    assert word_timestamps_ms({"timestamps": [{"token": "开"}]}, 0) == []
    assert word_timestamps_ms({"timestamps": [{"start_time": "x", "end_time": 1}]}, 0) == []

def test_word_timestamps_ms_disabled(monkeypatch):
    monkeypatch.setattr(settings, "TIMESTAMP_ENABLED", False)
    assert word_timestamps_ms(res_with_valid_timestamps, 0) == []
```

`tests/test_config_schemas.py` 的默认值用例中加一行：`assert s.ENGINE_TIMEOUT_PER_SEGMENT_SEC == 60`。

- [ ] **Step 2: 运行测试，确认失败**

Run: `uv run pytest tests/test_nano_runtime.py tests/test_config_schemas.py -v`
Expected: 新增用例 FAIL（`ImportError` 或 `AttributeError`）

- [ ] **Step 3: 实现**

- `engine_timeout_sec` 返回 `float(max(ENGINE_TIMEOUT_MIN_SEC, n_segments * settings.ENGINE_TIMEOUT_PER_SEGMENT_SEC))`。
- `word_timestamps_ms`：`TIMESTAMP_ENABLED` 为 false 时返回 `[]`。遍历 `res.get("timestamps") or []`，每条取 `float(ts["start_time"])`、`float(ts["end_time"])`，任一条出现 `KeyError`、`TypeError`、`ValueError` 时整体返回 `[]`。每条转成 `[round(start × 1000), round(end × 1000)]`，再用现有的 `offset_timestamps` 加上偏移。
- `config.py`：`ENGINE_TIMEOUT_PER_SEGMENT_SEC: int = 60`，注释说明“每段允许等待的秒数，调用时限 = max(120, 段数 × 该值)；默认值留有余量，应在生产机观察后调整”。
- 同步修改 `MAX_CONCURRENT_TASKS` 的注释，补充“同时进行的音频编码数量等于该值，不建议设得很大”。

- [ ] **Step 4: 运行测试，确认通过**

Run: `uv run pytest tests/test_nano_runtime.py tests/test_config_schemas.py -v`
Expected: 全部 passed

- [ ] **Step 5: 提交**

```bash
git add app/services/nano_engine.py app/services/nano_runtime.py app/core/config.py .env.example tests/test_nano_runtime.py tests/test_config_schemas.py
git commit -m "feat: per-segment engine timeout and word timestamp conversion"
```

---

### Task 3: 引擎子类接入，删除串行锁

**Files:**
- Modify: `app/services/nano_engine.py`（新增 `NanoAsyncEngine`）
- Modify: `app/services/nano_runtime.py`（`_build_engine`、`_get_engine`、`transcribe_local`、`get_status`，删除 `_generate_lock`）
- Test: `tests/test_nano_engine.py`、`tests/test_nano_runtime.py`

**Interfaces:**
- Consumes: 任务 1 的 `get_loop`、`AsyncEngineAdapter`；任务 2 的 `engine_timeout_sec`。
- Produces: `def build_nano_engine(model_dir: str, device: str, gpu_memory_utilization: float, tensor_parallel_size: int, max_model_len: int, *, dtype: str = "bf16")`，返回引擎实例。实例具有 funasr `FunASRNanoVLLM.generate()` 的全部行为，另有只读属性 `errored -> bool`。`dtype` 的默认值与 funasr 父类的默认值相同；产品代码不传这个参数，它只供任务 6 在 Mac 上改用 `fp32`。

- [ ] **Step 1: 写失败的测试**

`tests/test_nano_engine.py`：

```python
def test_module_import_is_light():
    import app.services.nano_engine  # noqa: F401
    assert "vllm" not in sys.modules and "funasr" not in sys.modules and "torch" not in sys.modules

def test_funasr_internals_present():
    iv = pytest.importorskip("funasr.models.fun_asr_nano.inference_vllm")
    assert callable(iv.prepare_vllm_model_dir) and callable(iv._resolve_vllm_dtype)
    assert isinstance(iv.dtype_map, dict)
    assert callable(iv.FunASRNanoVLLM._load_audio_components)
    assert callable(iv.FunASRNanoVLLM._load_embedding_layer)
```

`tests/test_nano_runtime.py`：

```python
def test_build_engine_uses_async_engine(monkeypatch):
    # 用一个记录入参的假函数替换 nano_engine.build_nano_engine，再重置 nano_runtime._engine = None
    nano_runtime._build_engine()
    assert captured["model_dir"] == nano_runtime._local_model_dir(settings.NANO_MODEL)
    assert captured["device"] == settings.NANO_DEVICE
    assert captured["gpu_memory_utilization"] == settings.GPU_MEMORY_UTILIZATION
    assert captured["tensor_parallel_size"] == settings.TENSOR_PARALLEL_SIZE
    assert captured["max_model_len"] == settings.MAX_MODEL_LEN

def test_engine_calls_run_concurrently(monkeypatch):
    # 替换原 test_concurrent_generate_serialized。假引擎的 generate 在 threading.Barrier(2) 上等待：
    # 若被串行化，屏障超时抛 BrokenBarrierError，用例失败
    # 2 个线程各调用一次 transcribe_local
    assert 两个结果都是 {"text": "x"} 对应的完整结果

def test_no_generate_lock_attribute():
    assert not hasattr(nano_runtime, "_generate_lock")

def test_engine_timeout_raises_engine_error(monkeypatch):
    # 假引擎的 generate 抛 TimeoutError
    with pytest.raises(EngineError, match="推理超时"): nano_runtime.transcribe_local("/tmp/slow.wav")

def test_pipeline_reads_word_timestamps(monkeypatch):
    # 把 test_transcribe_pipeline_offsets_and_params 中假引擎的结果改为：
    # [{"text": "你好", "timestamps": [{"start_time": 0.0, "end_time": 1.0}]},
    #  {"text": "世界", "timestamps": [{"start_time": 0.0, "end_time": 0.5}]}]
    # 断言不变
    assert out["timestamp"] == [[0, 1000], [60000, 60500]]
    assert out["sentence_info"][1]["timestamp"] == [[60000, 60500]]

def test_status_timestamp_available_reflects_engine(monkeypatch):
    # _build_engine 返回不带 ctc 部件的对象 → False；返回带 ctc_decoder、ctc_tokenizer 的对象 → True

def test_status_unavailable_when_engine_dead(monkeypatch):
    # _build_engine 返回带 errored=True 的对象
    assert nano_runtime.get_status()["available"] is False
```

同时把 `test_short_audio_single_segment_passthrough`、`test_concurrent_requests_independent` 中假引擎结果里的 `"timestamp": [[...]]` 改为 `timestamps` 字典列表格式，断言不变。

- [ ] **Step 2: 运行测试，确认失败**

Run: `uv run pytest tests/test_nano_engine.py tests/test_nano_runtime.py -v`
Expected: 新增用例 FAIL（`NanoAsyncEngine` 不存在、`_generate_lock` 仍存在、时间戳断言得到空列表等）；`test_funasr_internals_present` 在 Mac 上显示 skipped。

- [ ] **Step 3: 实现 `build_nano_engine`**

在 `nano_engine.py` 中实现。子类 `NanoAsyncEngine` 定义在这个函数内部，继承 funasr 的 `FunASRNanoVLLM`，这样模块顶层不需要导入 funasr 和 vLLM。函数返回子类实例。

子类的 `__init__` 参数与工厂函数相同，步骤严格按设计文档 §4.1：

1. 导入 `torch`、`funasr.models.fun_asr_nano.inference_vllm`（下称 `iv`）、`vllm.v1.engine.async_llm.AsyncLLM`、`vllm.engine.arg_utils.AsyncEngineArgs`。
2. 设置 `self.device = device`、`self.dtype = dtype`、`self.torch_dtype = iv.dtype_map.get(dtype, torch.bfloat16)`、`self.model_dir = model_dir`。
3. `vllm_model_dir = iv.prepare_vllm_model_dir(model_dir)`，然后 `self._load_audio_components(model_dir)`。
4. 构造 `AsyncEngineArgs(enable_prompt_embeds=True, model=vllm_model_dir, tensor_parallel_size=tensor_parallel_size, gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len, dtype=iv._resolve_vllm_dtype(dtype), trust_remote_code=True)`。
5. `self._async_engine = get_loop().call_sync(lambda: AsyncLLM.from_engine_args(args))`。
6. `self.tokenizer = self._async_engine.tokenizer`，然后 `self._load_embedding_layer(model_dir)`。
7. `self.vllm_engine = AsyncEngineAdapter(self._async_engine, get_loop(), engine_timeout_sec)`。

只读属性 `errored` 返回 `self._async_engine.errored`。

- [ ] **Step 4: 修改 `nano_runtime.py`**

- 删除 `_generate_lock` 及其注释。
- `_build_engine()` 改为调用 `build_nano_engine(...)`，参数取自现有配置，`model_dir` 用 `_local_model_dir(settings.NANO_MODEL)`。导入写在函数内部：`from app.services.nano_engine import build_nano_engine`。
- `_get_engine()`：创建成功后记录对齐能力：`getattr(engine, "ctc_decoder", None) is not None and getattr(engine, "ctc_tokenizer", None) is not None`，与 `settings.TIMESTAMP_ENABLED` 相与后存入 `_timestamp_available`。删除对 `disable_timestamp` 的探测。
- `transcribe_local()`：`engine.generate(...)` 不再包锁；`except TimeoutError` 抛 `EngineError("推理超时")`，其余异常照旧抛 `EngineError(f"推理失败: {exc}")`。每段结果的 `timestamp` 改为 `word_timestamps_ms(res, start)`。
- `get_status()`：`available` 取 `not bool(getattr(engine, "errored", False))`。
- 转接头的时限由 `build_nano_engine` 传入，`nano_runtime.py` 不需要引用 `engine_timeout_sec`。

- [ ] **Step 5: 运行测试，确认通过**

Run: `uv run pytest tests/test_nano_engine.py tests/test_nano_runtime.py -v`
Expected: 全部 passed，`test_funasr_internals_present` 为 skipped。

Run: `uv run ruff check app tests`
Expected: 无报错。

- [ ] **Step 6: 提交**

```bash
git add app/services/nano_engine.py app/services/nano_runtime.py tests/test_nano_engine.py tests/test_nano_runtime.py
git commit -m "feat: switch Nano engine to AsyncLLM and drop the generate lock"
```

---

### Task 4: GPU 冒烟用例与预热脚本的示例音频路径

**Files:**
- Modify: `tests/test_smoke_fullchain.py`
- Modify: `scripts/preheat.py:48`

**Interfaces:** 无。

- [ ] **Step 1: 写测试**

`tests/test_smoke_fullchain.py`：

- 把 `_example_wav()` 改为 `_example(name: str = "zh") -> Path`，路径为 `example/<name>.mp3`；文件不存在时 `pytest.skip`。
- `test_fullchain_real_engine` 中 `out["key"] == "asr_example"` 改为 `out["key"] == "zh"`。
- 新增：

```python
def test_concurrent_transcribe_isolated():
    # 两个线程：一个转写 zh.mp3 并带热词 "开饭"，另一个转写 en.mp3；各自 result(timeout=600)
    assert ra["key"] == "zh" and rb["key"] == "en"
    assert ra["text"].strip() and rb["text"].strip()
    assert any("\u4e00" <= ch <= "\u9fff" for ch in ra["text"])      # 中文留在中文任务
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in rb["text"])   # 英文任务里没有中文
```

- [ ] **Step 2: 确认 Mac 上被跳过而不是报错**

Run: `uv run pytest tests/test_smoke_fullchain.py -v`
Expected: 3 个用例全部 skipped（CUDA not available）

- [ ] **Step 3: 修改 `scripts/preheat.py`**

第 48 行 `"asr_example.wav"` 改为 `"zh.mp3"`。模块顶部注释不变。

- [ ] **Step 4: 静态检查**

Run: `uv run ruff check tests/test_smoke_fullchain.py scripts/preheat.py`
Expected: 无报错。

- [ ] **Step 5: 提交**

```bash
git add tests/test_smoke_fullchain.py scripts/preheat.py
git commit -m "test: real example audio for GPU smoke test and preheat inference"
```

---

### Task 5: 架构文档同步

**Files:**
- Modify: `docs/architecture-design.md`

**Interfaces:** 无。

- [ ] **Step 1: 修改文档中的以下位置**

| 行 | 现有内容 | 改为 |
|---|---|---|
| 6 | `FunASR AutoModelVLLM 拆分引擎（路径 A）` | 说明引擎为本服务的 `NanoAsyncEngine`（继承 funasr 的 `FunASRNanoVLLM`，LLM 解码走 vLLM 在线用法 `AsyncLLM`） |
| 122-123 | 多 worker 线程……vLLM 连续批处理自然合并两任务的段 | 保留原意，补一句：离线 `LLM.generate()` 非线程安全，不能被多个线程同时调用，因此必须使用 `AsyncLLM` |
| 130 | `AutoModelVLLM.generate() 不跑 VAD` | `NanoAsyncEngine.generate() 不跑 VAD` |
| 214 | `AutoModelVLLM.generate(段波形列表, ...)` | `NanoAsyncEngine.generate(段波形列表, ...)`，并注明调用时限为 `max(120, 段数 × ENGINE_TIMEOUT_PER_SEGMENT_SEC)` 秒 |
| 250-253 | `AutoModelVLLM(model=本地目录, ...)` 与“多 worker 线程并发调用 `generate()`：vLLM 引擎内部调度连续批处理” | 改为 `NanoAsyncEngine` 的构造参数，并写明每个请求带独立编号、结果按编号返回 |
| 488 | `vllm ==0.19.1` 及其后的说明 | `vllm ==0.13.0`；说明改为：FunASR 要求 numpy<2，vllm 0.14+ 要求 numpy>=2，故固定 0.13.0；实际 torch 为 2.9.0 |

只改这些位置，不动文件的其他内容。

- [ ] **Step 2: 核对**

Run: `grep -n "AutoModelVLLM\|0.19.1" docs/architecture-design.md`
Expected: 只剩 §1.2 标题和表格里作为“选型对比”出现的 `AutoModelVLLM`，不再有 `0.19.1`。

- [ ] **Step 3: 提交**

```bash
git add docs/architecture-design.md
git commit -m "docs: architecture reflects AsyncLLM engine and vLLM 0.13.0"
```

---

### Task 6: Mac 真实引擎验证（不提交）

**Files:** 无产品代码改动。一次性脚本放在 `.superpowers/spike-cpu/`（已被 git 忽略）。

**Interfaces:** 无。

- [ ] **Step 1: 编写一次性脚本 `.superpowers/spike-cpu/verify_implementation.py`**

在设置 `NANO_DEVICE=cpu`、`VLLM_HOST_IP=127.0.0.1`、`VLLM_CPU_KVCACHE_SPACE=4` 后，直接调用 `app.services.nano_runtime.transcribe_local`，依次执行：

`baseline.json` 是在精度 `fp32` 下生成的，而 `build_nano_engine` 默认用 `bf16`。为了只比较新旧调用方式、不掺入精度差异，脚本在第一次调用前执行 `nano_engine.build_nano_engine = functools.partial(nano_engine.build_nano_engine, dtype="fp32")`（`_build_engine` 在函数内部导入，所以替换模块属性即可生效）。

1. 五条示例音频（`zh`、`en`、`yue`、`ja`、`ko`）各转写一次，与 `.superpowers/spike-cpu/baseline.json` 逐字对比。
2. 两个线程各调用 10 次、每次传入全部五段，共 100 个结果，按音频名与基线对比。
3. 杀掉 `VLLM::EngineCore` 子进程（本机沙箱里 `ps` 不可用，用 `pgrep -fl EngineCore` 找到进程号后 `kill -9`）后调用一次，确认在数秒内抛出 `EngineError`，且 `get_status()["available"]` 为 false。

- [ ] **Step 2: 运行**

Run: `cd .superpowers/spike-cpu && ./venv/bin/python verify_implementation.py`
Expected: 第 1 项 5 条全部一致；第 2 项不一致数不超过 2；第 3 项按要求报错。

- [ ] **Step 3: 运行全量测试与静态检查**

Run: `uv run pytest tests/ -q && uv run ruff check app scripts tests`
Expected: 全部 passed 或 skipped，ruff 无报错。

本任务不产生提交。

---

## 完成标准

- 任务 1 到 5 的提交全部完成，`uv run pytest tests/ -q` 全绿（GPU 用例在 Mac 上为 skipped）。
- 任务 6 的三项验证结果符合预期，并把结果（含不一致的具体文本）报告给用户。
- 提醒用户：生产机上执行 `make test-gpu` 和 `python scripts/preheat.py`；回退方式是换回旧镜像并把 `MAX_CONCURRENT_TASKS` 设为 1。
