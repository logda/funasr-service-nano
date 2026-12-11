# Nano 引擎改为 vLLM 在线用法（AsyncLLM）——设计文档

- 日期：2026-12-11
- 状态：设计已逐节确认，待审阅
- 范围：`app/services/nano_runtime.py` 的 LLM 解码环节；接口、Redis 任务层、worker 不变

## 1. 背景与目标

### 1.1 现状与问题

服务每个实例起 `MAX_CONCURRENT_TASKS`（默认 2）个 worker 线程，共用一个引擎单例。引擎由 funasr 的 `AutoModelVLLM` 创建，内部使用 vLLM 的离线用法 `LLM.generate()`。

vLLM 的离线用法不是为多线程设计的：所有调用共用同一个请求队列和输出队列。两个线程同时调用时，会把对方的输出也取走。后果有三种：

- 报错 `list index out of range`（线上实际报的错）；
- 任务显示成功，但文本缺段或内容串到了别的任务；
- 调用永远不返回，任务一直停在“处理中”。

临时修复是加一把锁，让引擎调用串行执行。代价是同一时刻只有一个任务能用 GPU 解码。

### 1.2 目标

不同任务的音频段可以同时在 GPU 上解码，由 vLLM 自动合并成批计算，结果各自返回。

### 1.3 成功标准

1. 多个任务同时转写时，每个任务拿到的都是自己音频的结果，不报错、不串内容、不卡住。
2. 转写文本与改造前一致。允许极少数情况下有个别字不同，原因是模型在两个相近的词之间本来就不稳定，旧路径同样存在（见 §8）。
3. 字级时间戳在内部结果中可用。

## 2. 已确定的决策

| 事项 | 决定 | 理由 |
|---|---|---|
| 引擎形态 | 进程内 `AsyncLLM`，不拆成独立的 HTTP 服务 | 不改变离线交付形态，符合架构文档 §1.2 已定的“进程内 Python 库” |
| 回退开关 | 不保留。新镜像只有新路径 | 用户决定。回退方式是换回旧镜像并把 `MAX_CONCURRENT_TASKS` 设为 1 |
| 字级时间戳 | 保留对齐计算，并把字段接通 | 用户决定 |
| 实现方式 | 继承 funasr 的引擎类，只替换“创建引擎”这一步 | 改动最小，音频编码、提示词、解码、时间戳仍用 funasr 原有代码 |
| 调用时限 | 按段数计算时限，超时后中止请求 | 引擎调用原本没有时限，卡住时任务会永远停在“处理中” |

## 3. 不在本次范围内

- 接口的请求和返回格式。
- 请求不传 `language` 时提示词为“语音转写成auto”的问题。本次原样保留，以保证改造前后文本可直接对比；验证完新引擎后单独处理。
- 引擎崩溃后的自动恢复。崩溃后仍需重启实例，与现状一致。
- 服务关闭时显式关闭引擎。沿用 vLLM 自己的退出清理，与现状一致。
- 限制同时进行音频编码的数量。原因见 §8。

## 4. 设计

### 4.1 新增文件 `app/services/nano_engine.py`

该文件包含三部分。文件顶部不导入 vLLM 和 funasr，这两者在函数内部导入，保证 Mac 上的常规测试可以不安装它们。

**常驻线程 `_LoopThread`**

- 创建时启动一个后台线程，线程里运行一个 asyncio 事件循环，持续运行。
- 提供两个方法：
  - `call_sync(fn)`：在这个线程里执行一个普通函数并等待结果，用于创建引擎。
  - `run(coro, timeout)`：在这个线程里执行一个协程并等待结果，超时抛 `TimeoutError`。
- 全进程只有一个实例，通过 `get_loop()` 获取。线程是守护线程。

**转接头 `AsyncEngineAdapter`**

对外接口与离线用法相同：`generate(prompts, sampling_params, use_tqdm=False)`，返回值顺序与输入顺序一致。

内部流程：

1. 为每个 prompt 分配一个进程内唯一的请求编号，格式为 `nano-<进程号>-<递增序号>`。
2. 在事件循环上并发提交所有请求，逐个读取输出直到结束，取最后一个输出。
3. 整体时限为 `max(120, 段数 × ENGINE_TIMEOUT_PER_SEGMENT_SEC)` 秒，用 `asyncio.wait_for` 控制。
4. 超时后先调用引擎的中止接口取消这些请求，再抛出 `TimeoutError`。中止调用本身出错时不掩盖超时。
5. `run` 的等待时间比时限多 30 秒，作为第二道保险。
6. 任何其他异常原样抛出，不做包装。

**引擎子类 `NanoAsyncEngine`**

继承 `funasr.models.fun_asr_nano.inference_vllm.FunASRNanoVLLM`，只重写构造函数，不重写 `generate()`。

构造参数：`model_dir`、`device`、`gpu_memory_utilization`、`tensor_parallel_size`、`max_model_len`。精度沿用父类默认值。

构造步骤：

1. 设置 `device`、`dtype`、`torch_dtype`、`model_dir`，与父类构造函数的前几行一致。`torch_dtype` 取 funasr 模块里的 `dtype_map`。
2. 调用 funasr 的 `prepare_vllm_model_dir(model_dir)` 得到 vLLM 用的模型目录。
3. 调用父类的 `_load_audio_components(model_dir)` 加载音频编码器、适配器、对齐部件。
4. 用 `AsyncEngineArgs` 构造参数：`enable_prompt_embeds=True`、`model`、`tensor_parallel_size`、`gpu_memory_utilization`、`max_model_len`、`dtype`（经 funasr 的 `_resolve_vllm_dtype` 转换）、`trust_remote_code=True`。
5. 通过 `get_loop().call_sync(...)` 在常驻线程里调用 `AsyncLLM.from_engine_args(args)` 创建引擎。
6. 分词器取 `engine.tokenizer`，调用父类的 `_load_embedding_layer(model_dir)`。
7. 把 `self.vllm_engine` 设为 `AsyncEngineAdapter` 的实例。

父类的 `generate()` 会调用 `self.vllm_engine.generate(prompts, sampling_params, use_tqdm=...)`，于是自动走新路径。

### 4.2 `nano_runtime.py` 的改动

**创建引擎**

`_build_engine()` 改为直接构造 `NanoAsyncEngine`，参数取自现有配置。不再经过 `AutoModelVLLM`。

**调用引擎**

删除 `_generate_lock` 及注释。`engine.generate(...)` 不再包在锁里。捕获到 `TimeoutError` 时抛 `EngineError("推理超时")`，其他异常照旧抛 `EngineError("推理失败: ...")`。两者都属于可重试错误。

**字级时间戳**

新增函数，把 funasr 返回的 `timestamps` 转成毫秒对：

- 输入是字典列表，每个字典含 `token`、`start_time`、`end_time`、`score`，时间单位是秒。
- 每个字转成一对整数：`round(start_time × 1000)`、`round(end_time × 1000)`。
- 通过现有的 `offset_timestamps` 加上该段在整段音频中的起始位置。
- 以下任一情况返回空列表：`TIMESTAMP_ENABLED` 为 false；结果里没有 `timestamps`；列表里有任何一条缺少时间或时间不是数字（整段降级为空）。

`transcribe_local` 中组装每段结果时，用这个函数的结果填充 `timestamp` 字段。不再读取 `timestamp` 这个键。

**`/health` 的 `timestamp_available`**

引擎创建成功后，按引擎是否同时具备 `ctc_decoder` 和 `ctc_tokenizer` 两个部件来记录“对齐能力是否可用”。`get_status()` 返回 `TIMESTAMP_ENABLED` 与该标记的逻辑与。

### 4.3 配置

新增一项：

| 配置项 | 默认值 | 含义 |
|---|---|---|
| `ENGINE_TIMEOUT_PER_SEGMENT_SEC` | 60 | 每段音频允许等待的秒数，用于计算一次引擎调用的时限 |

时限下限 120 秒是代码里的常量，不做成配置。

`.env.example` 与 `config.py` 中补充说明：默认值按“远大于单段正常耗时”留余量，应在生产机观察后调整。

`MAX_CONCURRENT_TASKS` 的注释补充一句：不建议设得很大，同时进行的音频编码数量等于这个值。

## 5. 对 funasr 内部结构的依赖

`NanoAsyncEngine` 使用了 funasr 以下非公开的名称：

| 名称 | 用途 |
|---|---|
| `FunASRNanoVLLM` 的构造流程 | 子类照搬其前几行 |
| `dtype_map`、`_resolve_vllm_dtype`、`prepare_vllm_model_dir` | 与父类保持相同的精度处理和模型目录处理 |
| `_load_audio_components`、`_load_embedding_layer` | 加载音频部件和词向量层 |
| `generate()` 内部调用 `self.vllm_engine.generate(prompts, sampling_params, use_tqdm=...)` | 转接头依赖这个调用形式 |
| `ctc_decoder`、`ctc_tokenizer` 属性 | 判断对齐能力 |
| 结果中的 `timestamps` 字段及其格式 | 时间戳转换 |

funasr 的版本已固定在 `requirements-gpu.txt` 的一个提交上。升级 funasr 时需要重新确认这些名称。

## 6. 测试

### 6.1 Mac 常规测试（假引擎，不依赖 GPU）

新增 `tests/test_nano_engine.py`，用假引擎测试转接头：

| 用例 | 通过标准 |
|---|---|
| 并发提交、保持顺序 | 多个线程同时调用 `generate`，每个调用拿回的结果与自己的输入一一对应 |
| 超时 | 抛 `TimeoutError`，并调用了假引擎的中止接口，参数是这次请求的全部编号 |
| 中止接口出错 | 仍然抛 `TimeoutError` |
| 其他异常 | 原样抛出 |
| 请求编号 | 同一进程内不重复 |

修改 `tests/test_nano_runtime.py`：

| 用例 | 通过标准 |
|---|---|
| 原并发用例 | 改为断言：允许同时进入引擎（移除“同一时刻只有一个”的断言），且各任务结果正确 |
| 时间戳转换 | 秒转毫秒并回加偏移；缺字段返回空；开关关闭返回空 |
| 超时 | 引擎抛 `TimeoutError` 时，对外抛 `EngineError`，信息含“推理超时” |
| `/health` | 假引擎缺少对齐部件时，`timestamp_available` 为 false |

### 6.2 Mac 真实引擎验证（一次性脚本，不进测试集）

实现完成后，用 `.superpowers/spike-cpu/` 里的环境重跑探测：五条示例音频对比基线、两个任务并发共 100 个结果、超时与中止、引擎子进程崩溃。

### 6.3 生产机 GPU 验证

`tests/test_smoke_fullchain.py` 增加一个用例：两个线程同时转写不同音频，其中一个带热词，断言各自文本非空且互不相同。

同时修正示例音频路径（仓库里没有任何步骤会生成 `asr_example.wav`，模型包的 `example/` 下只有 `zh.mp3` 等五个文件）：

- `tests/test_smoke_fullchain.py` 现有用例指向 `example/asr_example.wav`，因此一直被跳过。改为使用 `example/zh.mp3`。
- `scripts/preheat.py` 的示例推理也指向 `example/asr_example.wav`，因此目标机上的推理预热一直被跳过。改为使用 `example/zh.mp3`。

执行命令：`make test-gpu`。首次部署时同时观察速度、显存占用、单段耗时，据此调整 `ENGINE_TIMEOUT_PER_SEGMENT_SEC`。

目标机预热命令 `python scripts/preheat.py` 修正路径后，会真正执行一次示例转写。

## 7. 文档改动

- `docs/architecture-design.md`：
  - 改正三处“多 worker 线程并发调用 `generate()`，vLLM 连续批处理合并”的描述，说明改为 `AsyncLLM` 在线用法后才成立。
  - 把 vLLM 版本号从 0.19.1 改为 0.13.0。
- `docs/api-design.md` 不改：字级时间戳仍只在内部结果中，接口不返回。

## 8. 已知局限与风险

| 项 | 说明 |
|---|---|
| GPU 上未验证 | 探测全部在 Mac 的 CPU 上完成。GPU 上的速度、显存、bf16 精度下的文本表现，只能在生产机首次部署时确认 |
| 文本偶发差异 | 同一段音频偶尔会有一个字不同（“开饭”与“开放”），旧路径单独转写时同样出现。属于模型在近似词之间的不稳定 |
| 并发数量 | 探测中 30 个请求同时做音频编码时，CPU 被拖垮，5 分钟内没有一条完成；8 个并发正常。音频编码与等待解码在同一段 funasr 代码里，无法只限制前者，因此不设额外上限，实际约束是 `MAX_CONCURRENT_TASKS` |
| 依赖 funasr 内部结构 | 见 §5 |
| 引擎崩溃 | 需要重启实例才能恢复，与现状一致 |
| 关闭时间戳仍有开销 | `TIMESTAMP_ENABLED=false` 时，funasr 仍会做对齐计算，只是结果被丢弃 |

## 9. 探测证据摘要

环境：Mac（Apple 芯片，CPU），vLLM 0.13.0 从源码构建的 CPU 版，funasr 与生产镜像同一提交，torch 2.9.0。

| 验证项 | 结果 |
|---|---|
| 离线引擎基线 | 五条示例音频均可转写 |
| `AsyncLLM` 串行转写 | 五条文本与基线逐字一致 |
| `AsyncLLM` 五路并发 | 五条文本与基线逐字一致 |
| `AsyncLLM` 一次调用五段 | 五段文本与基线逐字一致 |
| `AsyncLLM` 两个任务并发，共 100 个结果 | 99 个与基线一致，1 个“开饭”变为“开放” |
| 旧路径单独转写同一段六次 | 五次“开饭”，一次“开放” |
| 离线引擎两个线程同时调用 | 第一轮即报错，引擎收到损坏的数据，随后卡死 |
| 离线引擎加锁，两个线程调用 20 轮 | 20 轮全部正确 |
| 超时 0.5 秒 | 1.2 秒后返回超时，之后引擎正常，文本正确 |
| 杀掉引擎子进程 | 0.6 秒后报错，没有卡住 |
