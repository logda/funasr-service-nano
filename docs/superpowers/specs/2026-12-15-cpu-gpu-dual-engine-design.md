# CPU/GPU 双形态引擎：升级 vLLM 并支持 CPU 开发环境与 CPU 彩排包——设计文档

日期：2026-12-15
状态：待评审

## 1. 背景与目的

生产机在内网，传包麻烦。目前只有 Mac（Apple Silicon，无 NVIDIA 卡）和一台 32G 内存的
Ubuntu 服务器（无显卡）可用于传包前验证，而现有交付链路是"仅 GPU"：

- 引擎依赖 `requirements-gpu.txt` 固定 vLLM 0.13.0，Linux 轮子自带 CUDA 运行时，Mac 装不上；
- 镜像只有 `Dockerfile.gpu`，容器需要 NVIDIA 设备，无显卡机器起不来；
- 真实模型测试只有 `gpu` 标记，无 CUDA 环境全部 skip。

结果是打包脚本、镜像加载、compose、deploy.sh、`.env`、提交→转写→查询全链路，
都要到生产机首次部署才能验证。

目标：

1. 同一套代码、同一份依赖清单，在 CPU 和 GPU 上都能运行（由 `NANO_DEVICE` 决定）。
2. Mac 上能装 CPU 引擎依赖并起服务做快速调试。
3. 能产出 CPU 版离线包，在 Ubuntu 上走与生产相同的 `deploy.sh` 流程完成彩排。
4. GPU 包的产物与部署流程不变。

## 2. 为什么必须升级 vLLM

vLLM 的 x86 CPU **预编译轮子从 0.17.0 起才提供**（GitHub Release 资产，文件名含 `+cpu-`，
安装时配 `--torch-backend cpu`）。项目固定的 0.13.0 在 Linux x86 上只能源码编译 C++ 算子，
耗时不可控，不适合放进镜像构建。

0.13.0 之所以被固定，是因为 FunASR 当时要求 `numpy<2`，而 vLLM 0.14+ 经 OpenCV 4.13 要求
`numpy>=2`。经核查 FunASR `main` 分支现行 `setup.py`：numpy 约束已放开为 `numpy`
（注释说明已移除 `np.float`/`np.int` 等弃用别名，1.x/2.x 均可运行）。因此把 FunASR
一并升到 `main` 上的新提交后，numpy 不再是障碍。

## 3. 目标与非目标

**目标**

- 开发环境：`make install-cpu`（Mac/Linux 通用）装出可运行的 CPU 引擎；`make dev-cpu` 起服务。
- 测试：`make test-cpu` 用真实模型跑全链路冒烟（与 `make test-gpu` 对称）；Mac 上在本机 venv 运行，
  Ubuntu 彩排时在服务容器内运行（CPU 包自带测试，不依赖宿主机 Python 环境）。
- 打包：`make package FLAVOR=cpu|gpu` 产出两种离线包，`FLAVOR=gpu` 为默认值。
- 彩排：CPU 包在 Ubuntu 上 `./deploy.sh` 后 `/live`、`/ready` 通过，容器内 `-m cpu` 测试通过。

**非目标**

- CPU 版作为生产部署形态（不做 CPU 性能调优、容量规划、多实例压测）。
- Apple Silicon 的 Metal/MPS 加速。
- 修改 API 契约、任务层、说话人分离逻辑。

**反目标（出现即视为失败）**

- GPU 包的构建、部署、运行行为因本次改动发生非预期变化。
- 为了 CPU 路径，在业务代码里散落 `if cpu` 分支。

## 4. 约束

- 生产机 NVIDIA 驱动为 CUDA 12.2 级别（用户确认的最低要求），决定 vLLM 的可选范围：
  vLLM 0.32.0 是最后一个提供 CUDA 12.9 二进制的版本，之后的版本按 CUDA 13 构建并要求
  驱动支持 CUDA 13，排除。0.32.0 的 CUDA 12.9 构建在 12.2 驱动上依赖 CUDA 次版本兼容
  （驱动 ≥ 525 即可运行任意 12.x 构建的程序）；现行生产正是以 0.13.0（CUDA 12.8 构建）
  运行在该驱动上，属于同一条规则，因此可行。所有带 CPU 预编译轮子的版本（≥ 0.17.0）
  都是 CUDA 12.8/12.9 构建，没有更低的 CUDA 构建可选。
- 生产 GPU 行为在传包前无法实测，CPU 彩排只能覆盖逻辑链路。
- FunASR 的 Nano 模型只有 vLLM 推理路径（`fun_asr_nano/` 下无纯 transformers 推理），
  CPU 形态仍走 vLLM，不引入第二套推理实现。
- 服务层依赖仍由 `uv.lock` 锁定；引擎依赖继续走独立清单（不进 `pyproject.toml`）。

## 5. 方案

### 5.1 依赖版本

| 组件 | 现在 | 改为 |
|---|---|---|
| vLLM | 0.13.0 | **0.32.0**（CUDA 12.9 构建；上限由生产驱动决定，见下表） |
| torch / torchaudio / torchvision / torchcodec | 2.9.0 / 2.9.0 / 0.24.0 / 无 | vLLM 0.32.0 声明的版本：torch 2.13.0、torchaudio 2.11.0、torchvision 0.28.0、torchcodec≥0.14；GPU 用 CUDA 12.9 索引轮子，CPU 用 PyTorch CPU 索引轮子，版本号两边相同 |
| FunASR | `e42443f5`（2026-09-07） | `main` 提交 `8ec1a5d531f99dd87cb85fdce08e18a2bc695307`（2026-12）；选择时核对 §8 列出的内部名称仍然存在 |
| numpy | 由 FunASR 钉在 <2 | 随 vLLM 要求升到 2.x；`uv.lock` 中服务层 numpy 已是 2.5.5，无需改动 |

vLLM 版本与 CUDA 构建、CPU 轮子的对应关系（实施时以 vLLM 官方安装文档核对一次）：

| 生产驱动支持的 CUDA Version | 可选 vLLM | 说明 |
|---|---|---|
| 12.2（生产现状） | 0.32.0 | CUDA 12.x 次版本兼容；与现行 0.13.0（12.8 构建）运行在同一驱动上是同一规则 |
| ≥ 13.0 | 0.32.0 | 不追最新版，减少与 0.13.0 的跨度 |
| < 12.0 | 停止，重新评审 | 现行 0.13.0 也无法运行，与现状矛盾 |

CPU 轮子自 0.17.0 起提供，上述两档都满足。版本在实施第一步（§9 Spike 1）实测后才能最终
确定；若 0.32.0 在 CPU 上无法运行 Nano 模型，退到 0.17.x 系列的最新版本重跑 Spike 1，并记录原因。
0.17.x 仍不可用时停止实施，回到设计评审（见 §9）。

### 5.2 依赖清单拆分

```
requirements-engine.txt   # 两形态共用：funasr@git+<commit>、safetensors、tiktoken、websockets、regex、soundfile
requirements-gpu.txt      # vllm==X、torch/torchaudio/torchvision（CUDA 轮子）
requirements-cpu.txt      # 同上版本号，安装时指向 CPU 来源（见下）
```

`requirements-gpu.txt` 保留文件名（`tests/test_delivery.py` 以它为断言对象），
仅更新版本行并把共用项移到 `requirements-engine.txt`。

CPU 安装来源：

- Linux x86 与 macOS（Apple Silicon）：vLLM 0.32.0 的 GitHub Release 同时提供
  `vllm-0.32.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl` 与 `..._macosx_11_0_arm64.whl`，
  安装时配 `--torch-backend cpu`（torch 从 `https://download.pytorch.org/whl/cpu` 取）。
  Linux 运行前需将 `libiomp5.so` 加入 `LD_PRELOAD`。
- GPU：vLLM 走 PyPI，torch 三件套必须显式从 `https://download.pytorch.org/whl/cu129` 取，
  不能用 PyPI 默认轮子（默认可能是 CUDA 13 构建，生产驱动不支持）。

安装动作统一收口到脚本 `scripts/install_engine.sh cpu|gpu`，Makefile 与 Dockerfile 都调用它，
避免两处各写一份安装逻辑。

### 5.3 运行时：CPU 形态的默认值

新增配置 `NANO_DTYPE`，默认 `auto`：

| `NANO_DEVICE` | `auto` 解析为 | 原因 |
|---|---|---|
| `cuda:*` | `bf16` | 与现状一致 |
| `cpu` | `fp32` | macOS 的 vLLM CPU 只支持 FP32/FP16；现有 CPU 基线也是 fp32 生成的 |

`nano_runtime._build_engine()` 在构造引擎前调用一次 `_apply_engine_env()`：
当 `NANO_DEVICE` 以 `cpu` 开头时，为以下环境变量设置缺省值（已显式设置则不覆盖）：
`VLLM_CPU_KVCACHE_SPACE=4`、`VLLM_HOST_IP=127.0.0.1`、`TOKENIZERS_PARALLELISM=false`。
该函数必须在首次 import vLLM 之前执行（引擎模块本身已是懒 import，满足条件）。

这是本次改动中**唯一**一处按设备分支的业务代码；其余差异全部由依赖清单与部署文件承担。

### 5.4 镜像

`Dockerfile.gpu` 重命名为 `Dockerfile`，增加 `ARG ENGINE_FLAVOR=gpu`：

- 服务层依赖安装：不变。
- 引擎依赖安装：`COPY requirements-*.txt` 后执行 `install_engine.sh ${ENGINE_FLAVOR}`
  （离线模式：`--no-index --find-links wheels`，轮子目录按形态准备）。
- 构建期冒烟闸门：`import funasr, torch, torchaudio; find_spec('vllm')` 不变；CPU 形态追加
  定位 `libiomp5.so` 并写入 `ENV LD_PRELOAD`，同时 `ENV VLLM_CPU_KVCACHE_SPACE=4`、
  `VLLM_HOST_IP=127.0.0.1`。
- 预热、HEALTHCHECK、CMD：不变。

引用处同步改名：`.cnb.yml`、`.github/workflows/docker-image.yml`、`docker-compose.gpu.yml`
（仅 `dockerfile:` 一行）、`Makefile`、`tests/test_delivery.py`、`docs/architecture-design.md`。
CI 不传 `ENGINE_FLAVOR`，走默认 `gpu`，构建产物与现在相同。

CPU 形态额外执行（GPU 形态不执行，GPU 镜像内容不变）：`COPY tests/ tests/`，并安装
`pytest`、`httpx`（版本取自 `uv.lock` 的 dev 组）。测试在容器内访问
`http://localhost:8002` 的运行中服务，同时在进程内直接调用引擎做基线对比。

选择单一 Dockerfile 而不是复制一份 `Dockerfile.cpu`：GPU 镜像在传包前无法构建验证，
两份文件一旦漂移，问题只会在生产机暴露。

### 5.5 编排与部署脚本

- `docker-compose.gpu.yml`：仅把 `build.dockerfile` 的值从 `Dockerfile.gpu` 改为 `Dockerfile`，
  其余内容逐字不变（`tests/test_delivery.py` 钉住这一行的值与 NVIDIA 设备声明）。
- 新增 `docker-compose.cpu.yml`：与 GPU 版相同的 redis + nano-0 + 卷挂载，去掉
  `deploy.resources` 的 NVIDIA 设备声明与 `CUDA_VISIBLE_DEVICES`，增加 `NANO_DEVICE=cpu`。
- `deploy.sh` 由 Makefile 按 `FLAVOR` 生成：GPU 版内容与现在逐字相同；CPU 版把 compose
  文件名换成 `docker-compose.cpu.yml`，并在末尾多打印一行容器内测试命令：
  `docker compose -f docker-compose.cpu.yml exec nano-0 pytest tests/ -m cpu -v`。
- 离线包目录名：`asr-service-nano-<tag>`（gpu）/ `asr-service-nano-<tag>-cpu`（cpu），
  避免两种包在同一目录下混淆。包内 README 按形态生成对应说明。

### 5.6 Makefile

| 目标 | 行为 |
|---|---|
| `FLAVOR` | 新变量，默认 `gpu`；`build`、`package` 读取 |
| `build` | `docker build -f Dockerfile --build-arg ENGINE_FLAVOR=$(FLAVOR) ...`，CPU 形态镜像名加 `-cpu` 后缀 |
| `package` | 按 `FLAVOR` 生成对应 deploy.sh / README / compose；CPU 形态不需要 `docker pull redis` 以外的额外镜像 |
| `install-cpu` | `scripts/install_engine.sh cpu` 装进项目 `.venv`；`install` 目标改为 `uv sync --inexact`，避免下次同步时把引擎依赖卸掉 |
| `dev-cpu` | 以 `.env.cpu`（新增样例文件，`NANO_DEVICE=cpu`、`SPK_ENABLED=true`）启动热重载服务 |
| `test-cpu` | `pytest tests/ -m cpu -v` |

### 5.7 测试

- `tests/test_smoke_fullchain.py` 的 `pytestmark` 改为 `[pytest.mark.gpu, pytest.mark.cpu]`：
  `-m gpu` 在无 CUDA 时由 conftest 跳过（现状），`-m cpu` 由 `make test-cpu` 在设置
  `NANO_DEVICE=cpu` 后运行。新增标记 `cpu` 注册到 `pytest.ini`。
- 新增基线对比测试：5 语种示例音频**单条、串行**转写结果与 `tests/baselines/nano_cpu_baseline.json`
  逐字比对。基线文件由 Spike 1 用新版本 vLLM 在 **Ubuntu x86 的 CPU 镜像内**生成（彩排平台
  是验收平台），文件内记录生成平台（`machine`/`system`）。生成后人工过目与旧基线
  （`.superpowers/spike-cpu/baseline.json` 已入库为 `tests/baselines/nano_baseline_vllm0.13.0.json`，0.13.0 生成）的差异，确认无语义变化后提交。
  比对规则：运行平台与基线记录一致时，不一致即失败；平台不一致（如 Mac 开发机）时，
  不一致只打印警告并标记 `xfail`，原因是 ARM 与 x86 的浮点实现可能带来个别 token 差异。
  并发用例沿用现有"结果互不串扰"的断言，不要求跨平台逐字一致。
  旧基线是 0.13.0 生成的，不能直接沿用。
- `tests/test_delivery.py`：Dockerfile 路径改为 `Dockerfile`；新增断言——
  `ENGINE_FLAVOR` 默认值为 `gpu`、CPU 分支设置了 `LD_PRELOAD`、
  `docker-compose.cpu.yml` 不含 NVIDIA 设备声明、GPU compose 仍含。
- 新增 `tests/test_nano_runtime.py` 用例：`NANO_DEVICE=cpu` 时 `_apply_engine_env()`
  设置三个环境变量且不覆盖已有值；`cuda:0` 时不设置。`NANO_DTYPE=auto` 的解析用例加入
  `tests/test_config_schemas.py`。
- 单元测试与 API 契约测试不依赖引擎依赖，继续在无 torch 的 `.venv` 中可运行。

## 6. CPU 彩排流程（交付给使用者的操作）

```bash
# Mac（联网）
make install-cpu                      # 可选：本机调试
make package FLAVOR=cpu               # 产出 dist/asr-service-nano-<tag>-cpu.tar.gz
scp dist/asr-service-nano-<tag>-cpu.tar.gz  ubuntu:/opt/asr/
# 模型目录单独拷贝（Nano + fsmn-vad + CAM++，与生产一致）

# Ubuntu（可无外网，需 Docker + compose 插件）
tar xzf asr-service-nano-<tag>-cpu.tar.gz && cd asr-service-nano-<tag>-cpu
./deploy.sh
curl -fsS localhost:8002/live && curl -fsS localhost:8002/ready
# 在容器内或宿主机 venv 执行：pytest tests/ -m cpu -v
```

CPU 彩排覆盖：依赖安装、镜像构建与加载、compose 编排、Redis 任务层、`.env`、模型挂载、
API 全链路、说话人分离、文本输出与基线一致。

CPU 彩排**不覆盖**：bf16 精度下的文本表现、显存占用与 `GPU_MEMORY_UTILIZATION`、
GPU 吞吐、CUDA 特有的崩溃与超时行为。这四项仍以生产机首次部署为验收点。

## 7. 风险与应对

| 风险 | 应对 |
|---|---|
| vLLM 升级后 GPU 行为变化，传包前无法实测 | Spike 1 在 CPU 上对比新旧版本的文本输出；GPU 镜像除依赖版本外不改任何构建步骤；生产首次部署保留上一版镜像 tag 作为回滚点 |
| 0.32.0 的 CUDA 12.9 构建在 12.2 驱动上启动失败（次版本兼容例外） | 现行 0.13.0 的 12.8 构建已在同一驱动上运行，属同一规则，概率低；若生产首次部署报驱动版本不足，无更低 CUDA 构建可退，需回到设计评审（备选：生产机升级驱动） |
| FunASR `main` 的内部名称变化（`dtype_map`、`_resolve_vllm_dtype`、`prepare_vllm_model_dir`、`generate()` 调用形式） | 升级时逐项核对（2026-12-11 异步设计文档已列出清单）；Spike 1 跑通即为核对通过 |
| 新版 vLLM 的 macOS CPU 轮子无法运行 Nano 模型 | Mac 仅用于开发调试；失败时 Mac 退回"只跑单元测试"，彩排仍在 Ubuntu 完成 |
| GPU 侧误装 CUDA 13 构建的 torch | `install_engine.sh gpu` 固定 cu129 索引；Dockerfile GPU 形态构建期断言 `torch.version.cuda` 以 `12.9` 开头 |
| 新版 vLLM 的 `AsyncEngineArgs`/`AsyncLLM` 接口变化 | 由 Spike 1 暴露；适配改动限制在 `app/services/nano_engine.py` |
| `uv sync` 卸掉手工安装的引擎依赖 | `install` 目标改为 `--inexact` |

## 8. 需要升级时重新确认的 FunASR 内部名称

来自 2026-12-11 异步设计文档，升级 FunASR 提交时逐项核对：

- `funasr.models.fun_asr_nano.inference_vllm.FunASRNanoVLLM` 及其 `generate()` 调用
  `self.vllm_engine.generate(prompts, sampling_params, use_tqdm=...)` 的形式
- `dtype_map`、`_resolve_vllm_dtype`、`prepare_vllm_model_dir`
- 构造函数前几步对 `self.device`、`self.dtype`、`self.torch_dtype`、`self.model_dir` 的赋值顺序
- `_load_audio_components`、`_load_embedding_layer`

## 9. 实施前置验证（Spike，属于实施计划的第一阶段）

两个 Spike 写进实施计划的第一阶段，各带一个继续/停止判定；后续阶段的 vLLM 版本号
在计划中以变量出现，Spike 1 结束后回填本文档 §5.1。

**Spike 1（Mac，CPU）**：用 FunASR `8ec1a5d5` + vLLM 0.32.0（macOS arm64 CPU 轮子），运行
`scripts/verify_cpu_engine.py`（用产品代码跑 5 语种、并发、引擎崩溃）。
产出：新旧基线文本差异、是否需要适配 `nano_engine.py`。
继续条件：5 语种单条结果与旧基线语义一致（允许个别 token 差异，人工判断）、并发无串扰。
不通过则按 §5.1 退到 0.17.x 重跑；仍不通过则**只放弃"Mac 本机调试"这一目标**，
Mac 退回仅跑单元测试，Spike 2 继续在 Ubuntu 上验证。

**Spike 2（构建 amd64 CPU 镜像并运行）**：按 §5.4 构建 `ENGINE_FLAVOR=cpu` 镜像，
在 Ubuntu 上启动容器，确认 `/ready` 通过并在容器内生成基线文件。
产出：CPU 轮子在容器内可安装、`LD_PRELOAD` 路径正确、`nano_cpu_baseline.json`。
不通过则停止实施，回到设计评审：此时 Mac 与 Ubuntu 都无法运行 CPU 引擎，
"传包前验通"的目标需要换方案。

## 10. 文档同步

- `docs/architecture-design.md` §7.2 标题"仅 GPU，无 CPU 镜像"改为"GPU 生产镜像 + CPU 彩排镜像"，
  §7.1 补充 `docker-compose.cpu.yml`，依赖版本表更新。
- `.env.example` 增加 `NANO_DTYPE`，新增 `.env.cpu` 样例。
- 新增 `docs/cpu-rehearsal.md`：§6 的操作步骤与覆盖范围说明。
- 包内 README（`PACKAGE_README`）按形态生成。

## 11. 留给实施者决定

- `scripts/install_engine.sh` 的参数解析与错误提示写法。
- vLLM CPU 轮子的下载方式（`uv pip install <URL>` 或先 `curl` 到 `wheels/`）。
- `wheels/download.sh` 为 CPU 形态增加下载分支的具体组织方式。
- 基线文件的 JSON 结构（可沿用 spike 的 `baseline.json` 结构）。
