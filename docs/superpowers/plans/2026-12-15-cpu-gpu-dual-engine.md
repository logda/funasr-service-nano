# CPU/GPU 双形态引擎实施计划（升级 vLLM 0.32.0 + CPU 开发环境 + CPU 彩排包）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 同一套代码在 CPU 与 GPU 上都能运行；Mac 可装 CPU 引擎做调试；`make package FLAVOR=cpu` 产出可在无显卡 Ubuntu 上走完 `deploy.sh` 的彩排包；GPU 交付物除依赖版本外不变。

**Architecture:** 引擎本身已设备无关（vLLM 无 CUDA 时自动落 CPU），改动集中在三处：运行时按 `NANO_DEVICE` 套用 CPU 默认值（唯一一处设备分支）；依赖清单拆成共用 + GPU + CPU 三份并由 `scripts/install_engine.sh` 统一安装；单一 `Dockerfile` 以 `ENGINE_FLAVOR` 切换，配 `docker-compose.cpu.yml` 与按形态生成的 `deploy.sh`。

**Tech Stack:** Python 3.12、FastAPI、vLLM 0.32.0（CPU 轮子 / CUDA 12.9 构建）、torch 2.13.0、FunASR `8ec1a5d5`、uv、Docker BuildKit、docker compose、pytest。

**Spec:** `docs/superpowers/specs/2026-12-15-cpu-gpu-dual-engine-design.md`

## Global Constraints

- vLLM 固定 `0.32.0`；torch `2.13.0`、torchaudio `2.11.0`、torchvision `0.28.0`、torchcodec `>=0.14`（vLLM 0.32.0 声明的版本）；FunASR 固定提交 `8ec1a5d531f99dd87cb85fdce08e18a2bc695307`。GPU 与 CPU 的 torch 版本号必须相同。
- GPU 的 torch 三件套只能从 `https://download.pytorch.org/whl/cu129` 安装；禁止 PyPI 默认轮子。CPU 的 vLLM 轮子固定为 GitHub Release `v0.32.0` 下文件名含 `+cpu-` 的 x86_64 / arm64 轮子。
- 生产驱动为 CUDA 12.2 级别；任何依赖不得要求 CUDA 13。
- `GPU 形态`的镜像内容、`docker-compose.gpu.yml`（除 `dockerfile:` 一行）、GPU 版 `deploy.sh` 文本保持不变，由 `tests/test_delivery.py` 钉住。
- 业务代码中按设备分支只允许出现在 `nano_runtime.apply_engine_env()` 与 `nano_runtime.resolve_dtype()`。
- 引擎依赖不进 `pyproject.toml`/`uv.lock`；`app/` 顶层不得 import torch/funasr/vllm（保持 Mac 无引擎依赖可跑单测）。
- 代码风格：`uv run ruff check app scripts tests` 零警告（规则 E/F/I，行宽 100）；中文注释与既有代码一致。

## Review Focus

1. **用户已显式设置 `VLLM_CPU_KVCACHE_SPACE`**：`apply_engine_env("cpu")` 不得覆盖，只补缺省值（Task 2 测试覆盖）。
2. **`NANO_DTYPE` 配置了非法值**（如 `"int8"`）：服务启动即报错，而不是把非法值传给 vLLM 后在引擎初始化时才失败（Task 2 测试覆盖）。
3. **GPU 形态误装 CUDA 13 构建的 torch**：镜像构建期断言失败，不能把问题带到生产机（Task 4 构建步骤覆盖）。
4. **离线安装目录缺少 CPU 轮子**：`install_engine.sh cpu --offline <dir>` 以非零退出并指出缺失文件，而不是静默回退联网或装到一半失败（Task 3 验证步骤覆盖）。
5. **基线文件尚未生成**：`-m cpu` 的基线测试应 skip 并给出原因，不能在未比对的情况下"通过"（Task 6 测试覆盖）。

---

### Task 1: Spike——在 Mac CPU 上验证新依赖栈（继续/停止门）

**Files:**
- Create（临时，不入库）: `.superpowers/spike-cpu/venv2/`
- Modify: `docs/superpowers/specs/2026-12-15-cpu-gpu-dual-engine-design.md`（§5.1 回填结果）

**Interfaces:**
- Produces: 结论写入 spec §5.1 末尾一段"Spike 1 结果"：版本是否确认、`nano_engine.py` 是否需要适配（如需要，具体名称变化写清楚，Task 2 据此实施）。

- [ ] **Step 0: 准备模型（仓库不含 models/）**

Run: `test -d models/FunAudioLLM/Fun-ASR-Nano-2512/model.pt || uv run python scripts/download_models.py`
Expected: `models/FunAudioLLM/...`、`models/iic/speech_fsmn_vad_...`、`models/iic/speech_campplus_...` 均存在。

- [ ] **Step 1: 建临时环境并安装新栈**

```bash
cd "$(git rev-parse --show-toplevel)"
uv venv .superpowers/spike-cpu/venv2 --python 3.12
PY=.superpowers/spike-cpu/venv2/bin/python
IDX=https://mirrors.aliyun.com/pypi/simple
uv pip install --python $PY --index-url $IDX -r <(uv export --frozen --no-dev --no-emit-project -o -)
uv pip install --python $PY --index-url $IDX \
  "funasr @ git+https://github.com/modelscope/FunASR.git@8ec1a5d531f99dd87cb85fdce08e18a2bc695307" \
  safetensors tiktoken websockets regex soundfile pytest httpx fakeredis[lua]
VLLM_WHL=https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl
uv pip install --python $PY "$VLLM_WHL" --torch-backend cpu --index-url $IDX \
  || uv pip install --python $PY "$VLLM_WHL" --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy first-index --index-url $IDX
$PY -c "import vllm, torch, funasr, numpy; print(vllm.__version__, torch.__version__, numpy.__version__)"
```

Expected: 打印 `0.32.0 2.13.0 2.x`。

- [ ] **Step 2: 核对 FunASR 新提交的内部名称（spec §8）**

Run: `grep -n "dtype_map\|_resolve_vllm_dtype\|prepare_vllm_model_dir\|_load_audio_components\|_load_embedding_layer\|enable_prompt_embeds" .superpowers/spike-cpu/venv2/lib/python3.12/site-packages/funasr/models/fun_asr_nano/inference_vllm.py`
Expected: 六个名称全部出现；`generate()` 内仍以 `self.vllm_engine.generate(prompts, sampling_params, use_tqdm=...)` 调用。任一缺失 → 记录到 spec §5.1，Task 2 需同步适配 `nano_engine.py`。

- [ ] **Step 3: 用产品代码跑 5 语种 / 并发 / 超时中止**

Run: `PYTHONPATH=. .superpowers/spike-cpu/venv2/bin/python scripts/verify_cpu_engine.py`
Expected: 退出码 0；输出含 `引擎可用 ok`、五条 `单条 <lang> ok`、`并发不一致数不超过 2 ok`、`崩溃后 /health 报告不可用 ok`；结果文件 `verify-cpu-engine.json` 的 `unexpected` 为空。

- [ ] **Step 4: 记录结果并判定**

- 退出码 0 → 版本确认，继续 Task 2。
- 退出码 1 且 `unexpected` **只含** `单条 <lang>` 文本差异 → 把 got/expected 逐条写入 spec §5.1 末尾"Spike 1 结果"，标注"待人工判断"，继续 Task 2（文本差异由用户在评审时判断）。
- 其他不符合项（引擎不可用、并发串扰、崩溃后不报错）→ 按 spec §5.1 换 vLLM 0.17.x 最新版（torch 版本以其 PyPI 元数据为准）重跑 Step 1–3；仍不通过 → 停止，向用户汇报。

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-12-15-cpu-gpu-dual-engine-design.md
git commit -m "docs: record spike result for vLLM 0.32.0 CPU stack"
```

---

### Task 2: 运行时——`NANO_DTYPE` 与 CPU 环境默认值

**Files:**
- Modify: `app/core/config.py`
- Modify: `app/services/nano_runtime.py`
- Modify: `app/services/nano_engine.py`（仅当 Task 1 Step 2 发现名称变化）
- Modify: `.env.example`
- Test: `tests/test_config_schemas.py`、`tests/test_nano_runtime.py`

**Interfaces:**
- Produces:
  - `settings.NANO_DTYPE: str = "auto"`，取值 `{"auto", "bf16", "fp16", "fp32"}`，其他值抛 `ValidationError`
  - `nano_runtime.resolve_dtype(device: str, dtype: str) -> str`：`dtype != "auto"` 原样返回；否则 `device.startswith("cuda")` → `"bf16"`，其余 → `"fp32"`
  - `nano_runtime.apply_engine_env(device: str) -> dict[str, str]`：`device.startswith("cpu")` 时对 `VLLM_CPU_KVCACHE_SPACE="4"`、`VLLM_HOST_IP="127.0.0.1"`、`TOKENIZERS_PARALLELISM="false"` 执行 setdefault 并返回三键的最终值；否则返回 `{}`
  - `_build_engine()` 开头调用 `apply_engine_env(settings.NANO_DEVICE)`，并以 `dtype=resolve_dtype(settings.NANO_DEVICE, settings.NANO_DTYPE)` 传给 `build_nano_engine`

- [ ] **Step 1: 写失败测试**

`tests/test_config_schemas.py` 追加：

```python
def test_settings_nano_dtype_default_and_validation():
    s = Settings(_env_file=None)
    assert s.NANO_DTYPE == "auto"
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Settings(_env_file=None, NANO_DTYPE="int8")
```

`tests/test_nano_runtime.py` 追加：

```python
def test_resolve_dtype():
    assert resolve_dtype("cuda:0", "auto") == "bf16"
    assert resolve_dtype("cpu", "auto") == "fp32"
    assert resolve_dtype("cpu", "bf16") == "bf16"
    assert resolve_dtype("cuda:1", "fp16") == "fp16"


def test_apply_engine_env_cpu_sets_defaults_without_override(monkeypatch):
    for k in ("VLLM_CPU_KVCACHE_SPACE", "VLLM_HOST_IP", "TOKENIZERS_PARALLELISM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VLLM_CPU_KVCACHE_SPACE", "8")
    applied = apply_engine_env("cpu")
    assert applied == {"VLLM_CPU_KVCACHE_SPACE": "8", "VLLM_HOST_IP": "127.0.0.1", "TOKENIZERS_PARALLELISM": "false"}
    assert os.environ["VLLM_HOST_IP"] == "127.0.0.1"


def test_apply_engine_env_cuda_noop(monkeypatch):
    for k in ("VLLM_CPU_KVCACHE_SPACE", "VLLM_HOST_IP", "TOKENIZERS_PARALLELISM"):
        monkeypatch.delenv(k, raising=False)
    assert apply_engine_env("cuda:0") == {}
    assert "VLLM_HOST_IP" not in os.environ
```

- [ ] **Step 2: 确认失败**

Run: `uv run pytest tests/test_config_schemas.py::test_settings_nano_dtype_default_and_validation tests/test_nano_runtime.py -k "resolve_dtype or apply_engine_env" -v`
Expected: FAIL（`AttributeError: NANO_DTYPE` / `ImportError: resolve_dtype`）

- [ ] **Step 3: 实现**

`config.py`：在 `ENGINE_TIMEOUT_PER_SEGMENT_SEC` 之后加 `NANO_DTYPE` 字段与 `field_validator("NANO_DTYPE")`（取值集合校验）。`nano_runtime.py`：在 `_local_model_dir` 之前定义 `resolve_dtype`、`apply_engine_env`（`import os`），`_build_engine` 按 Interfaces 调用。`.env.example` 在 `GPU_MEMORY_UTILIZATION` 前加注释与 `NANO_DTYPE=auto`。

- [ ] **Step 4: 通过并回归**

Run: `uv run pytest tests/ -q && uv run ruff check app tests`
Expected: 全部 PASS（GPU 用例 skip），ruff 零警告。

- [ ] **Step 5: Commit**

```bash
git add app/core/config.py app/services/nano_runtime.py .env.example tests/test_config_schemas.py tests/test_nano_runtime.py
git commit -m "feat: add NANO_DTYPE and CPU engine env defaults"
```

---

### Task 3: 依赖清单、安装脚本与 Makefile 开发目标

**Files:**
- Create: `requirements-engine.txt`、`requirements-cpu.txt`、`scripts/install_engine.sh`
- Modify: `requirements-gpu.txt`、`Makefile`、`.gitignore`（忽略 `.env.cpu`）
- Create: `.env.cpu.example`
- Test: `tests/test_delivery.py`

**Interfaces:**
- Produces: `scripts/install_engine.sh <cpu|gpu> [--offline <wheels_dir>] [--python <path>]`，默认 `--python .venv/bin/python`，默认 PyPI 源 `https://mirrors.aliyun.com/pypi/simple`；成功退出 0，缺轮子/安装失败非零退出
- Produces: Makefile 目标 `install-cpu`、`dev-cpu`、`test-cpu`；`install` 改为 `uv sync --inexact`

- [ ] **Step 1: 写失败测试**

`tests/test_delivery.py` 追加：

```python
REQ = Path(__file__).resolve().parents[1]


def test_engine_requirements_split_consistent():
    gpu = (REQ / "requirements-gpu.txt").read_text()
    cpu = (REQ / "requirements-cpu.txt").read_text()
    common = (REQ / "requirements-engine.txt").read_text()
    for pin in ("vllm==0.32.0", "torch==2.13.0", "torchaudio==2.11.0", "torchvision==0.28.0"):
        assert pin in gpu and pin in cpu
    assert "torchcodec>=0.14" in gpu and "torchcodec>=0.14" in cpu
    assert "funasr @ git+" in common and "8ec1a5d531f99dd87cb85fdce08e18a2bc695307" in common
    assert "funasr" not in gpu and "funasr" not in cpu
    assert "numpy<2" not in common


def test_install_script_pins_cuda_129_for_gpu():
    text = (REQ / "scripts" / "install_engine.sh").read_text()
    assert "https://download.pytorch.org/whl/cu129" in text
    assert "--no-index" in text and "--find-links" in text
    assert "uv pip install --python" in text


def test_makefile_install_is_inexact_and_has_cpu_targets():
    text = (REQ / "Makefile").read_text()
    assert "uv sync --inexact" in text
    for target in ("install-cpu:", "dev-cpu:", "test-cpu:"):
        assert target in text
    assert "NANO_DEVICE=cpu" in text.split("test-cpu:")[1].split("\n\n")[0]
```

- [ ] **Step 2: 确认失败**

Run: `uv run pytest tests/test_delivery.py -k "engine_requirements or install_script or makefile_install" -v`
Expected: FAIL（文件不存在）

- [ ] **Step 3: 写清单与脚本**

`requirements-engine.txt`：`funasr @ git+...@8ec1a5d5...`、`safetensors`、`tiktoken`、`websockets`、`regex`、`soundfile`，头注释说明两形态共用。
`requirements-gpu.txt` / `requirements-cpu.txt`：四个 torch 系 pin + `vllm==0.32.0`（CPU 文件注释说明 vLLM 实际从 Release 轮子安装，此 pin 供 uv 校验版本）。
`install_engine.sh`（`set -euo pipefail`）：
- 在线 `cpu`：`uv pip install --python "$PY" "$VLLM_CPU_WHEEL" --torch-backend cpu --index-url "$IDX"`（不识别该参数时回退 `--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy first-index`），再 `-r requirements-cpu.txt -r requirements-engine.txt`；`VLLM_CPU_WHEEL` 按 `uname -m` 选 x86_64 / arm64 轮子 URL。
- 在线 `gpu`：先 `uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu129 torch==2.13.0 torchaudio==2.11.0 torchvision==0.28.0`，再 `-r requirements-gpu.txt -r requirements-engine.txt`。
- `--offline <dir>`：先逐个检查 `requirements-<flavor>.txt` 中 torch 系与 vllm 的轮子是否存在于目录（`ls <dir> | grep -E "^<pkg>-<ver>"`），缺失则 `echo "缺少轮子: <pkg>-<ver>" >&2; exit 2`；随后剔除 `requirements-engine.txt` 中的 `git+` 行（funasr 以预打包 wheel 形式在目录中），`uv pip install --python "$PY" --no-index --find-links "$dir" -r ... funasr`。

- [ ] **Step 4: Makefile 目标**

`install:` 改 `$(UV) sync --inexact`；新增：

```make
.PHONY: install-cpu dev-cpu test-cpu
install-cpu: ## 在 .venv 安装 CPU 引擎（Mac/Linux；vLLM CPU 轮子 + CPU 版 torch）
	test -x $(VENV_PY) || $(MAKE) install
	bash scripts/install_engine.sh cpu --python $(VENV_PY)

dev-cpu: ## 以 .env.cpu 启动开发服务器（CPU 引擎）
	test -f .env.cpu || cp .env.cpu.example .env.cpu
	$(VENV_PY) -m uvicorn $(APP_MODULE) $(UVICORN_FLAGS) $(DEV_FLAGS) --env-file .env.cpu

test-cpu: ## 真实引擎冒烟（CPU；需 make install-cpu 与 ./models）
	NANO_DEVICE=cpu $(VENV_PY) -m pytest tests/ -m cpu -v
```

`.env.cpu.example`：复制 `.env.example`，改 `NANO_DEVICE=cpu`，其余不变。

- [ ] **Step 5: 通过测试，并在 Mac 上实装验证**

Run: `uv run pytest tests/test_delivery.py -v && uv run ruff check scripts`
Run: `make install-cpu && .venv/bin/python -c "import vllm, torch, funasr; print(vllm.__version__, torch.__version__)"`
Expected: 测试 PASS；打印 `0.32.0 2.13.0`。
Run: `make install && .venv/bin/python -c "import vllm"`
Expected: `uv sync --inexact` 后 vllm 仍在。
Run: `bash scripts/install_engine.sh cpu --offline /tmp/empty-wheels --python .venv/bin/python; echo "exit=$?"`
Expected: 非零退出，stderr 含 `缺少轮子: `。

- [ ] **Step 6: Commit**

```bash
git add requirements-engine.txt requirements-gpu.txt requirements-cpu.txt scripts/install_engine.sh Makefile .env.cpu.example .gitignore tests/test_delivery.py
git commit -m "build: split engine requirements and add install_engine.sh with cpu flavor"
```

---

### Task 4: 单一 Dockerfile 支持 `ENGINE_FLAVOR`

**Files:**
- Rename: `Dockerfile.gpu` → `Dockerfile`
- Modify: `Dockerfile`、`docker-compose.gpu.yml`（仅 `dockerfile:` 一行）、`.cnb.yml`、`.github/workflows/docker-image.yml`、`Makefile`（`DOCKERFILE` 变量）、`tests/test_delivery.py`

**Interfaces:**
- Consumes: `scripts/install_engine.sh <flavor> [--offline <dir>]`（Task 3）
- Produces: `docker build -f Dockerfile --build-arg ENGINE_FLAVOR=cpu|gpu`（默认 `gpu`）；CPU 镜像额外含 `/app/tests/`、pytest、httpx 与入口脚本 `/app/entrypoint-cpu.sh`（导出 `LD_PRELOAD=<venv>/torch/lib/libiomp5.so`、`VLLM_CPU_KVCACHE_SPACE`、`VLLM_HOST_IP` 后 `exec "$@"`）；GPU 镜像内容不变

- [ ] **Step 1: 改静态断言为失败状态**

`tests/test_delivery.py`：`DOCKERFILE` 路径改为 `Dockerfile`；`test_gpu_deps_install_into_service_venv` 中 `>= 2` 的计数断言改为断言 `install_engine.sh ${ENGINE_FLAVOR}` 出现；追加：

```python
def test_dockerfile_flavor_defaults_to_gpu_and_gates_cuda():
    text = DOCKERFILE.read_text()
    assert "ARG ENGINE_FLAVOR=gpu" in text
    assert 'torch.version.cuda.startswith("12.9")' in text  # GPU 形态构建期断言


def test_dockerfile_cpu_branch_adds_tests_and_iomp_entrypoint_only():
    text = DOCKERFILE.read_text()
    head, cpu_block = text.split('"${ENGINE_FLAVOR}" = "cpu"', 1)
    assert "cp -R tests /app/tests" in cpu_block
    assert "export LD_PRELOAD=/app/.venv/lib/python3.12/site-packages/torch/lib/libiomp5.so" in cpu_block
    assert "entrypoint-cpu.sh" in cpu_block
    assert "LD_PRELOAD" not in head  # GPU 镜像不设置 LD_PRELOAD
    cmd = [ln for ln in text.splitlines() if ln.startswith("CMD")][0]
    assert "entrypoint-cpu.sh" in cmd and "${PORT:-8002}" in cmd


def test_compose_gpu_only_dockerfile_line_changed():
    text = COMPOSE.read_text()
    assert "dockerfile: Dockerfile" in text and "Dockerfile.gpu" not in text
    assert "driver: nvidia" in text and "capabilities: [gpu]" in text
    assert "CUDA_VISIBLE_DEVICES" in text
```

- [ ] **Step 2: 确认失败**

Run: `uv run pytest tests/test_delivery.py -v`
Expected: 新增三项 FAIL；原 `DOCKERFILE` 路径相关项 FAIL（`Dockerfile.gpu` 已改名后）。

- [ ] **Step 3: `git mv Dockerfile.gpu Dockerfile` 并改造**

- `ARG UV_INDEX_URL` 之后增加 `ARG ENGINE_FLAVOR=gpu`。
- `COPY requirements-gpu.txt` 一行改为 `COPY requirements-*.txt scripts/install_engine.sh ./`（保持后续 `COPY scripts/ ./scripts/` 不变）。
- 原引擎依赖 `RUN if ls wheels/*.whl ...` 整段替换为：
  - `RUN if [ "$(ls wheels/*.whl 2>/dev/null)" ]; then bash scripts/install_engine.sh ${ENGINE_FLAVOR} --offline wheels --python /app/.venv/bin/python; else bash scripts/install_engine.sh ${ENGINE_FLAVOR} --python /app/.venv/bin/python; fi`
- GPU 构建期断言（紧跟冒烟闸门）：`RUN if [ "${ENGINE_FLAVOR}" = "gpu" ]; then /app/.venv/bin/python -c 'import torch; assert torch.version.cuda.startswith("12.9"), torch.version.cuda'; fi`
- `RUN if [ "${ENGINE_FLAVOR}" = "cpu" ]; then uv pip install --python /app/.venv/bin/python --index-url ${UV_INDEX_URL} pytest httpx && test -f /app/.venv/lib/python3.12/site-packages/torch/lib/libiomp5.so && cp -R tests /app/tests && printf '%s\n' '#!/bin/sh' 'export LD_PRELOAD=/app/.venv/lib/python3.12/site-packages/torch/lib/libiomp5.so:${LD_PRELOAD:-}' 'export VLLM_CPU_KVCACHE_SPACE=${VLLM_CPU_KVCACHE_SPACE:-4}' 'export VLLM_HOST_IP=${VLLM_HOST_IP:-127.0.0.1}' 'exec "$@"' > /app/entrypoint-cpu.sh && chmod +x /app/entrypoint-cpu.sh; fi`
  （放在 `COPY app/ scripts/` 之后；GPU 形态整段不执行，镜像内容不变。`LD_PRELOAD` 不能用顶层 `ENV`，否则会污染 GPU 镜像，故用入口脚本。）
- `CMD` 改为：`CMD ["sh", "-c", "if [ -f /app/entrypoint-cpu.sh ]; then exec /app/entrypoint-cpu.sh uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8002}; else exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8002}; fi"]`（GPU 容器实际执行的命令与现在相同）。

- [ ] **Step 4: 更新引用并确认测试通过**

`docker-compose.gpu.yml` 第 15 行 `dockerfile: Dockerfile.gpu` → `dockerfile: Dockerfile`；`.cnb.yml` `-f Dockerfile.gpu` → `-f Dockerfile`；`docker-image.yml` `file: Dockerfile.gpu` → `file: Dockerfile`；`Makefile` `DOCKERFILE ?= Dockerfile`。
Run: `uv run pytest tests/test_delivery.py -v && uv run ruff check tests`
Expected: 全部 PASS。

- [ ] **Step 5: 在 Mac 上构建两种镜像（amd64）**

Run: `docker build --platform linux/amd64 -f Dockerfile --build-arg ENGINE_FLAVOR=cpu -t asr-service-nano-cpu:spike .`
Expected: 构建成功（CPU 轮子下载与安装约 5–10 分钟；`test -f libiomp5.so` 通过）。
Run（可选、耗时长，后台执行）: `docker build --platform linux/amd64 -f Dockerfile --build-arg ENGINE_FLAVOR=gpu -t asr-service-nano:spike .`
Expected: 构建成功，CUDA 12.9 断言通过。失败则说明 torch 索引或 vLLM 依赖解析有变，回到 Step 3 修 `install_engine.sh gpu`。

- [ ] **Step 6: Commit**

```bash
git add Dockerfile docker-compose.gpu.yml .cnb.yml .github/workflows/docker-image.yml Makefile tests/test_delivery.py
git commit -m "build: single Dockerfile with ENGINE_FLAVOR=cpu|gpu"
```

---

### Task 5: CPU 编排与按形态打包

**Files:**
- Create: `docker-compose.cpu.yml`
- Modify: `Makefile`（`FLAVOR`、`build`、`package`、`DEPLOY_SH`、`PACKAGE_README`）
- Test: `tests/test_delivery.py`

**Interfaces:**
- Consumes: `docker build --build-arg ENGINE_FLAVOR`（Task 4）
- Produces: `make build FLAVOR=cpu` → 镜像 `asr-service-nano-cpu:<tag>`；`make package FLAVOR=cpu` → `dist/asr-service-nano-<tag>-cpu.tar.gz`，内含 `docker-compose.cpu.yml`、CPU 版 `deploy.sh`、`README.md`；`FLAVOR=gpu` 产物与现在相同（目录名 `asr-service-nano-<tag>`）

- [ ] **Step 1: 写失败测试**

```python
CPU_COMPOSE = REQ / "docker-compose.cpu.yml"


def test_cpu_compose_has_no_gpu_but_same_topology():
    text = CPU_COMPOSE.read_text()
    assert "nvidia" not in text and "CUDA_VISIBLE_DEVICES" not in text
    assert "NANO_DEVICE: cpu" in text
    gpu = COMPOSE.read_text()
    for needle in ("redis:5.0-alpine", "./models:/app/models:ro", "./uploads/shared:/app/uploads/asr", "MAX_UPLOAD_MB: ${MAX_UPLOAD_MB:-500}"):
        assert needle in text and needle in gpu


def test_makefile_package_honors_flavor():
    text = (REQ / "Makefile").read_text()
    assert "FLAVOR ?= gpu" in text
    assert "--build-arg ENGINE_FLAVOR=$(FLAVOR)" in text
    assert "docker-compose.cpu.yml" in text and "-cpu" in text
```

- [ ] **Step 2: 确认失败**

Run: `uv run pytest tests/test_delivery.py -k "cpu_compose or package_honors" -v`
Expected: FAIL（文件不存在 / Makefile 无 FLAVOR）

- [ ] **Step 3: 实现**

`docker-compose.cpu.yml`：复制 GPU 版，`nano-0` 去掉 `build:` 块、`CUDA_VISIBLE_DEVICES`、`deploy.resources`，`image: asr-service-nano-cpu:${NANO_IMAGE_TAG:-dev}`，`environment` 增加 `NANO_DEVICE: cpu`；头注释说明"CPU 彩排专用，无 NVIDIA 设备"。
`Makefile`：
- `FLAVOR ?= gpu`；`IMAGE_SUFFIX := $(if $(filter cpu,$(FLAVOR)),-cpu,)`；`COMPOSE_FILE := docker-compose.$(FLAVOR).yml`；`DIST_NAME := $(PROJECT_NAME)$(IMAGE_SUFFIX)-$(IMAGE_TAG)`。
- `build` 加 `--build-arg ENGINE_FLAVOR=$(FLAVOR)`，镜像名用 `$(IMAGE_NAME)$(IMAGE_SUFFIX)`。
- `package`：`docker save $(IMAGE_NAME)$(IMAGE_SUFFIX):$(IMAGE_TAG)`，`cp .env.example $(COMPOSE_FILE) "$(DIST_ROOT)/"`。
- `DEPLOY_SH` 中 `docker-compose.gpu.yml` 替换为 `$(COMPOSE_FILE)`；CPU 形态在末尾追加一行 `echo "容器内测试: docker compose -f $(COMPOSE_FILE) exec nano-0 pytest tests/ -m cpu -v"`（用 `$(if $(filter cpu,$(FLAVOR)),...)` 控制，保证 GPU 版文本不变）。
- `PACKAGE_README` 标题增加形态说明；CPU 版把"探活"一节补上容器内测试命令。

- [ ] **Step 4: 验证 GPU 产物文本不变、CPU 产物正确**

Run: `uv run pytest tests/test_delivery.py -v`
Run: `make -n package FLAVOR=cpu | grep -E "docker save|docker-compose"` 与 `make -n package FLAVOR=gpu | grep -E "docker save|docker-compose"`
Expected: CPU 输出含 `asr-service-nano-cpu:<tag>` 与 `docker-compose.cpu.yml`；GPU 输出含 `asr-service-nano:<tag>` 与 `docker-compose.gpu.yml`。
Run: `make package FLAVOR=cpu` → 检查 `dist/asr-service-nano-<tag>-cpu/deploy.sh` 内容与 `README.md`。
Expected: `deploy.sh` 使用 `docker-compose.cpu.yml`，末尾打印容器内测试命令。

- [ ] **Step 5: Commit**

```bash
git add docker-compose.cpu.yml Makefile tests/test_delivery.py
git commit -m "build: add cpu compose and flavor-aware packaging"
```

---

### Task 6: `cpu` 测试标记与基线对比

**Files:**
- Modify: `pytest.ini`、`tests/test_smoke_fullchain.py`
- Create: `tests/test_smoke_baseline.py`、`scripts/gen_cpu_baseline.py`、`tests/baselines/.gitkeep`
- Test: `tests/test_smoke_baseline.py`

**Interfaces:**
- Produces: `scripts/gen_cpu_baseline.py --out <path>`：串行转写 5 语种示例音频，写 JSON `{"_platform": {"machine": ..., "system": ...}, "<lang>": {"text": ..., "n_timestamps": ...}}`
- Produces: `tests/test_smoke_baseline.py::load_baseline(path) -> dict | None`（文件不存在返回 `None`）与 `test_single_clip_matches_baseline`（标记 `cpu`）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_smoke_baseline.py
import platform
import warnings
from pathlib import Path

import pytest

from _helpers import example_audio
from app.services import nano_runtime

BASELINE = Path(__file__).parent / "baselines" / "nano_cpu_baseline.json"
NAMES = ["zh", "en", "yue", "ja", "ko"]


def load_baseline(path: Path = BASELINE) -> dict | None:
    return __import__("json").loads(path.read_text()) if path.exists() else None


def test_load_baseline_missing_returns_none(tmp_path):
    assert load_baseline(tmp_path / "nope.json") is None


@pytest.mark.cpu
def test_single_clip_matches_baseline():
    data = load_baseline()
    if data is None:
        pytest.skip("基线未生成：在 Ubuntu CPU 容器内运行 scripts/gen_cpu_baseline.py")
    same_platform = data["_platform"] == {"machine": platform.machine(), "system": platform.system()}
    for name in NAMES:
        out = nano_runtime.transcribe_local(str(example_audio(name)))
        if out["text"] != data[name]["text"]:
            msg = f"{name}: got={out['text']!r} expected={data[name]['text']!r}"
            if same_platform:
                pytest.fail(msg)
            warnings.warn(msg)
            pytest.xfail("跨平台文本差异")
```

（`example_audio` 定义在 `tests/_helpers.py`；conftest 在 `tests/` 下，pytest 会把该目录加入 `sys.path`，故直接 `from _helpers import`。）

- [ ] **Step 2: 确认失败**

Run: `uv run pytest tests/test_smoke_baseline.py -v`
Expected: FAIL（`load_baseline` 不存在 → ImportError/NameError）。

- [ ] **Step 3: 实现**

`pytest.ini` `markers` 增加 `cpu: 真实引擎 CPU 冒烟，make test-cpu 或容器内 -m cpu 触发`。
`tests/_helpers.py`：`example_audio(name: str) -> Path`（示例音频不存在时 `pytest.skip`），`test_smoke_fullchain.py` 与 `test_smoke_baseline.py` 都改为 import 它。
`test_smoke_fullchain.py`：`pytestmark = [pytest.mark.gpu, pytest.mark.cpu]`，docstring 改为"GPU（make test-gpu）/ CPU（make test-cpu）"。
`scripts/gen_cpu_baseline.py`：`argparse --out`（默认 `tests/baselines/nano_cpu_baseline.json`），逐个语言串行调用 `nano_runtime.transcribe_local`，写入 Interfaces 定义的 JSON；打印每条文本供人工过目。

- [ ] **Step 4: 验证**

Run: `uv run pytest tests/test_smoke_baseline.py -v`
Expected: `test_load_baseline_missing_returns_none` PASS；`test_single_clip_matches_baseline` SKIPPED（基线未生成）。
Run: `NANO_DEVICE=cpu uv run pytest tests/ -m cpu -v`
Expected: 无 marker warning；`test_smoke_fullchain.py` 五项与基线项按实际环境 PASS/SKIP。
Run: `uv run pytest tests/ -q && uv run ruff check app scripts tests`
Expected: 全绿。

- [ ] **Step 5: Commit**

```bash
git add pytest.ini tests/test_smoke_fullchain.py tests/test_smoke_baseline.py tests/_helpers.py tests/baselines/.gitkeep scripts/gen_cpu_baseline.py
git commit -m "test: add cpu marker and baseline comparison for real-engine smoke"
```

---

### Task 7: 离线轮子脚本支持两种形态

**Files:**
- Modify: `wheels/download.sh`、`wheels/collect.sh`
- Test: `tests/test_delivery.py`

**Interfaces:**
- Produces: `wheels/download.sh cpu|gpu`（无参报错退出 2）；输出到 `wheels/`；CPU 形态额外下载 vLLM Release 轮子到 `wheels/`

- [ ] **Step 1: 写失败测试**

```python
def test_wheels_download_script_supports_flavors():
    text = (REQ / "wheels" / "download.sh").read_text()
    assert "cpu|gpu" in text
    assert "https://download.pytorch.org/whl/cpu" in text
    assert "https://download.pytorch.org/whl/cu129" in text
    assert "releases/download/v0.32.0" in text
```

- [ ] **Step 2: 确认失败**

Run: `uv run pytest tests/test_delivery.py -k wheels_download -v` → FAIL。

- [ ] **Step 3: 实现**

`download.sh` 增加首参 `FLAVOR`（`cpu|gpu`），现有服务层下载不变；第 3 步按形态：`gpu` 用 `--extra-index-url https://download.pytorch.org/whl/cu129` 下载 torch 三件套 + `requirements-gpu.txt`；`cpu` 用 `--index-url https://download.pytorch.org/whl/cpu --index-strategy first-index` 下载 torch 三件套，再 `curl -L -o wheels/` 下载 x86_64 vLLM 轮子（文件名与 `install_engine.sh` 中一致）；第 4 步 funasr wheel 不变。头注释同步。

- [ ] **Step 4: 验证**

Run: `bash -n wheels/download.sh && uv run pytest tests/test_delivery.py -k wheels_download -v`
Expected: 语法检查通过，测试 PASS。
Run（可选，下载量大）: `bash wheels/download.sh cpu` → 检查 `wheels/` 含 `vllm-0.32.0+cpu-...x86_64.whl` 与 CPU 版 torch。

- [ ] **Step 5: Commit**

```bash
git add wheels/download.sh tests/test_delivery.py
git commit -m "build: offline wheels download for cpu and gpu flavors"
```

---

### Task 8: 文档同步

**Files:**
- Modify: `docs/architecture-design.md`（§7.1、§7.2、依赖版本表、目录树）、`docs/api-design.md`（如提及依赖版本）

- [ ] **Step 1:** `docs/architecture-design.md` §7.2 标题"仅 GPU，无 CPU 镜像"改为"GPU 生产镜像 + CPU 彩排镜像（同一 Dockerfile，`ENGINE_FLAVOR`）"，正文补一句 CPU 镜像用途与限制；§7.1 补 `docker-compose.cpu.yml`；目录树 `Dockerfile.gpu` → `Dockerfile`；全文搜索 `0.13.0`、`requirements-gpu.txt`、`Dockerfile.gpu` 更新。
- [ ] **Step 2:** 创建 `docs/cpu-rehearsal.md`，内容取自 spec §6（步骤）与"覆盖/不覆盖"两段。
- [ ] **Step 3: 验证**

Run: `grep -rn "Dockerfile.gpu\|vllm==0.13.0\|0\.13\.0" docs/architecture-design.md docs/api-design.md README* 2>/dev/null`
Expected: 无残留（历史 spec/plan 文档不改）。

- [ ] **Step 4: Commit**

```bash
git add docs/architecture-design.md docs/cpu-rehearsal.md
git commit -m "docs: document cpu rehearsal image and vLLM 0.32.0 upgrade"
```

---

### Task 9: Ubuntu 彩排与基线生成（用户执行，继续/停止门）

**Files:**
- Create: `tests/baselines/nano_cpu_baseline.json`

**Interfaces:**
- Consumes: Task 5 的 CPU 包、Task 6 的 `scripts/gen_cpu_baseline.py`

- [ ] **Step 1: Mac 上打包并传输**

```bash
make package FLAVOR=cpu
scp dist/asr-service-nano-<tag>-cpu.tar.gz <ubuntu>:/opt/asr/
# 模型目录（含 Nano、fsmn-vad、CAM++）与生产一致地拷到 /opt/asr/asr-service-nano-<tag>-cpu/models/
```

- [ ] **Step 2: Ubuntu 上部署并探活**

```bash
cd /opt/asr && tar xzf asr-service-nano-<tag>-cpu.tar.gz && cd asr-service-nano-<tag>-cpu
./deploy.sh
curl -fsS localhost:8002/live && curl -fsS localhost:8002/ready
```

Expected: `/ready` 返回 `"available": true`，`"device": "cpu"`。失败 → 停止，把 `docker compose logs nano-0` 反馈给实施者。

- [ ] **Step 3: 容器内跑 CPU 测试并生成基线**

```bash
docker compose -f docker-compose.cpu.yml exec nano-0 pytest tests/ -m cpu -v
docker compose -f docker-compose.cpu.yml exec nano-0 python scripts/gen_cpu_baseline.py
docker cp nano-0:/app/tests/baselines/nano_cpu_baseline.json tests/baselines/
```

Expected: 基线项 SKIPPED（尚未生成），其余 PASS；基线文件生成后与 `tests/baselines/nano_baseline_vllm0.13.0.json` 逐条人工对照，语义无变化。

- [ ] **Step 4: 回到 Mac 提交基线并复验**

Run: `uv run pytest tests/test_delivery.py -q && git add tests/baselines/nano_cpu_baseline.json && git commit -m "test: add cpu baseline from ubuntu x86 rehearsal"`
Run: `make package FLAVOR=cpu` 重新打包 → Ubuntu 重跑 Step 3 第一条命令。
Expected: 基线项 PASS（同平台严格比对）。

- [ ] **Step 5: 把彩排结果写回 spec §9 末尾（一行：日期、镜像 tag、通过项），Commit**
