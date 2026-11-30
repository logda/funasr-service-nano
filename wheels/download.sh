#!/bin/bash
# 联网机预下载离线轮子（linux/amd64 + py312）到 wheels/。
# 服务层依赖来自 uv export --no-dev；GPU 依赖来自 requirements-gpu.txt。
# torch/vllm 的 PyPI 默认 linux 轮子自带 CUDA 运行时；若目标机驱动需要特定 CUDA 构建，
# 改用官方索引：--extra-index-url https://download.pytorch.org/whl/cu128（按驱动核对）。
# funasr 为 git+ 源码 commit：单独 pip wheel 打成 py3-none-any 轮子（Dockerfile 离线模式剔除 git+ 行）。
set -euo pipefail
cd "$(dirname "$0")"
VENV_PY="../.venv/bin/python"
PLATFORMS=(--platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64
           --platform manylinux_2_17_x86_64 --platform linux_x86_64)

# 1) 服务层依赖清单（uv.lock 锁定版本）
(cd .. && uv export --no-dev --no-emit-project -o wheels/service-req.txt)

# 2) 服务层轮子
"$VENV_PY" -m pip download -d . --find-links . "${PLATFORMS[@]}" \
  --python-version 312 --implementation cp --only-binary=:all: \
  -i https://mirrors.aliyun.com/pypi/simple -r service-req.txt

# 3) GPU 轮子（体积大：torch/vllm 数 GB；剔除 git+ 行）
grep -v 'git+' ../requirements-gpu.txt > gpu-req.txt
"$VENV_PY" -m pip download -d . --find-links . "${PLATFORMS[@]}" \
  --python-version 312 --implementation cp --only-binary=:all: \
  -i https://mirrors.aliyun.com/pypi/simple -r gpu-req.txt

# 4) funasr 源码 commit 打 wheel（纯 Python，宿主机可打）
"$VENV_PY" -m pip wheel --no-deps --wheel-dir . \
  "funasr @ git+https://github.com/modelscope/FunASR.git@e42443f55971d0c804dcf2973fdd2e6e09bd5611"

echo "DONE_ALL: $(ls . | grep -c '\.whl$') wheels, $(du -sh . | awk '{print $1}')"