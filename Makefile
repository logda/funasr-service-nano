# =====================================================================
# ASR-Service-Nano (FastAPI + Fun-ASR-Nano + Redis) Makefile
# 常用命令: make help
# =====================================================================
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

# ----- 项目配置 -----------------------------------------------------
PROJECT_NAME   := asr-service-nano
VENV           := .venv
VENV_PY        := $(VENV)/bin/python
UV             ?= uv
# 镜像源统一配置在 pyproject.toml [[index]]（阿里云 PyPI 镜像）

PORT           ?= 8002
HOST           ?= 127.0.0.1

APP_MODULE     := app.main:app
UVICORN_FLAGS  := --host $(HOST) --port $(PORT)
DEV_FLAGS      := --reload

# Docker / 镜像
IMAGE_NAME     ?= $(PROJECT_NAME)
IMAGE_TAG      ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
DOCKERFILE     ?= Dockerfile.gpu
PLATFORM       ?= linux/amd64

# 工具链（由 uv sync 的 dev 依赖组提供）
RUFF           := $(VENV)/bin/ruff
PYTEST         := $(VENV)/bin/pytest
FORMAT_TARGETS := app scripts tests

# ----- 帮助 ----------------------------------------------------------
.DEFAULT_GOAL := help
.PHONY: help
help: ## 显示本帮助信息
	@awk 'BEGIN {FS = ":.*## "} \
		/^[a-zA-Z_-]+:.*##/ {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2} \
		/^##@/ {printf "\n\033[1m%s\033[0m\n", substr($$0, 5)}' $(MAKEFILE_LIST)

##@ 环境准备
.PHONY: venv install deps lock
venv: ## 创建虚拟环境（uv 托管 Python 3.12，缺失时自动下载）
	$(UV) venv --python 3.12 $(VENV)

install: ## 按 uv.lock 同步依赖（含 dev 工具组，可重复执行）
	$(UV) sync
deps: install ## make deps 的别名

lock: ## 重新解析依赖并更新 uv.lock（修改 pyproject.toml 后执行）
	$(UV) lock

.PHONY: models
models: ## 预置 Nano + fsmn-vad 模型到 ./models（目标机首次必跑；生产为运行时挂载）
	test -x $(VENV_PY) || $(MAKE) install
	$(VENV_PY) scripts/download_models.py

.PHONY: redis-dev
redis-dev: ## 开发机起 redis:5.0 容器（多实例测试用）
	docker run -d --rm --name nano-redis-dev -p 6379:6379 redis:5.0-alpine redis-server --appendonly yes --appendfsync everysec

##@ 开发调试
.PHONY: run dev serve
run: ## 启动生产式服务（无热重载）
	$(VENV_PY) -m uvicorn $(APP_MODULE) $(UVICORN_FLAGS)

dev: DEV_FLAGS += $(shell [ -f .env ] && echo --env-file .env)
dev: ## 启动开发服务器（热重载）
	$(VENV_PY) -m uvicorn $(APP_MODULE) $(UVICORN_FLAGS) $(DEV_FLAGS)

serve: run ## make serve 的别名

.PHONY: health
health: ## 探活 /health（需先 make run / make dev）
	curl -fsS http://$(HOST):$(PORT)/health | $(VENV_PY) -m json.tool

##@ 测试与质量
.PHONY: test test-gpu
test: ## 全量测试（GPU 测试在开发机自动 skip；多实例测试需 docker）
	test -x $(PYTEST) || $(MAKE) install
	$(VENV_PY) -m pytest tests/ -v

test-gpu: ## GPU 全链路验收（目标机）
	$(VENV_PY) -m pytest tests/ -m gpu -v

.PHONY: lint
lint: ## 静态检查（ruff check）
	test -x $(RUFF) || $(MAKE) install
	$(RUFF) check $(FORMAT_TARGETS)

.PHONY: format
format: ## 自动格式化（ruff format + fix）
	test -x $(RUFF) || $(MAKE) install
	$(RUFF) format $(FORMAT_TARGETS)
	$(RUFF) check --fix $(FORMAT_TARGETS)

##@ 构建
.PHONY: build
build: ## 构建 GPU Docker 镜像（IMAGE_NAME/IMAGE_TAG/PLATFORM 可覆盖）
	docker build --platform $(PLATFORM) -f $(DOCKERFILE) -t $(IMAGE_NAME):$(IMAGE_TAG) .

##@ 离线交付
DIST_DIR  ?= dist
DIST_NAME := $(PROJECT_NAME)-$(IMAGE_TAG)
DIST_ROOT := $(DIST_DIR)/$(DIST_NAME)
DIST_TAR  := $(DIST_DIR)/$(DIST_NAME).tar.gz

define DEPLOY_SH
#!/usr/bin/env bash
# 离线部署：目标机需已装 Docker、NVIDIA Container Toolkit 与 docker compose 插件
set -euo pipefail
cd "$$(dirname "$$0")"

docker load -i image-$(IMAGE_TAG).tar.gz
docker load -i redis-5.0-alpine.tar.gz
test -f .env || cp .env.example .env   # 部署前请修改 ASR_API_KEY
mkdir -p uploads/shared
test -d models/FunAudioLLM || echo "警告: models/FunAudioLLM 不存在，请拷贝已预热的 Nano 模型（含 Qwen3-0.6B-vllm/）"
test -d models/iic || echo "警告: models/iic 不存在，请拷贝 fsmn-vad 模型"
NANO_IMAGE_TAG=$(IMAGE_TAG) docker compose -f docker-compose.gpu.yml up -d --no-build
NANO_IMAGE_TAG=$(IMAGE_TAG) docker compose -f docker-compose.gpu.yml ps
endef

define PACKAGE_README
# $(PROJECT_NAME) 离线交付包（$(IMAGE_TAG) / linux/amd64）

## 内容清单
- image-$(IMAGE_TAG).tar.gz：服务镜像（含全部 Python 依赖与构建期权重抽取）
- redis-5.0-alpine.tar.gz：Redis 5.0 镜像（任务层唯一事实源）
- wheels/：离线重建镜像所需轮子（可选，仅重建时用）
- docker-compose.gpu.yml + deploy.sh：部署编排与一键脚本

> 模型与源码不在包内：模型需单独拷贝到 models/（Nano 约 1.6GB + fsmn-vad，
> 可运行 `make models` 下载后执行 `python scripts/preheat.py` 预热）。

## 持久性承诺（架构 §1.5）
- Redis AOF everysec：崩溃最多丢 1s 写入；在途任务由 reaper 回收重放。
- redis-data 卷丢失 = 历史任务丢失，服务可空载重启，不影响新任务。
- **禁止生产首启抽取 Qwen3-0.6B-vllm/**：模型卷必须已预热（多实例首启竞争写）。

## 部署步骤
1. 将本目录整体拷贝到目标机，拷贝已预热模型到 models/
2. 修改 .env 中的 ASR_API_KEY（与老服务独立）
3. 执行 ./deploy.sh（load 两个镜像 + compose up）
4. 探活：curl http://localhost:8002/live；就绪：curl http://localhost:8002/ready
endef

.PHONY: package
package: ## 离线交付包到 dist/（服务镜像 tar + redis 镜像 tar + wheels + compose + deploy.sh）
	$(MAKE) build
	docker pull --platform $(PLATFORM) redis:5.0-alpine
	rm -rf "$(DIST_ROOT)"
	mkdir -p "$(DIST_ROOT)"
	docker save $(IMAGE_NAME):$(IMAGE_TAG) | gzip > "$(DIST_ROOT)/image-$(IMAGE_TAG).tar.gz"
	docker save redis:5.0-alpine | gzip > "$(DIST_ROOT)/redis-5.0-alpine.tar.gz"
	if test -d wheels; then cp -R wheels "$(DIST_ROOT)/"; fi
	cp .env.example docker-compose.gpu.yml "$(DIST_ROOT)/"
	echo "$$DEPLOY_SH" > "$(DIST_ROOT)/deploy.sh"
	chmod +x "$(DIST_ROOT)/deploy.sh"
	echo "$$PACKAGE_README" > "$(DIST_ROOT)/README.md"
	tar -C "$(DIST_DIR)" -czf "$(DIST_TAR)" "$(DIST_NAME)"
	rm -rf "$(DIST_ROOT)"
	@echo "交付压缩包已生成: $(DIST_TAR)"
	@du -sh "$(DIST_TAR)" | awk '{printf "  体积: %s\n", $$1}'

##@ 清理
.PHONY: clean clean-models clean-dist clean-all
clean: ## 清理临时产物（缓存/字节码/测试缓存）
	rm -rf .pytest_cache .ruff_cache $(VENV)/.pytest_cache
	find . -path ./$(VENV) -prune -o -type d -name __pycache__ -print0 \
		| xargs -0 rm -rf 2>/dev/null || true

clean-models: ## 删除 ./models 下已下载模型（谨慎：体积大，需重新下载）
	rm -rf models/FunAudioLLM models/iic

clean-dist: ## 删除 dist/ 下的离线交付产物（镜像 tar，体积大）
	rm -rf $(DIST_DIR)

clean-all: clean clean-models clean-dist ## 深度清理（= clean + clean-models + clean-dist + 删除虚拟环境）
	rm -rf $(VENV)