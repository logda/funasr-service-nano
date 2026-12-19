#!/usr/bin/env bash
# 离线部署：目标机需已装 Docker、NVIDIA Container Toolkit 与 docker compose 插件。
# 完整交付包（make package）自带镜像 tar，本脚本自动 docker load；
# 轻量交付包（make package-lite）不含镜像，要求目标机已事先导入。
# 镜像名/tag 由打包时替换，部署前无需修改本脚本；配置统一在 .env 中修改。
set -euo pipefail
cd "$(dirname "$0")"

IMAGE="@IMAGE_NAME@:@IMAGE_TAG@"
REDIS_IMAGE="redis:5.0-alpine"
COMPOSE="docker compose -f docker-compose.gpu.yml"

# 1) 导入随包携带的镜像（无 tar 则跳过）
for tar in image-*.tar.gz redis-*.tar.gz; do
  [ -f "$tar" ] && docker load -i "$tar"
done

# 2) 校验镜像已就位
docker image inspect "$IMAGE" >/dev/null 2>&1 \
  || { echo "错误: 镜像 $IMAGE 不存在，请先 docker load 导入"; exit 1; }
docker image inspect "$REDIS_IMAGE" >/dev/null 2>&1 \
  || echo "提示: 未找到 $REDIS_IMAGE。若使用内网既有 Redis，请确认 .env 的 REDIS_URL 并删除 compose 中的 redis 服务"

# 3) 首次运行生成 .env 并中止，避免用默认密钥启动
if [ ! -f .env ]; then
  cp .env.example .env
  echo "已生成 .env，请修改 ASR_API_KEY / REDIS_URL / NANO_MODEL_REVISION 后重新执行 ./deploy.sh"
  exit 0
fi

# 4) 模型卷须已预热（compose 以只读挂载，禁止生产首启抽取 Qwen3-0.6B-vllm/）
mkdir -p uploads/shared
test -d models/FunAudioLLM/Fun-ASR-Nano-2512/Qwen3-0.6B-vllm \
  || echo "警告: models/FunAudioLLM/Fun-ASR-Nano-2512/Qwen3-0.6B-vllm 不存在，请拷贝已预热的 Nano 模型"
test -d models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch \
  || echo "警告: models/iic 下缺少 fsmn-vad 模型"

# 5) 启动（镜像已就位，不走构建）
NANO_IMAGE_TAG="@IMAGE_TAG@" $COMPOSE up -d --no-build
NANO_IMAGE_TAG="@IMAGE_TAG@" $COMPOSE ps
echo "验证: curl http://localhost:8002/live  与  http://localhost:8002/ready"
