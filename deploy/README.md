# ASR-Service-Nano 离线部署手册

镜像：`@IMAGE_NAME@:@IMAGE_TAG@`（linux/amd64，GPU 引擎 vLLM）

## 1. 交付包说明

| 交付包 | 生成命令 | 内容 |
|---|---|---|
| 完整包 `asr-service-nano-<tag>.tar.gz` | `make package` | 服务镜像 tar、redis 镜像 tar、`wheels/`（仅隔离机重建镜像时用）、compose、deploy.sh、本手册 |
| 轻量包 `asr-service-nano-<tag>-deploy.tar.gz` | `make package-lite` | compose、deploy.sh、`.env.example`、本手册（**不含镜像与 wheels**） |

两种包共用同一份 `deploy.sh`：目录下存在镜像 tar 时自动 `docker load`，否则要求目标机已事先导入镜像。

模型不在任何包内，需单独拷贝 `models/` 目录（见 §2 第 4 条）。

## 2. 目标机前置条件（隔离网内自备）

1. **Docker Engine** 与 **docker compose 插件**（v2）。
2. **NVIDIA 驱动** 与 **NVIDIA Container Toolkit**。镜像内 torch 2.9 / vLLM 0.13 自带 CUDA 运行时，宿主机只需驱动版本满足要求（建议 ≥ 570）。安装 Toolkit 后执行：
   ```bash
   nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
   docker run --rm --gpus all <任意已有镜像> nvidia-smi   # 验证 GPU 可被容器调度
   ```
3. **镜像**：
   - 完整包：无需额外准备，`deploy.sh` 自动导入 `@IMAGE_NAME@:@IMAGE_TAG@` 与 `redis:5.0-alpine`。
   - 轻量包：须已事先导入 `@IMAGE_NAME@:@IMAGE_TAG@`；若使用 compose 自带的 redis 容器，还需导入 `redis:5.0-alpine`（改用内网既有 Redis 见 §4）。
4. **已预热模型**放到部署目录下的 `models/`（compose 以只读方式挂载）：
   - `models/FunAudioLLM/Fun-ASR-Nano-2512/`，必须包含 `Qwen3-0.6B-vllm/`（预热抽出的 vLLM 权重）
   - `models/iic/speech_campplus_sv_zh-cn_16k-common/`（CAM++ 说话人分离）
   - `models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch/`（fsmn-vad）

   **禁止生产首启抽取 `Qwen3-0.6B-vllm/`**：多实例首启会竞争写入（架构 §7.1）。模型卷须在联网机上执行 `make models` 与 `python scripts/preheat.py` 预热后再拷贝。

## 3. 部署步骤

1. 解压交付包到目标机部署目录，并把已预热模型拷贝到该目录下的 `models/`。
2. 执行 `./deploy.sh`。首次运行会从 `.env.example` 复制出 `.env` 并提示中止，此时编辑 `.env`：
   - `ASR_API_KEY`：必改，与老服务密钥不通用，多实例共享同一值
   - `REDIS_URL`：按实际 Redis 地址填写
   - `NANO_MODEL_REVISION`：离线部署必填，固定模型 revision
   - `DOWNLOAD_ALLOW_HOSTS`：通过 URL 提交内网音源时必填（SSRF 白名单）
   - `SPK_DEVICE`：默认 `cpu`，显存富余时可改 `cuda:0`
3. 再次执行 `./deploy.sh`，脚本校验镜像后执行 `docker compose up -d --no-build`。
4. 验证（模型加载需要数十秒到数分钟，以 `/ready` 为准）：
   ```bash
   curl http://localhost:8002/live     # 存活
   curl http://localhost:8002/ready    # 就绪（引擎与模型已加载）
   curl -H "Authorization: Bearer <ASR_API_KEY>" \
        -F "file=@models/FunAudioLLM/Fun-ASR-Nano-2512/example/zh.mp3" \
        http://localhost:8002/v1/audio/transcriptions-asyn/submit   # 冒烟提交
   ```

## 4. 使用内网既有 Redis

compose 默认启动一个 `redis:5.0-alpine` 容器。内网已有 Redis 5.0.0 standalone 时可不部署该容器：

1. `.env` 中设置 `REDIS_URL=redis://<host>:6379/<db>`，用独立 db 编号与其他业务隔离。
2. 删除 `docker-compose.gpu.yml` 中的 `redis` 服务、`nano-0` 的 `depends_on`，以及 `volumes.redis-data`。
3. 不再需要 `redis:5.0-alpine` 镜像（`deploy.sh` 对此只提示，不报错）。

## 5. 多卡多实例

每张 GPU 一个实例，复制 compose 中的 `nano-0` 为 `nano-1` 并修改：`container_name`、`CUDA_VISIBLE_DEVICES`、`PORT`、`INSTANCE_ID`、`ports`、`deploy.resources.reservations.devices[].device_ids`。

`./uploads/shared` 须与 `nano-0` 挂载同一宿主目录：任务可被任意实例领取，直传文件须对领取者可见。可选在前置 nginx 统一入口 8000 轮询各实例，TLS 与限流在此层。

## 6. 日常运维

```bash
docker compose -f docker-compose.gpu.yml logs -f nano-0       # 日志
docker compose -f docker-compose.gpu.yml restart nano-0       # 重启
docker compose -f docker-compose.gpu.yml down                 # 停止（redis-data 卷保留）
```

升级：导入新镜像后，解压新版交付包覆盖 `deploy.sh` 与手册，重新执行 `./deploy.sh`。修改 `.env` 后同样重新执行 `./deploy.sh` 使配置生效。

## 7. 持久性承诺（架构 §1.5）

- Redis AOF everysec：崩溃最多丢 1 秒写入；在途任务由 reaper 回收重放。
- `redis-data` 卷丢失 = 历史任务记录丢失，服务可空载重启，不影响新任务。
