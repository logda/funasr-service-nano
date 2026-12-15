import os
import socket

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "ASR-Service-Nano"
    API_V1_STR: str = ""

    AUTH: str = "Authorization"

    ASR_API_KEY: str = "sk-your-nano-key"

    HOST: str = "0.0.0.0"
    PORT: int = 8002  # 实例 0；实例 n 用 8002+n

    UPLOAD_DIR: str = "./uploads/asr"  # 直传文件须多实例共享；下载文件各实例落盘后即删

    # ===== Redis 任务层（v2.0 替代 DATABASE_URI；服务端基线 5.0.0 standalone）=====
    REDIS_URL: str = "redis://localhost:6379/0"  # 单实例直连，可指向内网既有 Redis 5.0.0
    TASK_TTL_SEC: int = 7 * 86400  # 终态任务保留期（过期 query 404）
    STREAM_KEY: str = "asr:tasks"
    CONSUMER_GROUP: str = "nano-workers"
    INSTANCE_ID: str = ""  # 缺省 hostname-pid；消费者名/worker_id
    CLAIM_IDLE_SEC: int = 90  # XCLAIM 回收阈值；处理中由 worker 定期续租
    REAP_INTERVAL_SEC: int = 30
    MAX_PENDING_TASKS: int = 1000  # 积压保护，submit 超限 429
    DRAIN_TIMEOUT_SEC: int = 120  # 优雅停机等待在途任务上限

    # ===== Nano 引擎 =====
    NANO_MODEL: str = "FunAudioLLM/Fun-ASR-Nano-2512"
    NANO_MODEL_REVISION: str = ""  # 固定 revision，离线部署必填
    FUNASR_VAD_MODEL: str = "fsmn-vad"
    MODELS_DIR: str = os.path.abspath("./models")
    NANO_DEVICE: str = "cuda:0"  # 实例内固定 0 号可见卡，跨实例用 CUDA_VISIBLE_DEVICES 分卡
    VAD_DEVICE: str = "cpu"
    GPU_MEMORY_UTILIZATION: float = 0.8  # 独占整卡；单卡混部禁止（架构 §2）
    TENSOR_PARALLEL_SIZE: int = 1
    MAX_MODEL_LEN: int = 4096
    MAX_NEW_TOKENS_CAP: int = 512
    MAX_SEGMENT_SEC: int = 60
    TIMESTAMP_ENABLED: bool = True
    # 每段音频允许等待引擎的秒数：一次调用的时限 = max(120, 段数 × 该值)
    # 默认值远大于单段正常耗时，留有余量，应在生产机观察后调整
    ENGINE_TIMEOUT_PER_SEGMENT_SEC: int = 60

    # ===== CAM++ 说话人分离（按请求 enable_speaker 开启，默认不加载模型）=====
    SPK_ENABLED: bool = True  # False 时拒绝 enable_speaker=true（HTTP 400）
    FUNASR_SPK_MODEL: str = "iic/speech_campplus_sv_zh-cn_16k-common"  # 模型 ID 或本地子目录名
    SPK_MODEL_REVISION: str = ""  # 固定 revision，离线部署可选填
    SPK_DEVICE: str = "cpu"  # 默认 CPU 防抢占 vLLM 显存；富余时可改 cuda:0
    SPK_MERGE_THR: float = 0.78  # 声纹聚类余弦合并阈值（与 FunASR serve_vllm.py 默认一致）

    # ===== 任务/热词/下载 =====
    # 每实例 worker 线程数；单卡建议 2~4 压测定
    # 不建议设得很大：同时进行的音频编码数量等于该值
    MAX_CONCURRENT_TASKS: int = 2
    MAX_RETRIES: int = 2
    HOTWORD_ENABLED: bool = True
    DEFAULT_HOTWORDS: str = ""
    MAX_HOTWORD_WORDS: int = 100
    MAX_HOTWORD_CHARS: int = 2000
    DOWNLOAD_TIMEOUT_SEC: int = 30
    MAX_DOWNLOAD_MB: int = 2048
    DOWNLOAD_ALLOW_HOSTS: str = ""  # SSRF 白名单（逗号分隔），内网音源必填
    DOWNLOAD_ALLOW_ALL: bool = False  # True 则跳过 SSRF 校验（仅限纯内网环境）
    MAX_UPLOAD_MB: int = 500  # submit 直传 file 的大小上限（接口层映射 413）

    LOG_LEVEL: str = "INFO"

    @model_validator(mode="after")
    def _fill_instance_id(self) -> "Settings":
        if not self.INSTANCE_ID:
            self.INSTANCE_ID = f"{socket.gethostname()}-{os.getpid()}"
        return self

    model_config = SettingsConfigDict(case_sensitive=True, env_file=".env", extra="ignore")


settings = Settings()