"""配置默认值与 schema 契约单测（架构 §5 / api-design §4.3、§5.1）。"""

from app.core.config import Settings
from app.schemas.asr import HealthResponse, SegmentItem


def test_settings_defaults():
    s = Settings(_env_file=None)
    assert s.PORT == 8002 and s.MAX_CONCURRENT_TASKS == 2
    assert s.TASK_TTL_SEC == 604800 and s.CLAIM_IDLE_SEC == 90
    assert s.MAX_PENDING_TASKS == 1000 and s.STREAM_KEY == "asr:tasks"
    assert s.CONSUMER_GROUP == "nano-workers" and s.MAX_DOWNLOAD_MB == 2048
    assert s.MAX_UPLOAD_MB == 500
    assert s.INSTANCE_ID  # 缺省自动填 hostname-pid


def test_settings_engine_defaults():
    s = Settings(_env_file=None)
    assert s.NANO_MODEL == "FunAudioLLM/Fun-ASR-Nano-2512"
    assert s.NANO_DEVICE == "cuda:0" and s.VAD_DEVICE == "cpu"
    assert s.GPU_MEMORY_UTILIZATION == 0.8 and s.TENSOR_PARALLEL_SIZE == 1
    assert s.MAX_MODEL_LEN == 4096 and s.MAX_NEW_TOKENS_CAP == 512
    assert s.MAX_SEGMENT_SEC == 60 and s.TIMESTAMP_ENABLED is True
    assert s.ENGINE_TIMEOUT_PER_SEGMENT_SEC == 60
    assert s.MAX_RETRIES == 2 and s.DRAIN_TIMEOUT_SEC == 120
    assert s.REAP_INTERVAL_SEC == 30 and s.DOWNLOAD_TIMEOUT_SEC == 30


def test_segment_speaker_optional():
    seg = SegmentItem(id=0, start=0.0, end=1.0, text="hi")
    assert seg.speaker is None


def test_health_timestamp_available_default():
    h = HealthResponse(available=True, model="m", device="cuda:0")
    assert h.timestamp_available is True


def test_settings_spk_defaults():
    s = Settings(_env_file=None)
    assert s.SPK_ENABLED is True
    assert s.FUNASR_SPK_MODEL == "iic/speech_campplus_sv_zh-cn_16k-common"
    assert s.SPK_MODEL_REVISION == ""
    assert s.SPK_DEVICE == "cpu"
    assert s.SPK_MERGE_THR == 0.78


def test_health_speaker_available_default():
    h = HealthResponse(available=True, model="m", device="cuda:0")
    assert h.speaker_available is False


def test_download_models_verify_campp(tmp_path):
    import pytest

    from scripts import download_models as dm

    spk_dir = tmp_path / "campp"
    spk_dir.mkdir()
    with pytest.raises(SystemExit):
        dm._verify(spk_dir, dm.SPK_MODEL_ID)

    (spk_dir / "configuration.json").write_text("{}")
    (spk_dir / "campplus_cn_common.bin").write_bytes(b"weights")
    dm._verify(spk_dir, dm.SPK_MODEL_ID)  # 不抛异常