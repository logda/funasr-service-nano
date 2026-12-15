"""预置 Nano 引擎 + fsmn-vad + CAM++ 声纹模型到 ./models/<model_id>（架构 §7.3）。

用法:
    uv run python scripts/download_models.py [--revision REV] [--skip-spk]
    uv run python scripts/download_models.py --local-dir /path/to/offline/models  # 离线拷贝

Nano/VAD 校验 config.yaml 与 model.pt；CAM++ 校验 configuration.json（或 config.yaml）
与 campplus_cn_common.bin（或任意 .pt/.bin 权重）。缺 Qwen3-0.6B-vllm/ 仅警告——
该目录由构建/预热阶段 prepare_vllm_model_dir() 抽取，生产禁止首启抽取（架构 §7.1）。
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import settings  # noqa: E402

MODELS_ROOT = ROOT / "models"

VAD_MODEL_ID = "iic/speech_fsmn_vad_zh-cn_16k-common-pytorch"
VAD_REVISION = "v2.0.4"
SPK_MODEL_ID = settings.FUNASR_SPK_MODEL
SPK_REVISION = "v2.0.2"


def _has_weights(target: Path, model_id: str) -> bool:
    """按模型类型判定权重是否齐全（_download 跳过与 _verify 共用同一规则）。"""
    if model_id == SPK_MODEL_ID:
        has_cfg = (target / "configuration.json").exists() or (target / "config.yaml").exists()
        has_wt = (
            (target / "campplus_cn_common.bin").exists()
            or any(target.glob("*.pt"))
            or any(target.glob("*.bin"))
        )
        return has_cfg and has_wt
    return (target / "config.yaml").exists() and (target / "model.pt").exists()


def _verify(target: Path, model_id: str) -> None:
    if not _has_weights(target, model_id):
        raise SystemExit(f"[error] {model_id} 权重不完整: {target}")
    if model_id == settings.NANO_MODEL and not (target / "Qwen3-0.6B-vllm").is_dir():
        print(
            f"[warn] {target}/Qwen3-0.6B-vllm 不存在，需预热抽取"
            "（构建期 prepare_vllm_model_dir()，生产禁止首启抽取）",
            flush=True,
        )


def _copy_local(src_root: Path, model_id: str) -> Path:
    src = src_root / model_id
    if not src.is_dir():
        raise SystemExit(f"[error] 离线源缺少 {model_id}: {src}")
    target = MODELS_ROOT / model_id
    if target.exists():
        print(f"[skip] {model_id} 已存在", flush=True)
        return target
    print(f"=== copying {model_id} from {src} ===", flush=True)
    shutil.copytree(src, target)
    return target


def _download(model_id: str, revision: str) -> Path:
    from modelscope.hub.snapshot_download import snapshot_download

    target = MODELS_ROOT / model_id
    if _has_weights(target, model_id):
        print(f"[skip] {model_id} 已存在", flush=True)
        return target
    print(f"=== downloading {model_id} @ {revision or 'default'} ===", flush=True)
    kwargs = {"model_id": model_id, "local_dir": str(target)}
    if revision:
        kwargs["revision"] = revision
    snapshot_download(**kwargs)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="", help="Nano 模型 revision（缺省读 NANO_MODEL_REVISION）")
    parser.add_argument("--local-dir", default="", help="离线拷贝源目录（含 <model_id> 子目录）")
    parser.add_argument("--skip-spk", action="store_true", help="跳过 CAM++ 声纹模型下载")
    args = parser.parse_args()

    nano_rev = args.revision or settings.NANO_MODEL_REVISION
    jobs = [(settings.NANO_MODEL, nano_rev), (VAD_MODEL_ID, VAD_REVISION)]
    if not args.skip_spk:
        jobs.append((SPK_MODEL_ID, settings.SPK_MODEL_REVISION or SPK_REVISION))
    for model_id, rev in jobs:
        if args.local_dir:
            target = _copy_local(Path(args.local_dir), model_id)
        else:
            target = _download(model_id, rev)
        _verify(target, model_id)
        print(f"=== done {model_id} ===", flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
