"""预热脚本（架构 §7.1/§7.3）：Qwen3-0.6B-vllm 权重抽取 + 可选示例推理。

--extract-only：仅调 prepare_vllm_model_dir()（无需 GPU，构建期执行）；
缺省追加单条示例音频推理（目标机 GPU 预热用）。
生产禁止首启抽取：多实例同时首启会竞争写 Qwen3-0.6B-vllm/，
交付必须在构建期/预热期固化该目录。

用法:
    uv run python scripts/preheat.py --extract-only   # 构建期/无 GPU
    uv run python scripts/preheat.py                  # 目标机 GPU 全预热
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.core.config import settings  # noqa: E402


def _prepare_vllm_model_dir(model_dir: str) -> None:
    """懒 import FunASR 抽取入口；兼容顶层/子模块两种导出位置。"""
    try:
        from funasr import prepare_vllm_model_dir
    except ImportError:
        from funasr.auto.auto_model_vllm import prepare_vllm_model_dir
    prepare_vllm_model_dir(model_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Nano 模型预热（权重抽取 + 可选示例推理）")
    parser.add_argument("--extract-only", action="store_true", help="仅抽取 Qwen3-0.6B-vllm 权重（无 GPU 可执行）")
    args = parser.parse_args()

    model_dir = Path(settings.MODELS_DIR) / settings.NANO_MODEL
    if not model_dir.is_dir():
        print(f"[warn] 模型目录不存在，跳过预热: {model_dir}（生产模型卷必须已预热）", flush=True)
        return 0

    _prepare_vllm_model_dir(str(model_dir))
    print(f"[ok] Qwen3-0.6B-vllm 权重抽取完成: {model_dir}", flush=True)

    if not args.extract_only:
        from app.services.nano_runtime import transcribe_local

        wav = model_dir / "example" / "asr_example.wav"
        if not wav.exists():
            print(f"[warn] 示例音频不存在，跳过推理预热: {wav}", flush=True)
            return 0
        out = transcribe_local(str(wav))
        print(f"[ok] 示例推理预热完成: {out['text'][:50]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())