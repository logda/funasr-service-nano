"""CPU 引擎验收脚本（设计文档 docs/superpowers/specs/2026-12-15-cpu-gpu-dual-engine-design.md §9 Spike 1）。

用产品代码（app.services.nano_runtime）在 CPU 上跑真实引擎：五条示例音频与基线逐字对比、
两个任务并发共 100 个结果、引擎子进程崩溃后的报错行为。结果写到当前目录 verify-cpu-engine.json。
退出码：0 = 全部符合预期；1 = 存在不符合项（文本差异需人工判断，见实施计划 Task 1）。

前置：./models 已由 scripts/download_models.py 下载；环境变量 NANO_DEVICE=cpu 由本脚本设置。
从仓库根目录运行（<python> 为装有 CPU 引擎依赖的解释器）：
    PYTHONPATH=. <python> scripts/verify_cpu_engine.py
"""

import functools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "4")
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["NANO_DEVICE"] = "cpu"

from app.services import nano_engine, nano_runtime  # noqa: E402

NAMES = ["zh", "en", "yue", "ja", "ko"]
SR = 16000
REPORT = {"unexpected": []}


def expect(ok: bool, label: str, detail: str = ""):
    print(f"[{'ok' if ok else 'UNEXPECTED'}] {label} {detail}", flush=True)
    if not ok:
        REPORT["unexpected"].append(f"{label} {detail}")


def main() -> int:
    baseline = json.loads(
        (
            Path(__file__).resolve().parent.parent / "tests/baselines/nano_baseline_vllm0.13.0.json"
        ).read_text()
    )
    model_dir = Path(nano_runtime._local_model_dir(nano_runtime.settings.NANO_MODEL))
    paths = {n: str(model_dir / "example" / f"{n}.mp3") for n in NAMES}

    # 旧基线是 fp32 下生成的；产品默认 bf16，这里只为对比改成 fp32
    nano_engine.build_nano_engine = functools.partial(nano_engine.build_nano_engine, dtype="fp32")

    t0 = time.time()
    nano_runtime._get_engine()
    status = nano_runtime.get_status()
    print(f"[load] {time.time() - t0:.1f}s status={status}", flush=True)
    expect(status["available"] is True, "引擎可用")
    expect(status["timestamp_available"] is True, "对齐能力可用")
    engine = nano_runtime._engine
    expect(type(engine.vllm_engine).__name__ == "AsyncEngineAdapter", "转接头已接入")

    # ---- 1) 五条示例音频，与离线基线逐字对比 ----
    REPORT["single"] = {}
    for name in NAMES:
        out = nano_runtime.transcribe_local(paths[name])
        same = out["text"] == baseline[name]["text"]
        REPORT["single"][name] = {
            "same": same,
            "text": out["text"],
            "n_timestamps": len(out["timestamp"]),
        }
        expect(
            same,
            f"单条 {name}",
            f"got={out['text']!r}" + ("" if same else f" expected={baseline[name]['text']!r}"),
        )
        print(f"    timestamps={len(out['timestamp'])} first={out['timestamp'][:2]}", flush=True)

    # ---- 2) 两个任务并发，每次调用 5 段，共 100 个结果 ----
    # 用产品代码加载五条音频后拼成一条长音频，切段边界固定，其余全部走产品代码
    import numpy as np

    wavs = [nano_runtime._load_waveform(paths[n]) for n in NAMES]
    # 前置静音要让总时长超过 MAX_SEGMENT_SEC（60 秒），否则 transcribe_local 直接当单段处理
    pieces, bounds, pos = [np.zeros(40 * SR, dtype=np.float32)], [], 40 * SR
    for w in wavs:
        bounds.append((pos * 1000 // SR, (pos + len(w)) * 1000 // SR))
        pieces += [w, np.zeros(2 * SR, dtype=np.float32)]
        pos += len(w) + 2 * SR
    long_wav = np.concatenate(pieces)
    nano_runtime._load_waveform = lambda p: long_wav
    nano_runtime._vad_segments = lambda w: [
        (s, e, w[s * SR // 1000 : e * SR // 1000]) for s, e in bounds
    ]
    print(f"[multi] 长音频 {len(long_wav) // SR}s，固定 {len(bounds)} 段: {bounds}", flush=True)

    def task(_):
        return [nano_runtime.transcribe_local("/tmp/verify_multi.wav") for _ in range(10)]

    t1 = time.time()
    with ThreadPoolExecutor(max_workers=2) as ex:
        rounds = list(ex.map(task, range(2)))
    total = bad = 0
    mismatches = []
    for task_rounds in rounds:
        for out in task_rounds:
            segs = out["sentence_info"]
            for i, name in enumerate(NAMES):
                total += 1
                got = segs[i]["text"] if i < len(segs) else None
                if got != baseline[name]["text"]:
                    bad += 1
                    mismatches.append(
                        {"name": name, "got": got, "expected": baseline[name]["text"]}
                    )
    REPORT["concurrent"] = {
        "results": total,
        "mismatch": bad,
        "sec": round(time.time() - t1, 1),
        "items": mismatches,
    }
    print(f"[concurrent] results={total} mismatch={bad} {time.time() - t1:.1f}s", flush=True)
    for m in mismatches:
        print(f"    MISMATCH {m}", flush=True)
    expect(total == 100, "并发结果数", f"got={total}")
    expect(bad <= 2, "并发不一致数不超过 2", f"got={bad}")

    # ---- 3) 引擎子进程崩溃 ----
    children = subprocess.run(
        ["pgrep", "-P", str(os.getpid()), "-f", "EngineCore"], capture_output=True, text=True
    ).stdout.split()
    print(f"[engine-death] EngineCore pids={children}", flush=True)
    expect(len(children) >= 1, "找到本脚本的引擎子进程")
    if children:
        subprocess.run(["kill", "-9", *children], check=False)
        time.sleep(1)
        t2 = time.time()
        try:
            nano_runtime.transcribe_local(paths["zh"])
            expect(False, "引擎崩溃后调用报错", "没有报错")
        except nano_runtime.EngineError as exc:
            elapsed = time.time() - t2
            print(f"[engine-death] EngineError after {elapsed:.2f}s: {exc}", flush=True)
            expect(elapsed < 10, "引擎崩溃后数秒内报错", f"{elapsed:.2f}s")
        status = nano_runtime.get_status()
        print(f"[engine-death] status={status}", flush=True)
        expect(status["available"] is False, "崩溃后 /health 报告不可用")

    (Path.cwd() / "verify-cpu-engine.json").write_text(
        json.dumps(REPORT, ensure_ascii=False, indent=2)
    )
    print(
        f"[done] unexpected={len(REPORT['unexpected'])} verify-cpu-engine.json written", flush=True
    )
    return 1 if REPORT["unexpected"] else 0


if __name__ == "__main__":
    sys.exit(main())
