"""nano_engine 单元测试：常驻事件循环线程与转接头（假引擎，不依赖 vLLM / funasr）。"""

import asyncio
import threading
import time

import pytest

from app.services.nano_engine import AsyncEngineAdapter, LoopThread


class _Out:
    """假引擎的一条输出。"""

    def __init__(self, prompt: str, final: bool):
        self.prompt = prompt
        self.final = final


class FakeAsyncEngine:
    """按 prompt 决定延迟与是否出错的假引擎。prompt 格式为“<名称>:<延迟秒数>”，名称为 bad 时出错。"""

    def __init__(self, abort_error: Exception | None = None):
        self.calls = 0
        self.aborted: list[list[str]] = []
        self._abort_error = abort_error

    async def generate(self, prompt, sampling_params, request_id):
        self.calls += 1
        name, _, delay = prompt.partition(":")
        await asyncio.sleep(float(delay or 0))
        if name == "bad":
            raise ValueError("boom")
        yield _Out(prompt, final=False)
        yield _Out(prompt, final=True)

    async def abort(self, request_ids):
        if self._abort_error is not None:
            raise self._abort_error
        self.aborted.append(list(request_ids))


def _adapter(fake, timeout_for=lambda n: 5.0) -> AsyncEngineAdapter:
    return AsyncEngineAdapter(fake, LoopThread(), timeout_for)


def test_generate_returns_in_order():
    fake = FakeAsyncEngine()
    adapter = _adapter(fake)
    prompts = ["a:0.05", "b:0.01", "c:0.03"]  # 完成顺序与提交顺序不同

    outs = adapter.generate(prompts, sampling_params=None)

    assert [o.prompt for o in outs] == prompts
    assert all(o.final for o in outs)


def test_concurrent_calls_isolated():
    fake = FakeAsyncEngine()
    adapter = _adapter(fake)
    start = threading.Barrier(4)
    results: dict[str, list[str]] = {}

    def worker(tag: str):
        prompts = [f"{tag}{i}:0.0{i + 1}" for i in range(3)]
        start.wait(timeout=5)
        outs = adapter.generate(prompts, sampling_params=None)
        results[tag] = [o.prompt for o in outs]

    threads = [threading.Thread(target=worker, args=(f"t{i}-",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert fake.calls == 12
    for i in range(4):
        assert results[f"t{i}-"] == [f"t{i}-{j}:0.0{j + 1}" for j in range(3)]


def test_empty_prompts_returns_empty_without_engine():
    fake = FakeAsyncEngine()
    adapter = _adapter(fake)

    assert adapter.generate([], sampling_params=None) == []
    assert fake.calls == 0


def test_timeout_aborts_all_requests():
    fake = FakeAsyncEngine()
    adapter = _adapter(fake, timeout_for=lambda n: 0.05)
    began = time.monotonic()

    with pytest.raises(TimeoutError):
        adapter.generate(["x:1", "y:1"], sampling_params=None)

    assert time.monotonic() - began < 1.0
    assert len(fake.aborted) == 1
    aborted = fake.aborted[0]
    assert len(aborted) == 2
    assert all(rid.startswith("nano-") for rid in aborted)
    assert len(set(aborted)) == 2


def test_timeout_raised_even_if_abort_fails():
    fake = FakeAsyncEngine(abort_error=RuntimeError("abort failed"))
    adapter = _adapter(fake, timeout_for=lambda n: 0.05)

    with pytest.raises(TimeoutError):
        adapter.generate(["x:1"], sampling_params=None)


def test_request_error_propagates_and_engine_still_usable():
    fake = FakeAsyncEngine()
    adapter = _adapter(fake)

    with pytest.raises(ValueError):
        adapter.generate(["ok:0", "bad:0"], sampling_params=None)

    outs = adapter.generate(["ok2:0"], sampling_params=None)
    assert [o.prompt for o in outs] == ["ok2:0"]


def test_call_sync_runs_on_loop_thread_and_propagates_errors():
    loop = LoopThread()

    def raiser():
        raise RuntimeError("boom")

    assert loop.call_sync(lambda: threading.get_ident()) != threading.get_ident()
    with pytest.raises(RuntimeError):
        loop.call_sync(raiser)


def test_module_import_is_light():
    """没有安装 vLLM / funasr / torch 的开发机也必须能导入本模块。"""
    import sys

    import app.services.nano_engine  # noqa: F401

    assert "vllm" not in sys.modules and "funasr" not in sys.modules and "torch" not in sys.modules


def test_funasr_internals_present():
    """引擎子类依赖的 funasr 内部名称（设计 §5）；升级 funasr 后此用例应先失败。"""
    iv = pytest.importorskip("funasr.models.fun_asr_nano.inference_vllm")
    assert callable(iv.prepare_vllm_model_dir) and callable(iv._resolve_vllm_dtype)
    assert isinstance(iv.dtype_map, dict)
    assert callable(iv.FunASRNanoVLLM._load_audio_components)
    assert callable(iv.FunASRNanoVLLM._load_embedding_layer)
