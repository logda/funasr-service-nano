"""Nano 引擎的并发基础设施：常驻事件循环线程与 vLLM 在线引擎的转接头。

模块顶层只导入标准库。vLLM 和 funasr 只在函数内部导入，
使没有安装它们的开发机也能导入本模块并运行常规测试。
"""

import asyncio
import itertools
import logging
import os
import threading
from typing import Any, Callable, TypeVar

from app.core.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

# 转接头的等待时间比调用时限多出的秒数，作为第二道保险
LOOP_WAIT_GRACE_SEC = 30

# 一次引擎调用的最短时限（秒）
ENGINE_TIMEOUT_MIN_SEC = 120

_loop = None
_loop_lock = threading.Lock()


class LoopThread:
    """在独立线程里持续运行一个 asyncio 事件循环。"""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self._started = threading.Event()
        threading.Thread(target=self._run, name="nano-vllm-loop", daemon=True).start()
        self._started.wait()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self._started.set()
        self.loop.run_forever()

    def call_sync(self, fn: Callable[[], T]) -> T:
        """在本线程里执行一个普通函数并等待结果，异常原样抛给调用方。"""
        box: dict[str, Any] = {}
        done = threading.Event()

        def _run():
            try:
                box["value"] = fn()
            except BaseException as exc:
                box["error"] = exc
            finally:
                done.set()

        self.loop.call_soon_threadsafe(_run)
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["value"]

    def run(self, coro, timeout: float | None = None) -> Any:
        """在本线程里执行一个协程并等待结果，超时抛 TimeoutError。"""
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)


def get_loop() -> LoopThread:
    """返回进程内唯一的 LoopThread。"""
    global _loop
    if _loop is None:
        with _loop_lock:
            if _loop is None:
                _loop = LoopThread()
    return _loop


def engine_timeout_sec(n_segments: int) -> float:
    """一次引擎调用允许等待的秒数：不低于下限，并按段数累加。"""
    per_segment = settings.ENGINE_TIMEOUT_PER_SEGMENT_SEC
    return float(max(ENGINE_TIMEOUT_MIN_SEC, n_segments * per_segment))


class AsyncEngineAdapter:
    """把 vLLM 在线引擎包装成与离线 LLM.generate 同形的同步接口。

    每个 prompt 带独立的请求编号，结果按编号各自取回，因此多个线程可以同时调用。
    超过时限后中止本次的全部请求并抛出 TimeoutError；其他异常原样抛出。
    """

    def __init__(self, engine, loop: LoopThread, timeout_for: Callable[[int], float]):
        self._engine = engine
        self._loop = loop
        self._timeout_for = timeout_for
        self._ids = itertools.count()

    def generate(self, prompts: list, sampling_params, use_tqdm: bool = False) -> list:
        if not prompts:
            return []
        request_ids = [f"nano-{os.getpid()}-{next(self._ids)}" for _ in prompts]
        timeout = self._timeout_for(len(prompts))
        return self._loop.run(
            self._gather(prompts, sampling_params, request_ids, timeout), timeout + LOOP_WAIT_GRACE_SEC
        )

    async def _gather(self, prompts, sampling_params, request_ids, timeout):
        async def consume(prompt, request_id):
            final = None
            async for output in self._engine.generate(
                prompt=prompt, sampling_params=sampling_params, request_id=request_id
            ):
                final = output
            return final

        try:
            return await asyncio.wait_for(
                asyncio.gather(*(consume(p, r) for p, r in zip(prompts, request_ids))), timeout
            )
        except TimeoutError:
            await self._abort(request_ids)
            raise

    async def _abort(self, request_ids):
        try:
            await self._engine.abort(request_ids)
        except Exception:
            # 中止失败不能掩盖超时本身
            logger.warning("中止引擎请求失败: %s", request_ids, exc_info=True)


def build_nano_engine(
    model_dir: str,
    device: str,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    max_model_len: int,
    *,
    dtype: str = "bf16",
):
    """创建 Nano 引擎：音频编码沿用 funasr，LLM 解码改走 vLLM 在线引擎（AsyncLLM）。

    子类只替换构造过程，generate() 仍是 funasr 的实现；
    它通过 self.vllm_engine.generate 调用上面的转接头，于是各请求带独立编号、可并发进入。
    """
    import torch
    from funasr.models.fun_asr_nano import inference_vllm as iv
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    class NanoAsyncEngine(iv.FunASRNanoVLLM):
        def __init__(self):
            # 与父类构造函数的前几步一致：精度处理、模型目录、音频部件
            self.device = device
            self.dtype = dtype
            self.torch_dtype = iv.dtype_map.get(dtype, torch.bfloat16)
            self.model_dir = model_dir
            vllm_model_dir = iv.prepare_vllm_model_dir(model_dir)
            self._load_audio_components(model_dir)

            args = AsyncEngineArgs(
                enable_prompt_embeds=True,
                model=vllm_model_dir,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                dtype=iv._resolve_vllm_dtype(dtype),
                trust_remote_code=True,
            )
            # 引擎只能在自己的事件循环线程里创建
            self._async_engine = get_loop().call_sync(lambda: AsyncLLM.from_engine_args(args))
            self.tokenizer = self._async_engine.tokenizer
            self._load_embedding_layer(model_dir)
            self.vllm_engine = AsyncEngineAdapter(self._async_engine, get_loop(), engine_timeout_sec)

        @property
        def errored(self) -> bool:
            """引擎子进程崩溃后为 True，之后调用都会失败，需要重启实例。"""
            return bool(self._async_engine.errored)

    return NanoAsyncEngine()
