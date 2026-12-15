# CAM++ 说话人分离集成实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `asr-service-nano` 中按请求参数可选开启 `cam++` 说话人分离，输出与老服务兼容的 `"Speaker 1"` / `"Speaker 2"` 标签，同时保持默认关闭路径零性能回退。

**Architecture:** 新增 `app/services/speaker_diarization.py`，将纯 Python 的“句末标点 + CTC 字级时间戳二次切句”和“重叠归属重编号”与懒加载的 `cam++` 声纹提取/谱聚类分层实现。`nano_runtime.transcribe_local` 在 `enable_speaker=True` 时强制走 VAD，并用单线程执行器使 GPU 上的 vLLM 解码与 CPU（默认）上的 `cam++` 声纹聚类并发执行；API、Redis 任务层和 Worker 透传 `enable_speaker` 并将 `spk` 索引映射为 `"Speaker N"`。

**Tech Stack:** Python 3.12、FastAPI、Redis 5.0 Streams/Hash、FunASR（固定提交 `e42443f55971d0c804dcf2973fdd2e6e09bd5611`，含 `campplus` / `ClusterBackend`）、NumPy、pytest、fakeredis。

**Spec:** `docs/superpowers/specs/2026-12-15-campp-speaker-diarization-design.md`

## Global Constraints

- 不修改 `pyproject.toml`、`uv.lock` 与 `requirements-gpu.txt` 的依赖包集合（`scipy`、`librosa`、`umap_learn`、`scikit-learn` 已由锁定的 FunASR 源码安装提供）。
- `app/services/speaker_diarization.py` 模块顶层只允许导入标准库、`numpy` 与项目内 `app.core.config` / `EngineError`；`torch`、`funasr` 等重依赖必须在函数内部懒导入，保证 Mac 无 GPU 开发机可运行 `uv run pytest`。
- Redis 5.0.0 standalone 兼容约束不变：不引入任何 6.2+/7.0 命令；存量任务 Hash 缺少 `enable_speaker` 字段时按 `"0"`（关闭）处理。
- `enable_speaker=False`（默认）时：短音频（≤60s）继续直通不跑 VAD、不触发 `cam++` 模型加载、不做二次切句、`segments[].speaker` 恒为 `None`。
- `GET /health` 增量返回 `speaker_available: bool`，且**绝不触发** `cam++` 模型冷加载。
- 代码风格：`uv run ruff check` 零警告（规则 E/F/I，行宽 100）；中文注释与既有代码保持一致。

## Review Focus

1. **英文小数点与省略号误切句**：文本含 `"版本 3.14 发布。"` 或 `"等等……好的！"` 时，`3.14` 中的英文句点不能把数字劈成两句，连续标点不能产出空句（Task 2 测试覆盖）。
2. **LLM 文本全为标点或末尾孤立标点碎片**：子句去除标点空白后无有效字符时，必须并入相邻句而非产出零长度或无时间戳的空段（Task 2 测试覆盖）。
3. **长音频（≥2048 声纹窗，约 25 分钟以上）触发 `UmapHdbscan` 返回 `-1` 噪声标签或跳号簇**：直接送入 `ClusterBackend.merge_by_cos` 会因空簇均值产生 `NaN` 崩溃，必须在合并前把 `-1` 归入最近有效簇（全 `-1` 归 `0`）并压缩连续标签（Task 3 测试覆盖）。
4. **`SPK_ENABLED=false` 时直传文件并带 `enable_speaker=true`**：HTTP 400 校验必须先于 `save_upload` 落盘与 Redis 登记，不留孤儿文件与任务记录（Task 5 测试覆盖）。
5. **升级期存量任务兼容**：Redis Hash 无 `enable_speaker` 键，或 mock `transcribe_local` 返回旧格式 `"spk": 0` 但任务未开启 `enable_speaker` 时，Worker 输出的 `segments[].speaker` 必须仍为 `None`（Task 5 测试覆盖）。

---

### Task 1: 配置项、Schema 与模型下载脚本扩展

**Files:**
- Modify: `app/core/config.py`
- Modify: `.env.example`
- Modify: `app/schemas/asr.py`
- Modify: `scripts/download_models.py`
- Modify: `Dockerfile.gpu`
- Test: `tests/test_config_schemas.py`、`tests/test_delivery.py`

**Interfaces:**
- Produces:
  - `settings.SPK_ENABLED: bool = True`
  - `settings.FUNASR_SPK_MODEL: str = "iic/speech_campplus_sv_zh-cn_16k-common"`
  - `settings.SPK_MODEL_REVISION: str = ""`
  - `settings.SPK_DEVICE: str = "cpu"`
  - `settings.SPK_MERGE_THR: float = 0.78`
  - `HealthResponse.speaker_available: bool = False`
  - `scripts.download_models._verify(target: Path, model_id: str) -> None`（支持 CAM++ `.bin`/`.pt` 权重校验）与 `--skip-spk` CLI 参数

- [ ] **Step 1: 在 `tests/test_config_schemas.py` 与 `tests/test_delivery.py` 中写失败测试**

```python
# tests/test_config_schemas.py 追加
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
```

```python
# tests/test_delivery.py 追加
def test_spk_cluster_import_smoke_gate():
    text = DOCKERFILE.read_text()
    assert "ClusterBackend" in text and "umap" in text
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_config_schemas.py tests/test_delivery.py -v`
Expected: FAIL（缺少 `SPK_ENABLED`、`speaker_available`、`SPK_MODEL_ID` 与 Dockerfile 冒烟项）

- [ ] **Step 3: 实现配置、Schema、下载脚本与 Dockerfile 冒烟校验**

1. `app/core/config.py` 与 `.env.example`：在 `TIMESTAMP_ENABLED` 附近加入上述 5 个 SPK 配置项及中文注释。
2. `app/schemas/asr.py`：`SegmentItem` 注释更新（开启说话人时为 `"Speaker 1/2/..."`，未开启为 `None`）；`HealthResponse` 增加 `speaker_available: bool = False`。
3. `scripts/download_models.py`：
   - 定义 `SPK_MODEL_ID = "iic/speech_campplus_sv_zh-cn_16k-common"`（默认使用 `settings.FUNASR_SPK_MODEL`）与 `SPK_REVISION = "v2.0.2"`（可被 `settings.SPK_MODEL_REVISION` 覆盖）；
   - `_has_weights(target, model_id)`：CAM++ 模型检查 `(target / "campplus_cn_common.bin").exists() or any(target.glob("*.pt"))` 且存在 `config.yaml` 或 `configuration.json`；Nano 与 VAD 保持检查 `config.yaml` + `model.pt`；`_download` 的跳过判断与 `_verify` 共用此规则；
   - `main()` 增加 `--skip-spk` 参数，未传时默认把 `(settings.FUNASR_SPK_MODEL, settings.SPK_MODEL_REVISION or SPK_REVISION)` 加入下载队列。
4. `Dockerfile.gpu`：在构建期冒烟闸门追加一行：
   `RUN /app/.venv/bin/python -c "import scipy, sklearn, umap; from funasr.models.campplus.cluster_backend import ClusterBackend"`

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_config_schemas.py tests/test_delivery.py -v && uv run ruff check app/core/config.py app/schemas/asr.py scripts/download_models.py tests/test_config_schemas.py tests/test_delivery.py`
Expected: 全部 PASS，ruff 无警告

- [ ] **Step 5: 提交**

```bash
git add app/core/config.py .env.example app/schemas/asr.py scripts/download_models.py Dockerfile.gpu tests/test_config_schemas.py tests/test_delivery.py
git commit -m "feat(config): add CAM++ speaker settings, health schema field, and model download support"
```

---

### Task 2: 句末标点 + CTC 字级时间戳二次切句与说话人重叠归属（纯 Python 层）

**Files:**
- Create: `app/services/speaker_diarization.py`
- Create: `tests/test_speaker_diarization.py`

**Interfaces:**
- Produces:
  - `split_segment_by_punctuation(text: str, seg_start_ms: int, seg_end_ms: int, raw_timestamps: list[dict] | None, *, timestamp_enabled: bool = True) -> list[dict]`
    - 返回元素结构：`{"text": str, "start": int, "end": int, "timestamp": list[list[int]]}`（时间均为全文件绝对毫秒）
  - `assign_speakers(sentences: list[dict], sd_time_list: list[tuple[float, float, int]] | list[list]) -> list[dict]`
    - 原地并返回写入 `"spk": int`（按首次出现顺序从 `0` 连续编号）后的 `sentences`

- [ ] **Step 1: 在 `tests/test_speaker_diarization.py` 中写纯逻辑层失败测试**

覆盖用例：
```python
def test_split_single_sentence_unchanged():
    ts = [{"token": "你", "start_time": 0.1, "end_time": 0.3}, {"token": "好", "start_time": 0.3, "end_time": 0.6}]
    out = split_segment_by_punctuation("你好。", 1000, 2000, ts)
    assert out == [{"text": "你好。", "start": 1000, "end": 2000, "timestamp": [[1100, 1300], [1300, 1600]]}]


def test_split_multi_sentences_exact_token_alignment_and_quotes():
    ts = [
        {"token": "你", "start_time": 0.2, "end_time": 0.5},
        {"token": "好", "start_time": 0.5, "end_time": 0.9},
        {"token": "请", "start_time": 1.5, "end_time": 1.8},
        {"token": "讲", "start_time": 1.8, "end_time": 2.2},
    ]
    out = split_segment_by_punctuation("“你好！”请讲。", 10000, 13000, ts)
    assert [s["text"] for s in out] == ["“你好！”", "请讲。"]
    assert out[0]["start"] == 10200 and out[0]["end"] == 10900
    assert out[0]["timestamp"] == [[10200, 10500], [10500, 10900]]
    assert out[1]["start"] == 11500 and out[1]["end"] == 12200
    assert out[1]["timestamp"] == [[11500, 11800], [11800, 12200]]


def test_split_preserves_decimal_and_ellipsis_without_empty_clauses():
    ts = [
        {"token": "版", "start_time": 0.0, "end_time": 0.2},
        {"token": "本", "start_time": 0.2, "end_time": 0.4},
        {"token": "3", "start_time": 0.4, "end_time": 0.5},
        {"token": "14", "start_time": 0.5, "end_time": 0.7},
        {"token": "好", "start_time": 1.0, "end_time": 1.2},
    ]
    out = split_segment_by_punctuation("版本3.14……好！…", 0, 1500, ts)
    # 小数点不切句；末尾孤立标点“…”并入前句，不产生空句
    assert [s["text"] for s in out] == ["版本3.14……好！…"]


def test_split_token_count_mismatch_interpolates_monotonically():
    # LLM 文本 6 个有效字符，CTC 只有 2 个粗粒度 token
    ts = [
        {"token": "hello", "start_time": 0.5, "end_time": 1.5},
        {"token": "world", "start_time": 2.0, "end_time": 3.0},
    ]
    out = split_segment_by_punctuation("一二！三四？五六。", 0, 4000, ts)
    assert len(out) == 3
    for i, seg in enumerate(out):
        assert 0 <= seg["start"] <= seg["end"] <= 4000
        if i > 0:
            assert seg["start"] >= out[i - 1]["start"]


def test_split_degrades_when_timestamps_missing_or_disabled():
    assert split_segment_by_punctuation("甲。乙。", 500, 2500, None) == [
        {"text": "甲。乙。", "start": 500, "end": 2500, "timestamp": []}
    ]
    bad_ts = [{"token": "甲", "start_time": "bad", "end_time": 1.0}]
    assert split_segment_by_punctuation("甲。乙。", 500, 2500, bad_ts) == [
        {"text": "甲。乙。", "start": 500, "end": 2500, "timestamp": []}
    ]
    valid_ts = [{"token": "甲", "start_time": 0.1, "end_time": 0.2}, {"token": "乙", "start_time": 0.3, "end_time": 0.4}]
    assert split_segment_by_punctuation("甲。乙。", 500, 2500, valid_ts, timestamp_enabled=False) == [
        {"text": "甲。乙。", "start": 500, "end": 2500, "timestamp": []}
    ]


def test_assign_speakers_cumulative_overlap_nearest_and_renumber():
    # 说话人 5 在两小段累计重叠 700ms > 说话人 2 单段 600ms；最后一句无重叠，就近归属；最终按出现顺序重编号 0, 1
    sd = [(0.0, 0.4, 5), (0.4, 1.0, 2), (1.0, 1.3, 5), (5.0, 6.0, 9)]
    sents = [
        {"text": "第一句", "start": 0, "end": 1300},
        {"text": "第二句", "start": 400, "end": 950},
        {"text": "边缘句", "start": 4800, "end": 4900},
    ]
    out = assign_speakers(sents, sd)
    assert [s["spk"] for s in out] == [0, 1, 2]  # 原始 5 -> 0, 2 -> 1, 9 -> 2


def test_assign_speakers_empty_sd_defaults_zero():
    sents = [{"text": "单句", "start": 0, "end": 1000}]
    assert assign_speakers(sents, [])[0]["spk"] == 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_speaker_diarization.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'app.services.speaker_diarization'`

- [ ] **Step 3: 在 `app/services/speaker_diarization.py` 实现 `split_segment_by_punctuation` 与 `assign_speakers`**

实现要点：
- 句末切分正则：`re.finditer(r".+?(?:[。！？!?；;]+|(?:(?<!\d)\.(?!\d))+)[”’」』\"'）)]*|.+$", text.strip(), flags=re.S)`（英文句号 `.` 前后均不能是数字，避免劈开 `3.14`；`……` 不作为句末断开符）。
- 切出的子句用正则去除标点与空白计算有效字符数 `content_len`；若某个子句 `content_len == 0`（纯标点尾巴如 `"…"`），并入前一个子句（若在句首则并入后一个子句）。合并后若 `len(clauses) <= 1`，返回原段 `[seg_start_ms, seg_end_ms]` 与偏移后的全段字级 `timestamp`。
- 解析 `raw_timestamps`：任一条缺少 `start_time`/`end_time` 或非数值则整段视为无时间戳，返回单条原段、`timestamp=[]`。
- 多子句对齐：
  - 每个有效 token 提取去除空白/标点后的长度（至少计 1），建立 token 累计字符区间；
  - 按子句累计有效字符占比映射到对应 `[first_tok_idx, last_tok_idx]`：若落入独立 token 范围，子句 `start = tok[first].start_ms`、`end = tok[last].end_ms`，并归属该索引范围内的字级 `timestamp`；若多个短子句挤在同一 token 上导致区间退化，在 `[seg_start_ms, seg_end_ms]`（或该 token 区间）内按字符比例线性插值；
  - 夹紧到 `[seg_start_ms, seg_end_ms]` 并保证 `start <= end` 及单调不倒退。
- `assign_speakers`：按 `spk_id` 累加毫秒重叠 `max(0.0, min(s_ed, spk_ed) - max(s_st, spk_st))`；最大重叠 > 0 取最大者，否则按句中点 `(s_st + s_ed) / 2` 到区间 `[spk_st, spk_ed]` 的最短距离取最近者；最后按首次出现顺序重映射为 `0, 1, 2, ...`。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_speaker_diarization.py -v && uv run ruff check app/services/speaker_diarization.py tests/test_speaker_diarization.py`
Expected: 7 passed，ruff 无警告

- [ ] **Step 5: 提交**

```bash
git add app/services/speaker_diarization.py tests/test_speaker_diarization.py
git commit -m "feat(spk): add punctuation sentence splitter and overlap speaker attribution"
```

---

### Task 3: CAM++ 模型懒加载、声纹切窗推理与安全谱聚类

**Files:**
- Modify: `app/services/speaker_diarization.py`
- Modify: `tests/test_speaker_diarization.py`

**Interfaces:**
- Produces (in `app/services/speaker_diarization.py`):
  - `is_available() -> bool`：`bool(settings.SPK_ENABLED and not _spk_load_failed)`（不触发模型加载）
  - `sanitize_cluster_labels(labels: np.ndarray, embs: np.ndarray) -> np.ndarray`：消除 `-1` 噪声标签与空簇跳号
  - `diarize_segments(segments: list[tuple[int, int, np.ndarray]]) -> list[tuple[float, float, int]]`：输入 VAD 段 `[(start_ms, end_ms, wav_16k), ...]`，输出 `[(start_sec, end_sec, spk_id), ...]`

- [ ] **Step 1: 在 `tests/test_speaker_diarization.py` 追加模型加载、聚类清洗与 `diarize_segments` 失败测试**

```python
def test_sanitize_cluster_labels_handles_noise_and_gaps():
    embs = np.array(
        [[1.0, 0.0], [0.95, 0.05], [0.0, 1.0], [0.05, 0.95], [0.9, 0.1]],
        dtype=np.float32,
    )
    # 含跳号簇 (0, 3) 与 HDBSCAN 噪声 (-1，靠近簇 0)
    raw = np.array([0, 0, 3, 3, -1], dtype=np.int64)
    clean = sanitize_cluster_labels(raw, embs)
    assert clean.tolist() == [0, 0, 1, 1, 0]

    # 全为 -1 时兜底全 0
    all_noise = sanitize_cluster_labels(np.array([-1, -1]), embs[:2])
    assert all_noise.tolist() == [0, 0]


def test_is_available_does_not_load_model_and_tracks_failure(monkeypatch):
    from app.services import speaker_diarization as sd

    called = []
    monkeypatch.setattr(sd, "_spk_model", None)
    monkeypatch.setattr(sd, "_spk_load_failed", False)
    monkeypatch.setattr(sd, "_build_spk_model", lambda: called.append(1) or object())

    assert sd.is_available() is True
    assert called == []  # 查询状态绝不触发冷加载

    monkeypatch.setattr(settings, "SPK_ENABLED", False)
    assert sd.is_available() is False
    monkeypatch.setattr(settings, "SPK_ENABLED", True)

    def _boom():
        raise RuntimeError("missing campplus weights")

    monkeypatch.setattr(sd, "_build_spk_model", _boom)
    with pytest.raises(sd.SpkEngineError):
        sd._get_spk_model()
    assert sd.is_available() is False


def test_diarize_segments_pipeline_with_fakes(monkeypatch):
    from app.services import speaker_diarization as sd

    wav_a = np.zeros(16000 * 2, dtype=np.float32)
    wav_b = np.ones(16000 * 2, dtype=np.float32)

    class _FakeSpkModel:
        def generate(self, input, cache=None, is_final=True):
            return [{"spk_embedding": np.array([[1.0, 0.0] if i == 0 else [0.0, 1.0]], dtype=np.float32)} for i in range(len(input))]

    monkeypatch.setattr(sd, "_get_spk_model", lambda: _FakeSpkModel())
    monkeypatch.setattr(
        sd,
        "_run_campplus_backend",
        lambda vad_segs, spk_model, merge_thr: [(0.0, 2.0, 0), (3.0, 5.0, 1)],
    )
    out = sd.diarize_segments([(0, 2000, wav_a), (3000, 5000, wav_b)])
    assert out == [(0.0, 2.0, 0), (3.0, 5.0, 1)]
    assert sd.diarize_segments([]) == []
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_speaker_diarization.py -v`
Expected: FAIL（`sanitize_cluster_labels`、`is_available`、`diarize_segments` 未定义）

- [ ] **Step 3: 在 `app/services/speaker_diarization.py` 实现 CAM++ 懒加载与声纹聚类封装**

实现要点：
- 定义 `class SpkEngineError(Exception)`（或在 `nano_runtime` 中统一捕获转 `EngineError`，也可直接导入 `from app.services.nano_runtime import EngineError`——为避免循环导入，在 `speaker_diarization.py` 定义 `SpkEngineError` 并在 `nano_runtime` 转为 `EngineError`，或者把 `EngineError` 放在独立处/方法内捕获包装为 `EngineError`；更简洁：在 `speaker_diarization.py` 定义 `SpkEngineError`，`diarize_segments` 失败均抛 `SpkEngineError`）。
- `sanitize_cluster_labels(labels, embs)`：
  - 提取 `valid_mask = labels >= 0`；若 `not np.any(valid_mask)`，返回 `np.zeros(len(labels), dtype=int)`；
  - 对唯一有效标签按升序计算各簇 L2 归一化中心；若存在 `labels < 0` 的噪声点，按与各簇中心的余弦相似度归入最大相似度的簇；
  - 将唯一标签重映射为连续整数 `0..K-1`，确保后续 `ClusterBackend.merge_by_cos` 不会遇到空簇。
- `_build_spk_model()`：函数内 `from funasr import AutoModel`，解析本地路径 `Path(settings.MODELS_DIR) / settings.FUNASR_SPK_MODEL`（存在目录则用本地路径，否则原样传模型 ID），调用 `AutoModel(model=model_dir, device=settings.SPK_DEVICE, disable_update=True)`。
- `_get_spk_model()`：双检锁单例；异常置 `_spk_load_failed = True` 并抛 `SpkEngineError(f"说话人模型初始化失败: {exc}")`。
- `_cluster_embeddings(cluster_backend, embs: np.ndarray, merge_thr: float) -> np.ndarray`：
  - `n = embs.shape[0]`；`n < 20` 返回 `np.zeros(n, dtype=int)`；
  - `n < 2048`：`labels = cluster_backend.spectral_cluster(embs, None)`；
  - `n >= 2048`：`labels = cluster_backend.umap_hdbscan_cluster(embs)`；
  - 统一经 `labels = sanitize_cluster_labels(np.asarray(labels), embs)` 清洗后，若 `labels.max() >= 1`，再调用 `cluster_backend.merge_by_cos(labels, embs, merge_thr)`。
- `_run_campplus_backend(vad_segs, spk_model, merge_thr)`：函数内导入 `torch`、`sv_chunk`、`postprocess`、`ClusterBackend`：
  - `chunks = sv_chunk(vad_segs)`；为空返回 `[]`；
  - 在 `_spk_infer_lock` 锁内执行 `spk_res = spk_model.generate(input=[ch[2] for ch in chunks], cache={}, is_final=True)`；
  - 拼接 `embs`（兼容 `torch.Tensor` 与 `np.ndarray`）转为 `float32` CPU `np.ndarray`；
  - `cluster = ClusterBackend(merge_thr=merge_thr)`，调 `_cluster_embeddings(cluster, embs, merge_thr)` 得 `labels`；
  - `all_sorted = sorted(chunks, key=lambda x: x[0])`（注：同步用排序索引重排或 `chunks` 本身由有序 `vad_segs` 生成天然有序；为严谨起见将 `chunks` 排序在 `spk_model.generate` 之前执行，确保 `chunks`、`embs`、`labels` 下标严格一一对应！）；
  - `sv_output = postprocess(chunks, None, labels, embs)`，返回 `[(float(st), float(ed), int(spk)) for st, ed, spk in sv_output]`。
- `diarize_segments(segments)`：空列表直接返回 `[]`；构造 `vad_segs = [[s / 1000.0, e / 1000.0, w] for s, e, w in segments if len(w) > 0]`；获取 `_get_spk_model()` 并调 `_run_campplus_backend`，捕获非 `SpkEngineError` 异常包装为 `SpkEngineError(f"说话人分离失败: {exc}")`。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_speaker_diarization.py -v && uv run ruff check app/services/speaker_diarization.py tests/test_speaker_diarization.py`
Expected: 10 passed，ruff 无警告

- [ ] **Step 5: 提交**

```bash
git add app/services/speaker_diarization.py tests/test_speaker_diarization.py
git commit -m "feat(spk): add lazy CAM++ loader, embedding extraction, and safe clustering"
```

---

### Task 4: `nano_runtime` 双路并发管线与健康状态集成

**Files:**
- Modify: `app/services/nano_runtime.py`
- Modify: `tests/test_nano_runtime.py`

**Interfaces:**
- Consumes: `speaker_diarization.{SpkEngineError, assign_speakers, diarize_segments, is_available, split_segment_by_punctuation}`
- Produces:
  - `transcribe_local(file_path: str, hotword: Optional[str] = None, language: Optional[str] = None, enable_speaker: bool = False) -> dict`
    - `enable_speaker=False` 时 `sentence_info[i]["spk"]` 为 `None`
    - `enable_speaker=True` 时 `sentence_info[i]["spk"]` 为 `int`（`0, 1, ...`）
  - `get_status() -> dict`：新增键 `"speaker_available": bool`

- [ ] **Step 1: 在 `tests/test_nano_runtime.py` 更新并新增失败测试**

1. 将现有 `test_assemble_result_shape` 中 `assert out["sentence_info"][1]["spk"] == 0` 更新为 `assert out["sentence_info"][1]["spk"] is None`（并在传入 `"spk": 1` 时断言原样保留 `1`）；将 `test_get_status_shape` 的键集合更新为包含 `"speaker_available"`。
2. 新增以下测试：

```python
def test_enable_speaker_forces_vad_on_short_audio_and_splits_sentences(monkeypatch):
    from app.services import speaker_diarization as sd

    wav = _wav(10)  # 10s 短音频（<= 60s）
    vad_called = []

    def _fake_vad(w):
        vad_called.append(True)
        return [(500, 9500, w[500 * 16 : 9500 * 16])]

    fake = _FakeEngine(
        [
            {
                "text": "你好！我是李雷。",
                "timestamps": [
                    {"token": "你", "start_time": 0.0, "end_time": 0.3},
                    {"token": "好", "start_time": 0.3, "end_time": 0.8},
                    {"token": "我", "start_time": 3.0, "end_time": 3.3},
                    {"token": "是", "start_time": 3.3, "end_time": 3.6},
                    {"token": "李", "start_time": 3.6, "end_time": 4.0},
                    {"token": "雷", "start_time": 4.0, "end_time": 4.5},
                ],
            }
        ]
    )
    monkeypatch.setattr(nano_runtime, "_load_waveform", lambda p: wav)
    monkeypatch.setattr(nano_runtime, "_vad_segments", _fake_vad)
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: fake)
    monkeypatch.setattr(sd, "diarize_segments", lambda segs: [(0.5, 2.0, 0), (3.0, 6.0, 1)])

    out = nano_runtime.transcribe_local("/tmp/dialog.wav", enable_speaker=True)
    assert vad_called == [True]
    assert [s["text"] for s in out["sentence_info"]] == ["你好！", "我是李雷。"]
    assert [s["spk"] for s in out["sentence_info"]] == [0, 1]


def test_enable_speaker_runs_vllm_and_campp_concurrently(monkeypatch):
    import threading
    from app.services import speaker_diarization as sd

    barrier = threading.Barrier(2, timeout=2)

    class _BarrierEngine:
        def generate(self, wavs, **kwargs):
            barrier.wait()  # 若串行执行，此处会超时抛 BrokenBarrierError
            return [{"text": "并发测试。", "timestamps": []}]

    def _barrier_diarize(segs):
        barrier.wait()
        return [(0.0, 5.0, 0)]

    monkeypatch.setattr(nano_runtime, "_load_waveform", lambda p: _wav(5))
    monkeypatch.setattr(nano_runtime, "_vad_segments", lambda w: [(0, 5000, w)])
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: _BarrierEngine())
    monkeypatch.setattr(sd, "diarize_segments", _barrier_diarize)

    out = nano_runtime.transcribe_local("/tmp/p.wav", enable_speaker=True)
    assert out["sentence_info"][0]["spk"] == 0


def test_enable_speaker_ctc_degraded_assigns_segment_level_speaker(monkeypatch):
    from app.services import speaker_diarization as sd

    fake = _FakeEngine([{"text": "第一句。第二句。"}])  # 无 CTC timestamps
    monkeypatch.setattr(nano_runtime, "_load_waveform", lambda p: _wav(10))
    monkeypatch.setattr(nano_runtime, "_vad_segments", lambda w: [(1000, 8000, w[: 7 * 16000])])
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: fake)
    monkeypatch.setattr(sd, "diarize_segments", lambda segs: [(1.0, 8.0, 2)])

    out = nano_runtime.transcribe_local("/tmp/deg.wav", enable_speaker=True)
    assert len(out["sentence_info"]) == 1  # 降级为 VAD 段级，不强拆
    assert out["sentence_info"][0]["spk"] == 0  # 首次出现重编号为 0


def test_enable_speaker_error_converted_to_engine_error(monkeypatch):
    from app.services import speaker_diarization as sd

    fake = _FakeEngine([{"text": "好。"}])
    monkeypatch.setattr(nano_runtime, "_load_waveform", lambda p: _wav(5))
    monkeypatch.setattr(nano_runtime, "_vad_segments", lambda w: [(0, 5000, w)])
    monkeypatch.setattr(nano_runtime, "_get_engine", lambda: fake)

    def _fail(segs):
        raise sd.SpkEngineError("cam++ boom")

    monkeypatch.setattr(sd, "diarize_segments", _fail)
    with pytest.raises(EngineError, match="cam\\+\\+ boom"):
        nano_runtime.transcribe_local("/tmp/err.wav", enable_speaker=True)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_nano_runtime.py -v`
Expected: FAIL（`transcribe_local` 不接受 `enable_speaker`，`get_status` 无 `speaker_available`）

- [ ] **Step 3: 修改 `app/services/nano_runtime.py`**

1. `assemble_result`：`"spk": seg.get("spk")`（不再硬编码 `0`）。
2. `transcribe_local(file_path, hotword=None, language=None, enable_speaker=False)`：
   - 当 `not enable_speaker and dur_ms <= settings.MAX_SEGMENT_SEC * 1000` 时直通 `[(0, dur_ms, wav)]`；否则（含 `enable_speaker=True` 的所有音频）调用 `_vad_segments(wav)`。
   - `enable_speaker=False` 时维持原路径不变。
   - `enable_speaker=True` 时：用 `ThreadPoolExecutor(max_workers=1)` 提交 `speaker_diarization.diarize_segments(segments)`，主线程同时跑 `engine.generate(...)`；等待两者完成后，逐段用 `split_segment_by_punctuation(res.get("text", ""), start, end, res.get("timestamps"), timestamp_enabled=settings.TIMESTAMP_ENABLED)` 展开 `segs`，再调用 `assign_speakers(segs, sd_time_list)` 写入 `spk`。捕获 `SpkEngineError` 转为 `EngineError(str(exc))`。
3. `get_status()`：增加 `"speaker_available": speaker_diarization.is_available()`。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_nano_runtime.py -v && uv run ruff check app/services/nano_runtime.py tests/test_nano_runtime.py`
Expected: 全部 PASS，ruff 无警告

- [ ] **Step 5: 提交**

```bash
git add app/services/nano_runtime.py tests/test_nano_runtime.py
git commit -m "feat(runtime): run CAM++ diarization in parallel with vLLM when enable_speaker=True"
```

---

### Task 5: 任务层、API 端点与 Worker 全链路接通 + 文档与 GPU 冒烟同步

**Files:**
- Modify: `app/services/task_store.py`
- Modify: `app/api/v1/endpoints/asr.py`
- Modify: `app/workers/asr_worker.py`
- Modify: `tests/test_task_store.py`
- Modify: `tests/test_smoke_api.py`
- Modify: `tests/test_worker.py`
- Modify: `tests/test_smoke_fullchain.py`
- Modify: `docs/api-design.md`
- Modify: `docs/architecture-design.md`

**Interfaces:**
- Consumes:
  - `settings.SPK_ENABLED`
  - `nano_runtime.transcribe_local(file_path, hotword=..., language=..., enable_speaker=...)`
  - `HealthResponse.speaker_available`
- Produces:
  - `POST /v1/audio/transcriptions-asyn/submit` 新增可选 Form 字段 `enable_speaker: bool = Form(False)`
  - Redis `task:{uuid}` Hash 新增字段 `enable_speaker`（`"1"` / `"0"`）
  - `asr_worker._build_result(task_id: str, data: dict, language: str, *, enable_speaker: bool = False) -> dict`：仅当 `enable_speaker=True` 且 `s.get("spk") is not None` 时输出 `"Speaker {int(spk) + 1}"`，否则 `None`

- [ ] **Step 1: 在 `tests/test_task_store.py`、`tests/test_smoke_api.py`、`tests/test_worker.py` 中写失败测试**

1. `tests/test_task_store.py` 追加：
```python
def test_submit_stores_enable_speaker_flag(r):
    tid_default = task_store.submit(r, {"file_url": "https://x/a.wav"})
    assert task_store.get(r, tid_default)["enable_speaker"] == "0"

    tid_on = task_store.submit(r, {"file_url": "https://x/b.wav", "enable_speaker": True})
    assert task_store.get(r, tid_on)["enable_speaker"] == "1"
```

2. `tests/test_smoke_api.py` 追加：
```python
def test_submit_enable_speaker_stored_in_redis(client, auth_headers, fake_r):
    resp = client.post(
        SUBMIT,
        data={"file_url": "https://x/a.wav", "enable_speaker": "true"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    h = task_store.get(fake_r, resp.json()["task_id"])
    assert h["enable_speaker"] == "1"


def test_submit_enable_speaker_when_disabled_400_no_file_or_record(
    client, auth_headers, fake_r, monkeypatch
):
    monkeypatch.setattr(settings, "SPK_ENABLED", False)
    resp = client.post(
        SUBMIT,
        data={"enable_speaker": "true"},
        files={"file": ("a.wav", AUDIO, "audio/wav")},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert "SPK_ENABLED=false" in resp.json()["detail"]
    assert fake_r.keys("task:*") == []
    assert not os.path.exists(settings.UPLOAD_DIR)  # 校验先于落盘，无孤儿文件


def test_health_includes_speaker_available(client, monkeypatch):
    from app.services import nano_runtime

    monkeypatch.setattr(
        nano_runtime,
        "get_status",
        lambda: {
            "available": True,
            "model": "FunAudioLLM/Fun-ASR-Nano-2512",
            "device": "cuda:0",
            "hotword_supported": True,
            "timestamp_available": True,
            "speaker_available": True,
        },
    )
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["speaker_available"] is True
```

3. `tests/test_worker.py` 追加（并确保既有 mock `lambda p, hotword=None, language=None` 或新签名兼容——注意：既有测试里用了 `lambda p, hotword=None, language=None: _NANO_OUT`，因此 `process_one` 中当 `not enable_speaker` 时可只传 `(file_path, hotword=..., language=...)`，当 `enable_speaker` 为 `True` 时传 `enable_speaker=True`，既保持 100% 现有测试桩兼容，又清晰区分两条路径！同时验证升级期无 `enable_speaker` 字段或旧 `"spk": 0` 不会误输出 `"Speaker 1"`）：
```python
def test_process_one_with_speaker_diarization_formats_labels(r, monkeypatch, tmp_path):
    downloaded = tmp_path / "dialog.wav"

    def _download(url, task_uuid):
        downloaded.write_bytes(b"fake")
        return str(downloaded)

    received = {}

    def _transcribe(p, hotword=None, language=None, enable_speaker=False):
        received["enable_speaker"] = enable_speaker
        return {
            "key": "dialog",
            "text": "你好我是李雷",
            "timestamp": [],
            "sentence_info": [
                {"text": "你好", "start": 0, "end": 1500, "timestamp": [], "spk": 0},
                {"text": "我是李雷", "start": 2000, "end": 4000, "timestamp": [], "spk": 1},
            ],
        }

    monkeypatch.setattr(asr_worker, "download_file", _download)
    monkeypatch.setattr(asr_worker, "transcribe_local", _transcribe)
    tid = _submit_claim(r, enable_speaker=True)
    asr_worker.process_one(r, "inst-a", tid)
    assert received["enable_speaker"] is True
    res = json.loads(task_store.get(r, tid)["result"])
    assert [s["speaker"] for s in res["segments"]] == ["Speaker 1", "Speaker 2"]


def test_process_one_legacy_hash_without_enable_speaker_keeps_null(r, monkeypatch, tmp_path):
    downloaded = tmp_path / "legacy.wav"
    downloaded.write_bytes(b"fake")
    monkeypatch.setattr(asr_worker, "download_file", lambda u, t: str(downloaded))
    monkeypatch.setattr(asr_worker, "transcribe_local", lambda p, hotword=None, language=None: _NANO_OUT)
    tid = _submit_claim(r)
    r.hdel(task_store.task_key(tid), "enable_speaker")  # 模拟升级前存量任务
    asr_worker.process_one(r, "inst-a", tid)
    res = json.loads(task_store.get(r, tid)["result"])
    assert [s["speaker"] for s in res["segments"]] == [None, None]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_task_store.py tests/test_smoke_api.py tests/test_worker.py -v`
Expected: 新增用例 FAIL

- [ ] **Step 3: 实现 `task_store.py`、`endpoints/asr.py`、`asr_worker.py`、`test_smoke_fullchain.py` 与文档同步**

1. `app/services/task_store.py`：`_submit_args` 的 `mapping` 增加 `"enable_speaker": "1" if fields.get("enable_speaker") else "0"`。
2. `app/api/v1/endpoints/asr.py`：
   - `submit_transcription` 增加 `enable_speaker: bool = Form(False, description="Enable CAM++ speaker diarization")`；
   - 在 `file_url`/`file` 落盘之前校验：若 `enable_speaker and not settings.SPK_ENABLED`，抛 `HTTPException(status_code=400, detail="Speaker diarization is disabled on this service (SPK_ENABLED=false).")`；
   - `fields` 中加入 `"enable_speaker": enable_speaker`，日志补充 `enable_speaker={enable_speaker}`。
3. `app/workers/asr_worker.py`：
   - `_build_result(task_id: str, data: dict, language: str, *, enable_speaker: bool = False) -> dict`：当 `enable_speaker and s.get("spk") is not None` 时 `"speaker": f"Speaker {int(s['spk']) + 1}"`，否则 `"speaker": None`；
   - `process_one`：`enable_speaker = h.get("enable_speaker") == "1"`；当 `enable_speaker` 为 `True` 时调用 `transcribe_local(file_path, hotword=..., language=..., enable_speaker=True)`，为 `False` 时保持 `transcribe_local(file_path, hotword=..., language=...)`，并将 `enable_speaker=enable_speaker` 传给 `_build_result`。
4. `tests/test_smoke_fullchain.py`：新增 `test_fullchain_with_speaker_diarization()`，在真实 GPU + 模型环境下调用 `nano_runtime.transcribe_local(str(_example()), enable_speaker=True)`（若本地未下载 `cam++` 模型且无网则 skip 提示运行 `download_models.py`），断言 `sentence_info` 非空且每项 `isinstance(seg["spk"], int) and seg["spk"] >= 0`。
5. 更新 `docs/api-design.md`（`enable_speaker` 表单参数、400 错误码、`/health.speaker_available`、`segments[].speaker` 条件说明、§6 差异对照表）与 `docs/architecture-design.md`（更新 §1.4 与附录 B 中关于按需开启 `cam++` 的说明）。

- [ ] **Step 4: 运行全量测试与代码检查**

Run: `uv run pytest -v && uv run ruff check .`
Expected: 全量单测/契约测试 PASS（GPU 用例在 Mac 自动 skipped），ruff 零警告

- [ ] **Step 5: 提交**

```bash
git add app/services/task_store.py app/api/v1/endpoints/asr.py app/workers/asr_worker.py tests/test_task_store.py tests/test_smoke_api.py tests/test_worker.py tests/test_smoke_fullchain.py docs/api-design.md docs/architecture-design.md
git commit -m "feat(api): wire enable_speaker through submit, task store, worker, and docs"
```
