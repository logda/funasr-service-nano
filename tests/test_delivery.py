"""交付物静态回归（Final review C2/I4）：GPU 依赖须装进服务 venv；端口须变量化。

Dockerfile 无法在本机做 GPU 全量构建，用静态断言钉住关键不变量；
真实构建另有 import 冒烟闸门（test_gpu_import_smoke_gate 断言其存在）。
"""

from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parents[1] / "Dockerfile.gpu"
COMPOSE = Path(__file__).resolve().parents[1] / "docker-compose.gpu.yml"


def test_compose_passes_upload_limit_and_shares_uploads():
    """直传：上传上限须透传进容器；上传目录须多实例共享（任务可被任意实例领取）。"""
    text = COMPOSE.read_text()
    assert "MAX_UPLOAD_MB: ${MAX_UPLOAD_MB:-500}" in text
    assert "./uploads/inst0" not in text and "./uploads/inst1" not in text


def test_gpu_deps_install_into_service_venv():
    text = DOCKERFILE.read_text()
    # 离线/在线两条安装路径都必须 targeting 服务 venv（CMD 走 venv uvicorn）
    assert text.count("uv pip install --python /app/.venv/bin/python") >= 2
    assert "pip install --no-index" not in text  # 裸 pip 装进系统 Python，venv 不可见
    assert (
        "pip install -i https://mirrors.aliyun.com/pypi/simple -r requirements-gpu.txt" not in text
    )


def test_gpu_import_smoke_gate():
    text = DOCKERFILE.read_text()
    assert '/app/.venv/bin/python -c "import funasr' in text  # 构建期验证依赖落在 venv


def test_office_import_smoke_gate():
    text = DOCKERFILE.read_text()
    assert '/app/.venv/bin/python -c "import docx, pptx, openpyxl"' in text


def test_spk_cluster_import_smoke_gate():
    text = DOCKERFILE.read_text()
    assert "ClusterBackend" in text and "umap" in text


def test_port_variable_in_cmd_and_healthcheck():
    text = DOCKERFILE.read_text()
    cmd = [ln for ln in text.splitlines() if ln.startswith("CMD")]
    hc = [ln for ln in text.splitlines() if "curl -fsS" in ln]
    assert cmd and "${PORT:-8002}" in cmd[0]  # nano-1 PORT=8003 须生效
    assert hc and "${PORT:-8002}" in hc[0]