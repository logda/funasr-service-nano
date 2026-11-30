"""file_utils 加固单测：大小上限 / SSRF / 重定向 / 类型化异常（架构 §4.7）。

用真实本地 HTTP server 验证；127.0.0.1 通过 DOWNLOAD_ALLOW_HOSTS 白名单放行，
同时覆盖白名单路径本身。
"""

import http.server
import threading

import pytest
import requests

from app.core.config import settings
from app.services import file_utils
from app.services.file_utils import (
    DownloadConnectionError,
    DownloadError,
    DownloadHTTPError,
    DownloadTimeout,
    DownloadTooLarge,
    SSRFBlocked,
    download_file,
    remove_file,
)

AUDIO = b"RIFF-fake-audio-bytes"


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/ok.wav":
            self.send_response(200)
            self.send_header("Content-Length", str(len(AUDIO)))
            self.end_headers()
            self.wfile.write(AUDIO)
        elif self.path == "/missing.wav":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/nolen.wav":
            # 不发 Content-Length，发 2MB 后关连接（触发流式计数上限）
            self.send_response(200)
            self.end_headers()
            self.close_connection = True
            self.wfile.write(b"x" * (2 * 1024 * 1024))
        elif self.path == "/to-private":
            self.send_response(302)
            self.send_header("Location", "http://10.0.0.1/x.wav")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/loop":
            self.send_response(302)
            self.send_header("Location", "/loop")
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()


@pytest.fixture
def http_srv():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "DOWNLOAD_ALLOW_HOSTS", "127.0.0.1")
    monkeypatch.setattr(settings, "MAX_DOWNLOAD_MB", 2048)


def test_download_ok(http_srv, tmp_path):
    path = download_file(f"{http_srv}/ok.wav", "t-ok")
    assert path.endswith("t-ok.wav")
    with open(path, "rb") as f:
        assert f.read() == AUDIO


def test_content_length_precheck_rejects(http_srv, monkeypatch):
    monkeypatch.setattr(settings, "MAX_DOWNLOAD_MB", 0)  # 声明 13B > 0B 上限
    with pytest.raises(DownloadTooLarge):
        download_file(f"{http_srv}/ok.wav", "t1")


def test_stream_cap_interrupts(http_srv, monkeypatch):
    monkeypatch.setattr(settings, "MAX_DOWNLOAD_MB", 1)  # 实发 2MB > 1MB
    with pytest.raises(DownloadTooLarge):
        download_file(f"{http_srv}/nolen.wav", "t2")
    import os

    uploads = settings.UPLOAD_DIR
    assert not os.path.exists(os.path.join(uploads, "t2.wav"))  # 半截文件已清理


def test_http_404_typed(http_srv):
    with pytest.raises(DownloadHTTPError) as ei:
        download_file(f"{http_srv}/missing.wav", "t3")
    assert ei.value.status_code == 404


def test_http_500_typed(http_srv):
    with pytest.raises(DownloadHTTPError) as ei:
        download_file(f"{http_srv}/boom", "t4")
    assert ei.value.status_code == 500


def test_ssrf_loopback_blocked_without_allowlist(http_srv, monkeypatch):
    monkeypatch.setattr(settings, "DOWNLOAD_ALLOW_HOSTS", "")
    with pytest.raises(SSRFBlocked):
        download_file(f"{http_srv}/ok.wav", "t5")


def test_redirect_rechecked_each_hop(http_srv):
    # 白名单只放行 127.0.0.1；302 → 10.0.0.1（私网）必须被拦
    with pytest.raises(SSRFBlocked):
        download_file(f"{http_srv}/to-private", "t6")


def test_redirect_limit(http_srv):
    with pytest.raises(DownloadError):
        download_file(f"{http_srv}/loop", "t7")


def test_timeout_typed(monkeypatch):
    def _raise(*a, **kw):
        raise requests.Timeout("read timed out")

    monkeypatch.setattr(file_utils.requests, "get", _raise)
    with pytest.raises(DownloadTimeout):
        download_file("http://127.0.0.1:1/a.wav", "t8")


def test_dns_failure_typed():
    with pytest.raises(DownloadConnectionError):
        download_file("http://nonexistent-host.invalid/a.wav", "t9")


def test_remove_file_tolerates_missing(tmp_path):
    remove_file(None)
    remove_file(str(tmp_path / "nope.wav"))  # 不抛