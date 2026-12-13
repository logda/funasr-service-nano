"""音频下载（架构 §4.7 加固版）：大小上限 / SSRF 防护 / 重定向限制 / 类型化异常。

异常分类供任务层重试判定（架构 §4.5 规则 4）：
- 可重试：DownloadTimeout / DownloadConnectionError / DownloadHTTPError(5xx)
- 不可重试：DownloadHTTPError(4xx) / DownloadTooLarge / SSRFBlocked

submit 的 file 直传走 save_upload 落盘（不经过下载与 SSRF 校验），上限 MAX_UPLOAD_MB。
"""

import ipaddress
import logging
import os
import re
import socket
import threading
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from starlette.datastructures import UploadFile

from app.core.config import settings

logger = logging.getLogger(__name__)

_MAX_REDIRECTS = 3
_UPLOAD_CHUNK = 1024 * 1024
# 直传文件仅保留安全扩展名，其余回退 .wav（防客户端文件名路径穿越）
_SAFE_EXT_RE = re.compile(r"\.[a-z0-9]{1,8}")

# DNS rebinding 防护（I5）：SSRF 校验时的解析结果钉住到连接阶段。
# 线程局部 pins 仅在下载窗口生效；其它线程/主机透传原解析器，无全局副作用。
_orig_getaddrinfo = socket.getaddrinfo
_dns_pins = threading.local()


def _pinned_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    pins = getattr(_dns_pins, "pins", None)
    if pins and host in pins:
        return pins[host]
    return _orig_getaddrinfo(host, port, family, type, proto, flags)


socket.getaddrinfo = _pinned_getaddrinfo


class DownloadError(Exception):
    """下载失败基类。"""


class DownloadTimeout(DownloadError):
    """连接/读超时（可重试）。"""


class DownloadConnectionError(DownloadError):
    """连接错误 / DNS 解析失败（可重试）。"""


class DownloadHTTPError(DownloadError):
    """非 2xx 响应；status_code >= 500 可重试，4xx 不可重试。"""

    def __init__(self, status_code: int, url: str):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code} for {url}")


class DownloadTooLarge(DownloadError):
    """声明或实际字节数超过 MAX_DOWNLOAD_MB（不可重试）。"""


class SSRFBlocked(DownloadError):
    """目标解析到环回/私网/链路本地等地址且不在白名单（不可重试）。"""


class UploadTooLarge(DownloadError):
    """直传文件实际字节数超过 MAX_UPLOAD_MB（接口层映射 413）。"""


class LocalFileMissing(DownloadError):
    """任务登记的直传文件在本实例不存在（卷未共享/被清理）——不可重试。"""


def _check_ssrf(url: str) -> Optional[list]:
    """校验目标地址；返回 vetted 解析结果（白名单主机返回 None，不做解析）。"""
    if settings.DOWNLOAD_ALLOW_ALL:
        return None
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        raise SSRFBlocked(f"no host in url: {url}")
    allow = {h.strip() for h in settings.DOWNLOAD_ALLOW_HOSTS.split(",") if h.strip()}
    if host in allow:
        return None
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise DownloadConnectionError(f"DNS resolution failed for {host}: {e}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_loopback
            or ip.is_private
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise SSRFBlocked(f"{host} resolves to blocked address {ip}")
    return infos


def download_file(file_url: str, task_uuid: str) -> str:
    """下载音频到实例上传目录，返回本地路径；失败抛类型化异常。"""
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    parsed_url = urlparse(file_url)
    filename = os.path.basename(parsed_url.path) or "audio.wav"
    file_ext = os.path.splitext(filename)[1] or ".wav"
    file_path = os.path.join(settings.UPLOAD_DIR, f"{task_uuid}{file_ext}")
    max_bytes = settings.MAX_DOWNLOAD_MB * 1024 * 1024
    timeout = (settings.DOWNLOAD_TIMEOUT_SEC, settings.DOWNLOAD_TIMEOUT_SEC)

    logger.info(f"[download] task={task_uuid} url={file_url} -> {file_path}")
    url = file_url
    for _hop in range(_MAX_REDIRECTS + 1):
        infos = _check_ssrf(url)  # 每跳重查（含首跳）
        # 钉住 vetted 解析结果到本跳连接阶段，杜绝校验后 DNS rebinding（TOCTOU）
        hop_host = urlparse(url).hostname
        _dns_pins.pins = {hop_host: infos} if infos else None
        try:
            resp = requests.get(url, stream=True, allow_redirects=False, timeout=timeout)
        except requests.Timeout as e:
            raise DownloadTimeout(str(e))
        except requests.ConnectionError as e:
            raise DownloadConnectionError(str(e))
        except requests.RequestException as e:
            raise DownloadConnectionError(str(e))
        finally:
            _dns_pins.pins = None

        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location", "")
            resp.close()
            if not location:
                raise DownloadError(f"redirect without Location from {url}")
            url = urljoin(url, location)
            continue

        if not 200 <= resp.status_code < 300:
            code = resp.status_code
            resp.close()
            raise DownloadHTTPError(code, url)

        declared = resp.headers.get("Content-Length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            resp.close()
            raise DownloadTooLarge(f"declared {declared} bytes exceeds {max_bytes}")

        received = 0
        try:
            with open(file_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > max_bytes:
                        raise DownloadTooLarge(f"stream exceeds {max_bytes} bytes")
                    f.write(chunk)
        except DownloadTooLarge:
            resp.close()
            remove_file(file_path)  # 不留半截文件
            raise
        except requests.RequestException as e:
            resp.close()
            remove_file(file_path)
            raise DownloadConnectionError(str(e))
        finally:
            resp.close()
        logger.info(f"[download] task={task_uuid} done. size={received}")
        return file_path

    raise DownloadError(f"more than {_MAX_REDIRECTS} redirects for {file_url}")


def _upload_ext(filename: Optional[str]) -> str:
    """取安全扩展名（小写字母数字，≤8 位）；不匹配回退 .wav。"""
    ext = os.path.splitext(os.path.basename(filename or ""))[1].lower()
    return ext if _SAFE_EXT_RE.fullmatch(ext) else ".wav"


async def save_upload(file: UploadFile, task_uuid: str) -> str:
    """直传音频分块落盘到实例上传目录，返回本地路径；超限/写入异常清理半截文件。"""
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(settings.UPLOAD_DIR, f"{task_uuid}{_upload_ext(file.filename)}")
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    received = 0
    try:
        with open(file_path, "wb") as f:
            while chunk := await file.read(_UPLOAD_CHUNK):
                received += len(chunk)
                if received > max_bytes:
                    raise UploadTooLarge(f"stream exceeds {max_bytes} bytes")
                f.write(chunk)
    except BaseException:  # 含客户端断连的 CancelledError
        remove_file(file_path)  # 不留半截文件
        raise
    logger.info(f"[upload] task={task_uuid} saved. size={received}")
    return file_path


def remove_file(file_path: Optional[str]) -> None:
    if not file_path:
        return
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"[cleanup] removed {file_path}")
    except Exception as e:
        logger.warning(f"[cleanup] failed to remove {file_path}: {e}")