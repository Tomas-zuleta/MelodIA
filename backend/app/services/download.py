"""Descarga HTTPS con resolución y conexión al mismo destino validado."""

import http.client
import logging
import shutil
import os
import re
import subprocess
import sys
import ipaddress
import socket
import ssl
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path
from threading import BoundedSemaphore, Timer
from time import monotonic
from urllib.parse import parse_qs, urljoin, urlsplit

from pydantic import HttpUrl, TypeAdapter, ValidationError

from app.errors import APIError

LOGGER = logging.getLogger(__name__)
YOUTUBE_SLOTS = BoundedSemaphore(1)

MAX_BYTES = 50_000_000
DOWNLOAD_SECONDS = 30
IO_SECONDS = 8
MAX_REDIRECTS = 5
CHUNK_BYTES = 64 * 1024
REDIRECTS = {301, 302, 303, 307, 308}
URL_ADAPTER = TypeAdapter(HttpUrl)
DNS_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="melodia-dns")
DNS_SLOTS = BoundedSemaphore(4)
GLOBAL_IPV6 = ipaddress.ip_network("2000::/3")
TLS_CONTEXT = ssl.create_default_context()


def validate_url(value):
    try:
        url = URL_ADAPTER.validate_python(value)
        if url.scheme == "https" and url.username is None and url.password is None:
            host = url.host.rstrip(".").lower()
            if host == "localhost" or host.endswith(".localhost"):
                raise APIError("INVALID_AUDIO_URL")
            try:
                address = ipaddress.ip_address(host.strip("[]"))
            except ValueError:
                return url
            require_public(address)
            return url
    except ValidationError:
        pass
    raise APIError("INVALID_AUDIO_URL")


def remaining(deadline):
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError("Se agotó el tiempo de descarga.")
    return seconds


def require_public(ip):
    if (
        not ip.is_global or ip.is_multicast or ip.is_reserved
        or (ip.version == 6 and (ip not in GLOBAL_IPV6 or ip.sixtofour))
    ):
        raise APIError("INVALID_AUDIO_URL")


def resolve_public(host, port, deadline):
    if not DNS_SLOTS.acquire(timeout=remaining(deadline)):
        raise TimeoutError("No hay capacidad para resolver el destino.")
    future = DNS_POOL.submit(socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM)
    future.add_done_callback(lambda _: DNS_SLOTS.release())
    records = future.result(timeout=min(IO_SECONDS, remaining(deadline)))
    addresses = []
    for family, _, _, _, address in records:
        require_public(ipaddress.ip_address(address[0]))
        addresses.append((family, address))
    if not addresses:
        raise OSError("No se encontraron direcciones para el destino.")
    return addresses


def interrupt(sock):
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, port, addresses, deadline):
        super().__init__(host, port, context=TLS_CONTEXT)
        self.addresses = addresses
        self.deadline = deadline
        self.timer = None

    def connect(self):
        last_error = None
        for family, address in self.addresses:
            raw = socket.socket(family, socket.SOCK_STREAM)
            try:
                raw.settimeout(min(IO_SECONDS, remaining(self.deadline)))
                raw.connect(address)
                raw.settimeout(min(IO_SECONDS, remaining(self.deadline)))
                self.sock = TLS_CONTEXT.wrap_socket(
                    raw, server_hostname=self.host, do_handshake_on_connect=False
                )
                self.timer = Timer(remaining(self.deadline), interrupt, args=(self.sock,))
                self.timer.daemon = True
                self.timer.start()
                self.sock.do_handshake()
                return
            except OSError as exc:
                self.finish()
                raw.close()
                last_error = exc
        raise last_error

    def finish(self):
        if self.timer is not None:
            self.timer.cancel()
        self.close()


def save_response(response, path, deadline):
    if response.status != 200:
        raise APIError("AUDIO_SOURCE_ERROR")
    if response.getheader("Content-Encoding", "identity").lower() != "identity":
        raise APIError("UNSUPPORTED_AUDIO")
    declared_size = response.length
    if declared_size is not None and declared_size > MAX_BYTES:
        raise APIError("AUDIO_TOO_LARGE")

    total = 0
    with path.open("wb") as output:
        while True:
            remaining(deadline)
            chunk = response.read1(CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_BYTES:
                raise APIError("AUDIO_TOO_LARGE")
            output.write(chunk)
    remaining(deadline)
    if declared_size is not None and total != declared_size:
        raise APIError("AUDIO_SOURCE_ERROR")


def download(url, path):
    deadline = monotonic() + DOWNLOAD_SECONDS
    try:
        for _ in range(MAX_REDIRECTS + 1):
            parts = urlsplit(str(url))
            host, port = parts.hostname, parts.port or 443
            addresses = resolve_public(host, port, deadline)
            connection = PinnedHTTPSConnection(host, port, addresses, deadline)
            target = parts.path or "/"
            if parts.query:
                target += "?" + parts.query
            try:
                connection.request("GET", target, headers={"Accept-Encoding": "identity"})
                with connection.getresponse() as response:
                    remaining(deadline)
                    if response.status not in REDIRECTS:
                        save_response(response, path, deadline)
                        return
                    location = response.getheader("Location")
                    if not location:
                        raise APIError("AUDIO_SOURCE_ERROR")
                    try:
                        target_url = urljoin(str(url), location)
                    except ValueError as exc:
                        raise APIError("INVALID_AUDIO_URL") from exc
                    url = validate_url(target_url)
            finally:
                connection.finish()
    except (OSError, http.client.HTTPException) as exc:
        raise APIError("AUDIO_SOURCE_ERROR") from exc
    raise APIError("AUDIO_SOURCE_ERROR")


def youtube_id(url):
    parts = urlsplit(str(url))
    host = parts.hostname
    if host not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "music.youtube.com"}:
        return None
    if host == "youtu.be":
        video = parts.path.strip("/")
    elif parts.path == "/watch":
        video = parse_qs(parts.query).get("v", [""])[0]
    elif parts.path.startswith(("/shorts/", "/live/")):
        video = parts.path.split("/")[2]
    else:
        video = ""
    if parts.port not in (None, 443) or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video):
        raise APIError("INVALID_AUDIO_URL")
    return video


def download_youtube(video, directory):
    # Local academic use only, for recordings authorized for download.
    # Do not enable on a public server without network/process isolation.
    if os.environ.get("MELODIA_ENABLE_YOUTUBE") != "1":
        raise APIError("YOUTUBE_DISABLED")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise APIError("YOUTUBE_TOOLS_MISSING")
    output = Path(directory) / "youtube"
    command = [
        sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
        "--no-cache-dir", "--no-progress", "--socket-timeout", "10",
        "--retries", "0", "--fragment-retries", "0", "--max-filesize", "50M",
        "--match-filter", "duration <= 600 & !is_live",
        "-f", "bestaudio[ext=m4a]/bestaudio",
        "--download-sections", "*0-30",
        "-x", "--audio-format", "mp3", "--audio-quality", "5",
        "-o", str(output) + ".%(ext)s", "--",
        "https://www.youtube.com/watch?v=" + video,
    ]
    if not YOUTUBE_SLOTS.acquire(blocking=False):
        raise APIError("YOUTUBE_BUSY")
    try:
        LOGGER.info("YouTube: obteniendo fragmento de 30 segundos")
        subprocess.run(command, check=True, timeout=90, capture_output=True)
        LOGGER.info("YouTube: descarga y conversión terminadas")
    except subprocess.TimeoutExpired as exc:
        LOGGER.warning("YouTube: tiempo de descarga agotado")
        raise APIError("YOUTUBE_TIMEOUT") from exc
    except subprocess.CalledProcessError as exc:
        LOGGER.warning("YouTube: yt-dlp terminó con código %s: %s", exc.returncode, (exc.stderr or b"").decode("utf-8", errors="replace")[-1500:])
        raise APIError("YOUTUBE_SOURCE_ERROR") from exc
    except OSError as exc:
        raise APIError("YOUTUBE_SOURCE_ERROR") from exc
    finally:
        YOUTUBE_SLOTS.release()
    path = output.with_suffix(".mp3")
    if not path.is_file():
        raise APIError("YOUTUBE_SOURCE_ERROR")
    if path.stat().st_size > MAX_BYTES:
        raise APIError("AUDIO_TOO_LARGE")
    return path


@contextmanager
def temporary_audio(url):
    with TemporaryDirectory(prefix="melodia-") as directory:
        path = Path(directory) / "audio"
        video = youtube_id(url)
        if video is not None:
            path = download_youtube(video, directory)
        else:
            download(url, path)
        yield path
