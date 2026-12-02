"""Resident CPU-only llama.cpp server for the visual director (private child service).

One ``llama-server.exe`` from the pinned CPU-only release (``components.lock.toml``,
hash-verified against the install's ``SHA256SUMS``) serves the verified director bundle:
the Gemma 4 E2B GGUF plus its same-revision ``mmproj`` projector. It binds 127.0.0.1 on a
free port, requires a per-launch API key (passed by environment, never on the command
line), runs a single slot with a fixed 8,192-token context, a bounded thread count,
zero GPU layers and no offload device, the model's own chat template (Jinja) with
thinking disabled, prompt caching on, and no web UI, tools or downloads.

Startup is accepted only after ``/health`` is ready, the server reports the expected
model alias and vision modality, and a real tiny image request is answered correctly
(projector/model match proven by use, not by file names). A crashed server is restarted
lazily on the next request within a bounded restart budget.

The one slot goes to scene work first (W4): a request that directs a scene (an opening, a direction, its split, its
references) waiting for the slot goes before every waiting background request (a Cast or training
caption draft, :meth:`LlamaServer.chat_background`); first come, first served within each. A request already in
flight always finishes.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import logging
import os
import secrets
import socket
import struct
import threading
import time
import tomllib
import zlib
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now.childproc import ManagedChild, child_environment, end_confirmed
from i_am_the_director_now.settings import LOOPBACK_HOST, Settings

_log = logging.getLogger("i_am_the_director_now.steering")

DEFAULT_CTX_SIZE = 8192
MAX_THREADS = 8
_MAX_ERROR_BODY = 2000
# A server whose exit could not be confirmed is kept, and nothing starts beside it.
NOT_ENDED = "the director's earlier process could not be ended; restart the app"


class LlamaServerError(RuntimeError):
    """The director service is unavailable (install, startup, crash or HTTP failure)."""


class LlamaRequestTimeout(LlamaServerError, TimeoutError):
    """A request exceeded its deadline; the connection was closed to cancel it."""


def default_thread_count(logical_cpus: int | None = None) -> int:
    """A quarter of the logical CPUs, 2..8: leaves cores for FFmpeg, browser and GPU host."""
    logical = logical_cpus or os.cpu_count() or 4
    return max(2, min(MAX_THREADS, logical // 4))


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((LOOPBACK_HOST, 0))
        return int(sock.getsockname()[1])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_llama_server(settings: Settings) -> Path:
    """The pinned CPU ``llama-server.exe``, after re-verifying the installed file hashes."""
    pin = tomllib.loads(settings.components_lock_file.read_text(encoding="utf-8"))["llama_cpp"]
    install = settings.repo_root / pin["install_dir"]
    sums = install / "SHA256SUMS"
    hint = f'run: pwsh -NoProfile -File "{settings.repo_root / "scripts" / "bootstrap.ps1"}"'
    if not sums.is_file():
        raise LlamaServerError(f"llama.cpp {pin['release_tag']} is not installed at {install}; {hint}")
    lines = sums.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != f"# archive {pin['archive_sha256']}":
        raise LlamaServerError(f"{install} is not the pinned llama.cpp build {pin['binary_build_tag']}; {hint}")
    listed = set()
    for line in lines[1:]:
        digest, name = line.split("  ", 1)
        listed.add(name)
        if _sha256(install / name) != digest:
            raise LlamaServerError(f"llama.cpp file {name} does not match its recorded SHA-256; {hint}")
    if pin["server"] not in listed:
        raise LlamaServerError(f"{pin['server']} is not part of the verified llama.cpp install; {hint}")
    return install / pin["server"]


@dataclass(frozen=True)
class LlamaServerConfig:
    server_exe: Path
    model: Path
    mmproj: Path
    model_alias: str
    cwd: Path
    ctx_size: int = DEFAULT_CTX_SIZE
    threads: int = field(default_factory=default_thread_count)
    ready_timeout_s: float = 180.0
    validation_timeout_s: float = 120.0
    log_file: Path | None = None


def build_server_args(cfg: LlamaServerConfig, port: int) -> list[str]:
    """Command line for the CPU-only director server (the API key goes via environment)."""
    return [
        str(cfg.server_exe),
        "--model", str(cfg.model),
        "--mmproj", str(cfg.mmproj),
        "--alias", cfg.model_alias,
        "--host", LOOPBACK_HOST,
        "--port", str(port),
        "--ctx-size", str(cfg.ctx_size),
        "--parallel", "1",
        "--threads", str(cfg.threads),
        "--threads-batch", str(cfg.threads),
        # CPU only: no offload device, zero GPU layers, projector stays on the CPU.
        "--device", "none",
        "--n-gpu-layers", "0",
        "--no-mmproj-offload",
        "--fit", "off",
        # The model's own chat template (GGUF metadata) through Jinja; no thinking turns.
        "--jinja",
        "--reasoning", "off",
        "--cache-prompt",
        # Gemma 4 uses sliding-window attention; a full-size SWA cache lets the stable
        # system-prompt prefix be reused when only the image/context/instruction change
        # (measured: 317 vs 43 cached prompt tokens across a mode switch).
        "--swa-full",
        "--no-webui",
        "--offline",
    ]  # fmt: skip


def solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """A minimal RGB PNG (stdlib only) for the startup vision probe."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    row = b"\x00" + bytes(rgb) * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def image_data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


@dataclass(frozen=True)
class ChatReply:
    content: str
    finish_reason: str | None
    timings: dict[str, Any]
    pid: int | None


@dataclass(frozen=True)
class MultimodalValidation:
    ok: bool
    detail: str
    model_id: str | None = None
    reply: str | None = None


def parse_chat_response(body: dict[str, Any], pid: int | None) -> ChatReply:
    try:
        choice = body["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError):
        raise LlamaServerError("malformed chat completion response") from None
    content = message.get("content")
    return ChatReply(
        content if isinstance(content, str) else "",
        choice.get("finish_reason"),
        body.get("timings") or {},
        pid,
    )


class SlotGate:
    """The server's one slot (``--parallel 1``), handed out one request at a time (W4): to the oldest waiting scene
    request first, else to the oldest waiting background one. A holder is never interrupted."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._busy = False
        self._scene: deque[object] = deque()
        self._background: deque[object] = deque()

    def waiting(self) -> tuple[int, int]:
        """(scene, background) requests waiting now."""
        with self._cond:
            return len(self._scene), len(self._background)

    def _turn(self, ticket: object, background: bool) -> bool:
        if self._busy:
            return False
        if self._scene:
            return not background and self._scene[0] is ticket
        return background and bool(self._background) and self._background[0] is ticket

    @contextmanager
    def held(self, *, background: bool = False) -> Iterator[None]:
        ticket = object()
        line = self._background if background else self._scene
        with self._cond:
            line.append(ticket)
            try:
                while not self._turn(ticket, background):
                    self._cond.wait()
            except BaseException:
                line.remove(ticket)
                self._cond.notify_all()
                raise
            line.popleft()
            self._busy = True
        try:
            yield
        finally:
            with self._cond:
                self._busy = False
                self._cond.notify_all()


class LlamaServer:
    """The supervised resident llama-server child and its loopback HTTP API."""

    def __init__(
        self,
        cfg: LlamaServerConfig,
        *,
        spawn: Callable[..., ManagedChild] = ManagedChild,
        max_restarts: int = 3,
        restart_window_s: float = 600.0,
    ) -> None:
        self.cfg = cfg
        self._spawn = spawn
        self._lock = threading.RLock()
        self._child: ManagedChild | None = None
        # The child is to go, its exit not confirmed yet (ADR 0031's rule): never used again, and nothing starts
        # beside it; the next stop or start tries again to end it.
        self._ending = False
        self._port: int | None = None
        self._api_key = ""
        self._starts: deque[float] = deque()
        self._max_restarts = max_restarts
        self._restart_window_s = restart_window_s
        self.restarts = 0
        self.multimodal: MultimodalValidation | None = None
        self.last_exit_code: int | None = None
        self.gate = SlotGate()  # W4: scene requests before background ones

    # -- lifecycle -------------------------------------------------------------------

    @property
    def pid(self) -> int | None:
        child = self._child
        return child.pid if child is not None and not self._ending and child.poll() is None else None

    @property
    def alive(self) -> bool:
        return self.pid is not None

    def log_tail(self) -> list[str]:
        child = self._child
        return child.output.lines() if child is not None else []

    def start(self) -> None:
        with self._lock:
            if self.alive:
                return
            if not self._end():
                raise LlamaServerError(NOT_ENDED)
            now = time.monotonic()
            while self._starts and now - self._starts[0] > self._restart_window_s:
                self._starts.popleft()
            if len(self._starts) > self._max_restarts:
                raise LlamaServerError("director server restart budget exhausted; see the director log")
            if self._starts:
                self.restarts += 1
            self._starts.append(now)

            self._port = free_loopback_port()
            self._api_key = secrets.token_urlsafe(32)
            env = child_environment(
                drop_prefixes=("LLAMA_", "GGML_", "HF_", "HUGGING_FACE_", "CUDA_"),
                extra={"LLAMA_API_KEY": self._api_key, "CUDA_VISIBLE_DEVICES": "-1"},
            )
            self._child = self._spawn(
                build_server_args(self.cfg, self._port), env=env, cwd=self.cfg.cwd, log_file=self.cfg.log_file
            )
            try:
                self._wait_ready()
                self.multimodal = self.validate_multimodal()
                if not self.multimodal.ok:
                    raise LlamaServerError(f"director multimodal validation failed: {self.multimodal.detail}")
            except BaseException:
                self._end()  # never replaces the error: a server left is kept for the next attempt
                raise

    def ensure_running(self) -> None:
        if not self.alive:
            self.start()

    def stop(self) -> None:
        """End the server's tree (one bounded attempt). It is forgotten only once its exit is confirmed; until then it is
        never used again, and the next stop or start tries again. Never raises: the close stays bounded."""
        with self._lock:
            if not self._end():
                _log.warning("the director's server process %s may still be there: its exit was not confirmed",
                             getattr(self._child, "pid", "?"))  # fmt: skip

    def _end(self) -> bool:
        """End the child's tree and forget it once its exit is confirmed (call with the lock held). Whether no child
        is left."""
        child = self._child
        if child is None:
            return True
        self._ending = True
        gone = end_confirmed(child)
        self.last_exit_code = child.poll()
        if gone:
            self._child, self._ending = None, False
        return gone

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.cfg.ready_timeout_s
        idle = threading.Event()
        while True:
            child = self._child
            if child is None or child.poll() is not None:
                tail = "\n".join(self.log_tail()[-20:])
                raise LlamaServerError(f"director server exited during startup:\n{tail}")
            try:
                status, _ = self._request("GET", "/health", None, timeout_s=5.0)
                if status == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            if time.monotonic() >= deadline:
                raise LlamaServerError(f"director server not ready within {self.cfg.ready_timeout_s:.0f}s")
            idle.wait(0.25)  # readiness probe interval of an external process, bounded by the deadline

    # -- API -------------------------------------------------------------------------

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None, *, timeout_s: float
    ) -> tuple[int, dict[str, Any]]:
        if self._port is None:
            raise LlamaServerError("director server is not running")
        conn = http.client.HTTPConnection(LOOPBACK_HOST, self._port, timeout=timeout_s)
        try:
            body = None if payload is None else json.dumps(payload).encode("utf-8")
            headers = {"Authorization": f"Bearer {self._api_key}"}
            if body is not None:
                headers["Content-Type"] = "application/json"
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read()
        finally:
            conn.close()  # on timeout this also tells the server to cancel the task
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            data = {"raw": raw[:_MAX_ERROR_BODY].decode("utf-8", errors="replace")}
        return response.status, data if isinstance(data, dict) else {"data": data}

    def get_json(self, path: str, timeout_s: float = 10.0) -> dict[str, Any]:
        status, data = self._request("GET", path, None, timeout_s=timeout_s)
        if status != 200:
            raise LlamaServerError(f"GET {path} returned HTTP {status}")
        return data

    def chat(self, payload: dict[str, Any], timeout_s: float) -> ChatReply:
        """One non-streamed OpenAI-compatible chat completion within ``timeout_s`` (the wait for the slot not counted),
        a scene request: it goes before every waiting background request."""
        with self.gate.held(background=False):
            return self._chat(payload, timeout_s)

    def chat_background(self, payload: dict[str, Any], timeout_s: float) -> ChatReply:
        """:meth:`chat` for work that yields to scene directions (W4: Cast and training caption drafts)."""
        with self.gate.held(background=True):
            return self._chat(payload, timeout_s)

    def _chat(self, payload: dict[str, Any], timeout_s: float) -> ChatReply:
        with self._lock:
            self.ensure_running()
            pid = self.pid
            try:
                status, data = self._request("POST", "/v1/chat/completions", payload, timeout_s=timeout_s)
            except TimeoutError:
                raise LlamaRequestTimeout(f"director request exceeded {timeout_s:g}s") from None
            except (OSError, http.client.HTTPException) as exc:
                raise LlamaServerError(f"director request failed: {exc}") from None
            if status != 200:
                detail = json.dumps(data)[:_MAX_ERROR_BODY]
                raise LlamaServerError(f"director request returned HTTP {status}: {detail}")
            return parse_chat_response(data, pid)

    def validate_multimodal(self) -> MultimodalValidation:
        """Prove the projector matches the model: vision modality plus a real image answer."""
        try:
            models = self.get_json("/v1/models")
            ids = [m.get("id") for m in models.get("data", []) if isinstance(m, dict)]
            if self.cfg.model_alias not in ids:
                return MultimodalValidation(False, f"server reports models {ids}, expected {self.cfg.model_alias}")
            props = self.get_json("/props")
            if not (props.get("modalities") or {}).get("vision"):
                return MultimodalValidation(False, "server reports no vision modality (projector not loaded)")
            payload = {
                "model": self.cfg.model_alias,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_data_url(solid_png(64, 64, (220, 20, 20)), "image/png")}},
                            {"type": "text", "text": "Which single color fills this image? Answer with one word."},
                        ],
                    }
                ],
                "max_tokens": 8,
                "temperature": 0.0,
                "cache_prompt": False,
                "stream": False,
            }  # fmt: skip
            status, data = self._request("POST", "/v1/chat/completions", payload, timeout_s=self.cfg.validation_timeout_s)
            if status != 200:
                return MultimodalValidation(False, f"image probe returned HTTP {status}", self.cfg.model_alias)
            reply = parse_chat_response(data, self.pid).content.strip()
        except (OSError, http.client.HTTPException, LlamaServerError) as exc:
            _log.warning("image probe failed: %s: %s", type(exc).__name__, exc)
            return MultimodalValidation(False, "image probe failed")
        ok = "red" in reply.lower()
        detail = "image probe answered correctly" if ok else "image probe answered incorrectly"
        return MultimodalValidation(ok, detail, self.cfg.model_alias, reply)
