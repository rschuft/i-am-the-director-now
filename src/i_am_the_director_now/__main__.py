"""Entry point: ``python -m i_am_the_director_now [--port N] [--open]``.

Prints the URL and the startup time once the server listens and optionally opens the default
browser there; the GPU worker starts with the first operation that needs the video model (post-S13 W18). Ctrl+C in the
console stops the server gracefully: the lifespan closes the scene runtime, which stops the
GPU worker (clean ``shutdown``) and the CPU director; the exit code is then 0.

One copy per port: the port is taken before anything else starts (logs, the scene runtime, the
director, the GPU worker), so a second launch stops at once. When the copy holding the port is this app, it says so,
opens that app's page with ``--open`` (as a normal start would) and exits 0; any other program on the port: exit 3.
"""

from __future__ import annotations

import time

_LAUNCHED = time.perf_counter()  # before the heavy imports: startup time includes them

import argparse  # noqa: E402
import logging  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import webbrowser  # noqa: E402
from typing import Any  # noqa: E402

import uvicorn  # noqa: E402
from uvicorn.logging import DefaultFormatter  # noqa: E402

from i_am_the_director_now import __version__  # noqa: E402
from i_am_the_director_now.childproc import rotate_logs  # noqa: E402
from i_am_the_director_now.doctor import probe_app  # noqa: E402
from i_am_the_director_now.models.overrides import OverrideSettingError, disabled_slots  # noqa: E402
from i_am_the_director_now.server.api import AppServer as _StreamEndingServer  # noqa: E402
from i_am_the_director_now.server.api import uvicorn_config  # noqa: E402
from i_am_the_director_now.settings import DEFAULT_PORT, STATE_ROOT_ENV, StateRootError, load_settings  # noqa: E402

log = logging.getLogger("i_am_the_director_now")


class AppServer(_StreamEndingServer):
    """The API server (open event streams end when shutdown begins) plus a one-line "ready" report
    (and the optional browser launch)."""

    def __init__(self, config: uvicorn.Config, *, url: str, open_browser: bool = False) -> None:
        super().__init__(config)
        self.url = url
        self.open_browser = open_browser

    async def startup(self, sockets=None) -> None:  # noqa: ANN001 - uvicorn's signature
        await super().startup(sockets=sockets)
        if self.started and not self.should_exit:
            log.info("I Am the Director Now %s is ready at %s (started in %.1f s; Ctrl+C stops it)",
                     __version__, self.url, time.perf_counter() - _LAUNCHED)  # fmt: skip
            if self.open_browser:
                threading.Thread(target=webbrowser.open, args=(self.url,), name="open-browser", daemon=True).start()


def claim_port(host: str, port: int) -> socket.socket | None:
    """The app's listening socket, bound now (not listening yet) so that the port is this launch's before anything
    starts, or None when it is taken. A plain bind, as asyncio's own on Windows (no ``SO_REUSEADDR``):
    a second bind of the same address fails while this socket lives; uvicorn listens on it once the app is ready."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, port))
    except OSError:
        sock.close()
        return None
    return sock


def configure_logging() -> None:
    """Application log lines in uvicorn's console format (the GPU worker logs to its own file)."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(DefaultFormatter("%(levelprefix)s %(message)s", use_colors=None))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def remove_retired_models(settings: Any) -> str:
    """Post-S13 W37: the retired model files (the Qwen image-edit models, the Ingredients IC-LoRA) deleted at their exact
    places and sizes (``models/retired.py``), with their download records, folders and their ``bundles.json`` and
    ``model-hashes.json`` entries (W37b), once this copy holds the port; one log line and a note for Settings > Storage
    say what went. A failure never stops the launch. Returns the line (empty: nothing to say)."""
    from i_am_the_director_now.models import layout, retired
    from i_am_the_director_now.models.resolver import hash_cache_file

    try:
        models = layout.models_root(settings)
        forgotten, elsewhere = retired.forget_records(models, settings.bundle_manifest_file, hash_cache_file(settings))
        removal = retired.remove_retired(models, elsewhere)
        removal.records += forgotten
        note = removal.summary()
    except Exception as exc:  # noqa: BLE001 - the files simply stay; the app starts as it would have
        log.warning("the retired model files were not checked: %s", type(exc).__name__)
        return ""
    if note:
        log.info("%s", note)
        retired.remember(note)
    return note


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="i-am-the-director-now")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="loopback TCP port")
    parser.add_argument("--open", action="store_true", help="open the default browser once the app is ready")
    args = parser.parse_args(argv)
    configure_logging()
    try:
        disabled_slots()  # a mistyped IATDN_DISABLE_OVERRIDES stops the launch before anything starts
        settings = load_settings(port=args.port)  # so does an unusable IATDN_STATE_ROOT (never a .local fallback)
    except (OverrideSettingError, StateRootError) as exc:
        log.error("%s", exc)
        return 2
    url = f"http://{settings.host}:{settings.port}/"
    sock = claim_port(settings.host, settings.port)  # before the logs rotate and anything starts
    if sock is None:
        version = probe_app(settings.port)
        if version is not None:
            log.info("I Am the Director Now %s is already running at %s; not starting a second copy", version, url)
            if args.open:
                webbrowser.open(url)
            return 0
        log.error("%s:%d is in use by another program (or the app there is still starting); start on another port: "
                  r"pwsh -NoProfile -File scripts\start.ps1 -Port <port>", settings.host, settings.port)  # fmt: skip
        return 3
    if settings.state_root is not None:
        log.info("State root %s (%s): database, media, logs and prompt edits", settings.state_root, STATE_ROOT_ENV)
    rotate_logs(settings.run_logs())  # keep the previous runs' logs (bounded) instead of truncating them
    remove_retired_models(settings)  # W37: before anything selects models
    server = AppServer(uvicorn_config(settings), url=url, open_browser=args.open)
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:  # uvicorn re-raises the Ctrl+C it handled after a graceful shutdown
        pass
    if not server.started:
        return 3
    log.info("Stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
