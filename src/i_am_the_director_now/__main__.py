"""Entry point: ``python -m i_am_the_director_now [--port N] [--open] [--no-warmup]``.

Prints the URL and the startup time once the server listens, optionally opens the default
browser there, and by default warms the GPU worker in the background (S13). Ctrl+C in the
console stops the server gracefully: the lifespan closes the scene runtime, which stops the
GPU worker (clean ``shutdown``) and the CPU director; the exit code is then 0.
"""

from __future__ import annotations

import time

_LAUNCHED = time.perf_counter()  # before the heavy imports: startup time includes them

import argparse  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import webbrowser  # noqa: E402

import uvicorn  # noqa: E402
from uvicorn.logging import DefaultFormatter  # noqa: E402

from i_am_the_director_now import __version__  # noqa: E402
from i_am_the_director_now.childproc import rotate_logs  # noqa: E402
from i_am_the_director_now.models.overrides import (  # noqa: E402
    OverrideSettingError,
    disabled_slots,
    transformer_override_opted_in,
)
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


def configure_logging() -> None:
    """Application log lines in uvicorn's console format (the GPU worker logs to its own file)."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(DefaultFormatter("%(levelprefix)s %(message)s", use_colors=None))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="i-am-the-director-now")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="loopback TCP port")
    parser.add_argument("--open", action="store_true", help="open the default browser once the app is ready")
    parser.add_argument("--no-warmup", action="store_true",
                        help="start the GPU worker on the first scene instead of at startup")  # fmt: skip
    args = parser.parse_args(argv)
    configure_logging()
    try:
        disabled_slots()  # a mistyped IATDN_DISABLE_OVERRIDES stops the launch before anything starts
        transformer_override_opted_in()  # so does a mistyped IATDN_USE_TRANSFORMER_OVERRIDE
        settings = load_settings(port=args.port)  # so does an unusable IATDN_STATE_ROOT (never a .local fallback)
    except (OverrideSettingError, StateRootError) as exc:
        log.error("%s", exc)
        return 2
    if settings.state_root is not None:
        log.info("State root %s (%s): database, media, logs and prompt edits", settings.state_root, STATE_ROOT_ENV)
    rotate_logs(settings.run_logs())  # keep the previous runs' logs (bounded) instead of truncating them
    server = AppServer(
        uvicorn_config(settings, warm_up=not args.no_warmup),
        url=f"http://{settings.host}:{settings.port}/",
        open_browser=args.open,
    )
    try:
        server.run()
    except KeyboardInterrupt:  # uvicorn re-raises the Ctrl+C it handled after a graceful shutdown
        pass
    if not server.started:
        return 3
    log.info("Stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
