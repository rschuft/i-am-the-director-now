"""A stand-in for a running copy of the app (post-S13 MC1): ``GET /api/health`` answers like the app's. Shared by
``test_single_copy.py`` and the contract ``tests/contract/test_start_script.py`` (loaded by path there)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RUNNING_VERSION = "9.9.9-running"


class RunningApp:
    """Stands in for a running copy of the app on a free loopback port: ``GET /api/health`` answers like the app's
    (``answer`` False: a foreign program that holds the port and answers something else)."""

    def __init__(self, answer: bool = True) -> None:
        body = json.dumps({"status": "ok", "version": RUNNING_VERSION} if answer else {"hello": "world"}).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - http.server's name
                self.send_response(200 if self.path == "/api/health" else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:  # quiet
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> RunningApp:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(10)
