"""Loopback request security: Host/Origin validation and a per-launch request token.

Scheme (architecture "Browser transport": validate Host/Origin, authorize state-changing
requests; no CORS):

* The server binds ``127.0.0.1`` only (:mod:`..settings`).
* **Host** must be exactly ``127.0.0.1:<port>`` or ``localhost:<port>`` on every request,
  so a DNS-rebinding page (``Host: attacker.example``) is refused (400).
* **Origin**, when the browser sends one, must be the origin of that same Host
  (``http://<host>``); anything else, including ``null``, is refused (403).
* **Sec-Fetch-Site**, when sent, must be ``same-origin`` or ``none`` (a typed URL), so a
  cross-site or same-site-other-port page cannot even embed media or open the event stream
  (403).
* **Token.** At start the app generates a random secret (``secrets.token_urlsafe(32)``),
  held only in memory and never logged. Serving the app page (``GET /``) sets it as the
  cookie ``iatdn_token_<port>`` with ``HttpOnly; SameSite=Strict; Path=/``. Every
  state-changing request (any method other than GET/HEAD/OPTIONS) must carry that cookie
  with the exact value (constant-time compare), or it is refused (403). The page's own
  ``fetch`` calls send it automatically; scripts cannot read it, and other sites cannot
  make the browser send it. The cookie name carries the port, so two launches on
  different ports do not overwrite each other's token. A restart issues a new token. W43: a
  page left open across a restart fetches ``GET /`` again (not cached) as soon as it sees
  the new launch (a new stream id in ``/api/state``), so the browser stores the new cookie
  and the page keeps working without a reload; a request refused for an old or missing
  token in the meantime carries ``"code": "launch_token"`` (:data:`TOKEN_REFUSED`), and
  the page then fetches the page once and tells the user to send it again. The checks
  themselves are unchanged.
* State-changing requests must declare ``Content-Length`` (411 otherwise) within the
  route's body limit (413), checked before any body byte is read.

No CORS headers are ever emitted, so cross-origin scripts cannot read any response.

* **The page's policy.** Every response that serves the page sends a Content-Security-Policy (:data:`PAGE_CSP`) that
  lets it load only the app's own script, stylesheet, pictures, media and API, plus ``blob:`` pictures and media (a
  picture shown before it is uploaded, the player's Media Source timeline): no inline script or style, no eval, no
  other origin, no plugin, no ``<base>``, no form the browser sends, and no framing by another page.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable
from http.cookies import SimpleCookie

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
ALLOWED_FETCH_SITES = frozenset({"same-origin", "none"})
TOKEN_DETAIL = "missing or invalid request token; reload the app page"
TOKEN_REFUSED = "launch_token"  # the refusal's code: the page fetches the page again (web/src/apiCore.ts)


# The page's Content-Security-Policy: what the built page (web/dist) loads, and nothing else. Every response that serves
# the page sends it (routes_page.py ``/``, and api.py ``PageFiles`` for an .html file).
PAGE_CSP: dict[str, tuple[str, ...]] = {
    "default-src": ("'none'",),  # whatever is not named below: fonts, frames, workers, manifests, prefetches
    "script-src": ("'self'",),  # the built page's one module script; no inline script, no eval
    "style-src": ("'self'",),  # its one stylesheet; React's style props are set through the CSSOM, which CSP allows
    "img-src": ("'self'", "blob:"),  # the app's pictures and icon; blob: a picture shown before it is uploaded
    "media-src": ("'self'", "blob:"),  # the clips; blob: the player's Media Source timeline
    "connect-src": ("'self'",),  # the API and its event stream
    "object-src": ("'none'",),
    "base-uri": ("'none'",),
    "form-action": ("'none'",),  # the page's forms are sent by its scripts, never by the browser
    "frame-ancestors": ("'none'",),  # no other page may frame it
}


def content_security_policy() -> str:
    """The ``Content-Security-Policy`` header value of :data:`PAGE_CSP`."""
    return "; ".join(f"{name} {' '.join(sources)}" for name, sources in PAGE_CSP.items())


def page_headers() -> dict[str, str]:
    """The security headers of every response that serves the page."""
    return {"Content-Security-Policy": content_security_policy(), "X-Content-Type-Options": "nosniff"}


def new_launch_token() -> str:
    return secrets.token_urlsafe(32)


def token_cookie_name(port: int) -> str:
    return f"iatdn_token_{port}"


def token_cookie_header(port: int, token: str) -> str:
    """The ``Set-Cookie`` value that hands the launch token to the same-origin page."""
    return f"{token_cookie_name(port)}={token}; Path=/; HttpOnly; SameSite=Strict"


def allowed_hosts(port: int) -> frozenset[str]:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if port == 80:
        hosts |= {"127.0.0.1", "localhost"}
    return frozenset(hosts)


class LoopbackGuard:
    """Pure ASGI middleware applying the checks above before any route runs."""

    def __init__(self, app: ASGIApp, *, port: int, token: str, body_limit: Callable[[str], int]) -> None:
        self.app = app
        self.hosts = allowed_hosts(port)
        self.cookie = token_cookie_name(port)
        self.token = token
        self.body_limit = body_limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":  # no WebSocket transport exists; refuse outright
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        problem = self.check(scope)
        if problem is not None:
            status, detail = problem
            await _reject(send, status, detail, TOKEN_REFUSED if problem == (403, TOKEN_DETAIL) else None)
            return
        await self.app(scope, receive, send)

    def check(self, scope: Scope) -> tuple[int, str] | None:
        headers = Headers(scope=scope)
        host = (headers.get("host") or "").lower()
        if host not in self.hosts:
            return 400, "invalid Host header"
        origin = headers.get("origin")
        if origin is not None and origin.lower() != f"http://{host}":
            return 403, "cross-origin request refused"
        site = headers.get("sec-fetch-site")
        if site is not None and site.lower() not in ALLOWED_FETCH_SITES:
            return 403, "cross-site request refused"
        if scope["method"] in SAFE_METHODS:
            return None
        if not self._token_ok(headers):
            return 403, TOKEN_DETAIL
        length = headers.get("content-length")
        if length is None or not length.isdigit():
            return 411, "Content-Length is required"
        if int(length) > self.body_limit(scope["path"]):
            return 413, "request body too large"
        return None

    def _token_ok(self, headers: Headers) -> bool:
        presented: str | None = None
        for raw in headers.getlist("cookie"):
            jar = SimpleCookie()
            try:
                jar.load(raw)
            except Exception:  # noqa: BLE001 - a malformed cookie header is simply no token
                continue
            if self.cookie in jar:
                presented = jar[self.cookie].value
        return presented is not None and secrets.compare_digest(presented.encode(), self.token.encode())


async def _reject(send: Send, status: int, detail: str, code: str | None = None) -> None:
    body = json.dumps({"detail": detail} if code is None else {"detail": detail, "code": code}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"cache-control", b"no-store"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
