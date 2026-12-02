"""The page's Content-Security-Policy (W78): what each directive allows, checked by its meaning, not its text.

The page (``web/dist``: one module script, one stylesheet, the icon) loads only from the app itself; pictures shown
before an upload and the player's Media Source timeline are ``blob:`` URLs; nothing inline, no eval, no other origin,
no plugin, no base change, no form the browser sends, and no other page may frame it. Every response that serves the
page sends it: ``GET /`` (the built page or the placeholder) and the built ``index.html`` by its own path. The browser
check of the real page is ``tests/contract/test_browser_csp.py``.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.server import security

from .test_api import BASE, rig  # noqa: F401 - the fixture

KEYWORDS_NEVER = ("'unsafe-inline'", "'unsafe-eval'", "'unsafe-hashes'", "'wasm-unsafe-eval'", "'strict-dynamic'")


def parse(header: str) -> dict[str, list[str]]:
    """A CSP header as directive -> sources (a directive named twice: the first counts, as in browsers)."""
    out: dict[str, list[str]] = {}
    for part in header.split(";"):
        words = part.split()
        if words:
            out.setdefault(words[0].lower(), words[1:])
    return out


def assert_page_policy(header: str) -> None:
    policy = parse(header)
    sources = [s for values in policy.values() for s in values]
    assert policy["default-src"] == ["'none'"]  # anything not named: refused (fonts, frames, workers, manifests)
    assert policy["script-src"] == ["'self'"] and policy["style-src"] == ["'self'"]
    assert set(policy["img-src"]) == {"'self'", "blob:"} and set(policy["media-src"]) == {"'self'", "blob:"}
    assert policy["connect-src"] == ["'self'"]  # the API and its event stream only
    for name in ("object-src", "base-uri", "form-action", "frame-ancestors"):
        assert policy[name] == ["'none'"], name
    assert not set(sources) & set(KEYWORDS_NEVER)
    # No other origin, scheme or wildcard anywhere: every source is a keyword or blob:.
    assert all(s.startswith("'") or s == "blob:" for s in sources), sources
    assert not any("*" in s or "data:" in s or "http" in s for s in sources)
    # Directives a missing one would fall back from are all named (no script or style through default-src alone).
    assert {"script-src", "style-src", "img-src", "media-src", "connect-src"} <= set(policy)
    assert "script-src-elem" not in policy and "script-src-attr" not in policy and "style-src-attr" not in policy


def test_the_policy_allows_only_what_the_page_loads() -> None:
    assert_page_policy(security.content_security_policy())
    assert security.page_headers()["X-Content-Type-Options"] == "nosniff"


def _dist(tmp_path):  # noqa: ANN001, ANN202
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>player</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    return dist


def test_every_response_that_serves_the_page_sends_the_policy(rig, tmp_path) -> None:  # noqa: F811
    with TestClient(rig.app(web_dist=_dist(tmp_path)), base_url=BASE) as c:
        served = {"/": c.get("/"), "/index.html": c.get("/index.html")}
        asset = c.get("/assets/app.js")
    for path, page in served.items():
        assert page.status_code == 200 and "player" in page.text, path
        assert_page_policy(page.headers["content-security-policy"])
        assert page.headers["x-content-type-options"] == "nosniff", path
    assert asset.status_code == 200 and "content-security-policy" not in asset.headers  # not a page


def test_the_placeholder_page_sends_the_policy_too(rig) -> None:  # noqa: F811
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        page = c.get("/")
    assert page.status_code == 200 and "<script" not in page.text and "<style" not in page.text
    assert_page_policy(page.headers["content-security-policy"])


@pytest.mark.parametrize("change", [
    {"script-src": ("'self'", "'unsafe-inline'")},
    {"script-src": ("'self'", "'unsafe-eval'")},
    {"style-src": ("'self'", "'unsafe-inline'")},
    {"img-src": ("'self'", "blob:", "data:")},
    {"connect-src": ("'self'", "http://example.invalid")},
    {"default-src": ("'self'",)},
    {"frame-ancestors": ("*",)},
    {"form-action": ("'self'",)},
    {"media-src": ("'self'",)},
])  # fmt: skip
def test_the_meaning_check_notices_a_looser_or_broken_policy(monkeypatch, change) -> None:
    monkeypatch.setattr(security, "PAGE_CSP", {**security.PAGE_CSP, **change})
    with pytest.raises(AssertionError):
        assert_page_policy(security.content_security_policy())
