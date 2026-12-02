"""Browser contract (post-S13 W43): a page left open across an app restart keeps working, without a reload.

Each launch issues a new request token, set as an HttpOnly SameSite=Strict cookie with the app page (``GET /``), and
refuses a state-changing request without it (``server/security.py``, unchanged). Before W43 an open page noticed the new
launch but kept the old cookie: it looked live and every click was refused. Now the page fetches ``/`` again (not
cached) when it sees a new launch; a request refused in the race before that says so in plain words and the page
recovers once by itself, so sending it again works.

The app is the player tests' real app (real SceneRuntime, API and built ``web/dist``, clip renderer), restarted on the
same port over the same database and media, in headless Microsoft Edge. Skips like ``test_browser_player.py``.
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("browser_player_w43", Path(__file__).with_name("test_browser_player.py"))
player = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(player)

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
App = player.App
UI_MS = player.UI_MS
TRY_AGAIN = "The app was restarted, so this was not sent. The page is connected again: try again."


def _published(app, text: str) -> str:  # noqa: ANN001
    return app.published(app.record(lambda r: r.instruction == text).revision)


def _marked(page) -> None:  # noqa: ANN001
    page.evaluate("window.__w43SamePage = true")  # gone if the page were reloaded


def test_after_a_restart_the_open_page_fetches_the_new_token_and_a_direction_is_accepted(edge, clips, tmp_path) -> None:  # noqa: ANN001, E501
    app = App(tmp_path, clips, persistent=True)
    with app:
        page = edge.new_page()
        page.goto(app.base + "/")
        player._wait_playing(page, player._scene(page, app, 0)[0])
        _marked(page)
        cookie = next(c["value"] for c in page.context.cookies(app.base) if c["name"] == f"iatdn_token_{app.port}")
    port = app.port
    with page.expect_request(lambda r: r.url == f"http://127.0.0.1:{port}/" and r.resource_type == "fetch",
                             timeout=UI_MS) as fetched:  # fmt: skip
        app = App(tmp_path, clips, persistent=True, port=port)
        app.__enter__()
    try:
        assert fetched.value.method == "GET"
        page.wait_for_function("() => window.__w43SamePage === true")  # the same page: no reload happened
        renewed = next(c for c in page.context.cookies(app.base) if c["name"] == f"iatdn_token_{port}")
        assert renewed["value"] != cookie and renewed["httpOnly"] and renewed["sameSite"] == "Strict"
        player._direct(page, "after the restart")
        expect(page.get_by_test_id("direction")).to_have_value("", timeout=UI_MS)
        fresh = _published(app, "after the restart")
        player._wait_playing(page, fresh)
        expect(page.locator("body")).not_to_contain_text("restarted")
        player._shot(page, "w43-restart-accepted")
        page.close()
    finally:
        app.__exit__(None, None, None)


def test_a_direction_refused_in_the_race_says_so_plainly_and_the_next_one_is_accepted(edge, clips, tmp_path) -> None:  # noqa: ANN001, E501
    app = App(tmp_path, clips, persistent=True)
    with app:
        page = edge.new_page()
        page.goto(app.base + "/")
        player._wait_playing(page, player._scene(page, app, 0)[0])
        _marked(page)
        # Hold the page's snapshot reads, so it cannot notice the new launch before the user sends something.
        held = []
        page.route("**/api/state", lambda route: held.append(route))
    app = App(tmp_path, clips, persistent=True, port=app.port)
    with app:
        expect(page.get_by_test_id("direction")).to_be_enabled(timeout=UI_MS)
        player._direct(page, "refused in the race")
        note = page.get_by_test_id("direction-note")
        expect(note).to_have_text(TRY_AGAIN, timeout=UI_MS)
        expect(page.get_by_test_id("direction")).to_have_value("refused in the race")  # the words stay
        assert not any(r.instruction == "refused in the race" for r in app.runtime.wait_until(lambda s: True, 1.0).records)
        player._shot(page, "w43-race-refused")
        # The page recovered by itself: sending it again is accepted, still before any snapshot read went through.
        page.get_by_test_id("direct-submit").click()
        expect(page.get_by_test_id("direction")).to_have_value("", timeout=UI_MS)
        fresh = _published(app, "refused in the race")
        page.unroute("**/api/state")
        for route in held:
            route.continue_()
        player._wait_playing(page, fresh)
        page.wait_for_function("() => window.__w43SamePage === true")
        page.close()
