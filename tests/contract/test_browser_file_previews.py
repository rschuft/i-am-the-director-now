"""Browser contract: a chosen file's preview is always a picture.

The built page in headless Microsoft Edge against the real app, with the rig of ``test_browser_references.py``. A
preview's blob has the picture type its own first bytes say, whatever the file is called, so that its address opened
in a tab of its own shows a picture. Another kind of file has no preview, and the page says which pictures it takes.
What is sent is the chosen file itself. Addresses are revoked, also when the file changes or the panel closes before
the type is known, and one file's preview is never shown for another. The files are made up, and all that any of them
does is set a value in its own page.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest
from PIL import Image

_spec = importlib.util.spec_from_file_location("browser_references", Path(__file__).with_name("test_browser_references.py"))
refs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refs)
player = refs.player

pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
App = refs.App

TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
STARTS = {"PNG": b"\x89PNG\r\n\x1a\n", "JPEG": b"\xff\xd8\xff", "WEBP": b"RIFF\x10\x00\x00\x00WEBP"}
PAGE = b"<!doctype html><title>made up</title><script>window.madeUp = 'ran'</script>"
DRAWING = b"<svg xmlns='http://www.w3.org/2000/svg'><script>window.madeUp = 'ran'</script></svg>"
DOCUMENT = b"<html xmlns='http://www.w3.org/1999/xhtml'><body><script>window.madeUp = 'ran'</script></body></html>"
PREVIEWS = {"seed-file": ".seed-frame-stage img", "seed-reference-files": "[data-testid=draft-item] img",
            "ref-add-file": "[data-testid=ref-add-thumb] img"}  # fmt: skip

# Notes every address made and revoked (with its blob's type), and what each form sends as its picture.
WATCH = """
(() => {
  const made = [], revoked = [], sent = [];
  window.watched = { made, revoked, sent, live: () => made.filter((m) => !revoked.includes(m.url)) };
  const create = URL.createObjectURL.bind(URL), revoke = URL.revokeObjectURL.bind(URL);
  URL.createObjectURL = (b) => { const url = create(b); if (b instanceof Blob) made.push({ url, type: b.type }); return url; };
  URL.revokeObjectURL = (url) => { revoked.push(url); revoke(url); };
  const send = window.fetch.bind(window);
  window.fetch = (input, init) => {
    const file = init?.body instanceof FormData ? init.body.get("image") : null;
    if (file instanceof File) sent.push({ path: String(input), name: file.name, type: file.type, file });
    return send(input, init);
  };
})()
"""
# The first bytes of a file called "held..." are known to its preview only when ``letGo`` is called. The page's first
# read of them, when the file is chosen (its preparation checks that they are a picture), is not held.
HOLD = """
(() => {
  const slice = File.prototype.slice;
  const waiting = new Promise((done) => { window.letGo = done; });
  const reads = new WeakMap();
  window.reading = 0;
  File.prototype.slice = function (...args) {
    const part = slice.apply(this, args);
    if (this.name.startsWith("held")) {
      const file = this, read = part.arrayBuffer.bind(part);
      part.arrayBuffer = () => {
        const n = (reads.get(file) ?? 0) + 1;
        reads.set(file, n);
        if (n === 1) return read();
        window.reading += 1;
        return waiting.then(read);
      };
    }
    return part;
  };
})()
"""


def _picture(fmt: str, width: int = 640, height: int = 400) -> bytes:
    buffer = io.BytesIO()
    Image.linear_gradient("L").resize((width, height)).convert("RGB").save(buffer, fmt)
    return buffer.getvalue()


def _file(folder: Path, name: str, data: bytes) -> str:
    path = folder / name
    path.write_bytes(data)
    return str(path)


def _unusable(called: str | None) -> str:
    what = "This file is not a picture the app can read" if called is None else f"{called} images cannot be used here"
    return f"{what}: choose a PNG, JPEG, WebP, BMP or GIF image instead."


def _open(edge, app, *scripts: str, width: int = 1280, height: int = 900):  # noqa: ANN001
    page = edge.new_page()
    page.set_viewport_size({"width": width, "height": height})
    for script in scripts:
        page.add_init_script(script)
    page.goto(app.base + "/")
    return page


def _as_a_tab(edge, page, address: str) -> tuple[str, str | None]:  # noqa: ANN001
    """What ``address`` is in a new tab of the same browser: its document's type, and whether a script ran there (one
    in the document runs before the tab has loaded)."""
    tab = edge.new_page()
    tab.goto(address)
    found = tab.evaluate("[document.contentType, window.madeUp ?? null]")
    tab.close()
    with edge.expect_page() as opened:  # and opened by the page itself
        page.evaluate("(address) => { window.open(address, '_blank', 'noopener') }", address)
    opened.value.wait_for_load_state()
    assert opened.value.evaluate("[document.contentType, window.madeUp ?? null]") == found
    opened.value.close()
    return tuple(found)


def _choose(page, where: str, *paths: str):  # noqa: ANN001, ANN202
    page.get_by_test_id(where).set_input_files(list(paths))
    return page.locator(PREVIEWS[where])


@pytest.mark.parametrize("fmt", TYPES)
@pytest.mark.parametrize("name", ["made-up.html", "made-up.xhtml", "made-up.svg", "made-up.txt", "made-up"])
def test_a_preview_is_the_picture_its_bytes_say_also_in_its_own_tab(edge, clips, tmp_path, fmt, name) -> None:  # noqa: ANN001
    rest = {"made-up.xhtml": DOCUMENT, "made-up.svg": DRAWING}.get(name, PAGE)
    with App(tmp_path / "app", clips) as app:
        page = _open(edge, app, WATCH)
        for number, start in enumerate((_picture(fmt), STARTS[fmt])):  # a whole picture, and only a picture's first bytes
            (tmp_path / str(number)).mkdir()
            path = _file(tmp_path / str(number), name, start + rest)
            shown = _choose(page, "seed-file", path)
            expect(shown).to_have_count(1)
            page.wait_for_function("(n) => watched.made.length > n", arg=number)
            address = page.evaluate("watched.live().at(-1).url")
            expect(shown).to_have_attribute("src", address)
            # The blob behind the address (the page's policy lets it fetch nothing but the app: no fetch of it here).
            assert page.evaluate("(a) => watched.made.find((m) => m.url === a).type", address) == TYPES[fmt]
            assert _as_a_tab(edge, page, address) == (TYPES[fmt], None)
        page.close()


@pytest.mark.parametrize("fmt", TYPES)
def test_every_place_with_a_preview_shows_it_as_that_picture(edge, clips, tmp_path, fmt) -> None:  # noqa: ANN001
    chosen = _file(tmp_path, "made-up.html", _picture(fmt) + PAGE)
    plain = _file(tmp_path, f"plain.{fmt.lower()}", _picture(fmt))
    with App(tmp_path / "app", clips) as app:
        page = _open(edge, app, WATCH)
        for where in ("seed-file", "seed-reference-files"):
            shown = _choose(page, where, chosen)
            expect(shown).to_have_js_property("complete", True)
            assert shown.evaluate("(img) => img.naturalWidth") == 640  # decoded: the preview shows the picture
            assert _as_a_tab(edge, page, shown.get_attribute("src")) == (TYPES[fmt], None)
        page.get_by_test_id("draft-item").get_by_role("button", name="Remove").click()
        _choose(page, "seed-file", plain)
        page.get_by_test_id("seed-start").click()
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        refs._open(page)
        shown = _choose(page, "ref-add-file", chosen)
        expect(shown).to_have_count(1)
        assert _as_a_tab(edge, page, shown.get_attribute("src")) == (TYPES[fmt], None)
        page.close()


@pytest.mark.parametrize(("name", "content", "called"), [
    ("made-up.svg", DRAWING, "SVG"), ("made-up.html", PAGE, None), ("made-up.xhtml", DOCUMENT, None),
    ("made-up.png", PAGE, None)], ids=["SVG", "HTML", "XHTML", "PNG"])  # fmt: skip
@pytest.mark.parametrize("size", [(1280, 900), (390, 844)])
def test_a_file_that_is_no_picture_has_no_preview_even_when_it_was_not_prepared(edge, clips, tmp_path, name, content,
                                                                                called, size) -> None:  # noqa: ANN001
    """Without the upload limits the page still goes by the file's own bytes: no preview, nothing sent, and the words
    under the picker are those used with the limits."""
    path = _file(tmp_path, name, content)
    said = _unusable(called)
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.add_init_script(WATCH)
        page.route("**/api/uploads/limits", lambda route: route.abort())
        page.goto(app.base + "/")
        for where, block in (("seed-file", "seed-file-reduced"), ("seed-reference-files", "seed-references-reduced")):
            page.get_by_test_id(where).set_input_files(path)
            problem = page.get_by_test_id(f"{block}-problem")
            expect(problem).to_have_text(said)
            expect(problem).to_have_attribute("role", "alert")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            expect(page.locator(PREVIEWS[where])).to_have_count(0)
        expect(page.get_by_test_id("seed-frame")).to_have_count(0)
        expect(page.get_by_test_id("draft-item")).to_have_count(0)
        assert page.evaluate("watched.made") == [] and page.evaluate("watched.sent") == []
        player._shot(page, f"no-preview-{Path(name).suffix[1:]}-{size[0]}")
        page.close()


@pytest.mark.parametrize("size", [(1280, 900), (390, 844)])
def test_a_starting_image_that_is_no_picture_is_said_once_without_the_upload_limits(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    """The upload limits cannot be read: the page's own check of the bytes still applies. One message says what to
    choose, under the picker; the file is not chosen and not sent (no crop is asked for it)."""
    path = _file(tmp_path, "made-up.png", PAGE)
    with App(tmp_path / "app", clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.add_init_script(WATCH)
        page.route("**/api/uploads/limits", lambda route: route.abort())
        page.goto(app.base + "/")
        panel = page.get_by_test_id("seed-panel")
        panel.locator(".seed-file-choice").evaluate("(el) => el.scrollIntoView({ block: 'center', behavior: 'instant' })")
        page.get_by_test_id("seed-file").set_input_files(path)
        said = page.get_by_text(_unusable(None))
        expect(said).not_to_have_count(0)
        expect(page.locator(".seed-file").first).not_to_have_text("Preparing the image…")
        page.wait_for_function("() => !document.querySelector('[data-testid=seed-frame-note]')?.textContent"
                               ".includes('Finding the faces')")  # fmt: skip
        page.wait_for_function("() => document.getAnimations().every((a) => a.effect?.getTiming().iterations === Infinity)")
        player._shot(page, f"w79-q31-no-picture-without-limits-{size[0]}")
        errors = panel.locator(".field-error, [data-testid=seed-frame-note]")
        assert [t.strip() for t in errors.all_inner_texts() if t.strip()] == [_unusable(None)]
        expect(page.get_by_test_id("seed-file-reduced-problem")).to_have_text(_unusable(None))
        expect(page.get_by_test_id("seed-file-reduced-problem")).to_be_in_viewport(ratio=0.99)
        expect(page.get_by_test_id("seed-frame")).to_have_count(0)
        expect(page.get_by_test_id("seed-start")).to_be_disabled()
        assert page.evaluate("watched.sent") == [] and page.evaluate("watched.made") == []
        page.close()


@pytest.mark.parametrize("size", [(1280, 900), (390, 844)])
def test_a_file_the_app_cannot_read_is_not_sent_and_the_page_says_what_to_choose(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    """The same words as without a preview, in the place where it was chosen and in the window with it."""
    files = [("made-up.png", PAGE, None), ("made-up.html", PAGE, None), ("made-up.xyz", PAGE, None),
             ("made-up.svg", DRAWING, "SVG"), ("made-up.heic", b"\0\0\0\x18ftypheic" + PAGE, "HEIC"),
             ("renamed.jpg", b"\0\0\0\x18ftypheic" + PAGE, "HEIC"), ("made-up.tiff", b"II*\0" + PAGE, "TIFF")]  # fmt: skip
    with App(tmp_path / "app", clips) as app:
        page = _open(edge, app, WATCH, width=size[0], height=size[1])
        picker = page.get_by_test_id("seed-file")
        expect(_choose(page, "seed-file", _file(tmp_path, "good.png", _picture("PNG")))).to_have_count(1)
        page.get_by_test_id("seed-prompt").fill("she stands up")
        page.get_by_test_id("seed-keyframe-add").click()  # it needs a starting image and the action
        page.get_by_test_id("seed-keyframe-source-upload").click()
        choose = page.get_by_test_id("seed-keyframe-panel").get_by_role("button", name="Choose a picture")
        for name, content, called in files:
            choose.evaluate("(el) => el.scrollIntoView({ block: 'end', behavior: 'instant' })")
            with page.expect_file_chooser() as chooser:
                choose.click()
            chooser.value.set_files(_file(tmp_path, name, content))
            problem = page.get_by_test_id("seed-keyframe-error")
            expect(problem).to_have_text(_unusable(called))
            expect(problem).to_be_in_viewport(ratio=0.99)
            expect(choose).to_be_in_viewport(ratio=0.99)
            player._shot(page, f"not-sent-end-{name}-{size[0]}".replace(".", "-"))
        for name, _content, called in files:
            picker.evaluate("(el) => el.parentElement.scrollIntoView({ block: 'center', behavior: 'instant' })")
            picker.set_input_files(str(tmp_path / name))
            problem = page.get_by_test_id("seed-file-reduced-problem")
            expect(problem).to_have_text(_unusable(called))
            expect(problem).to_be_in_viewport(ratio=0.99)
            expect(page.locator(PREVIEWS["seed-file"])).to_have_count(0)
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            player._shot(page, f"not-sent-start-{name}-{size[0]}".replace(".", "-"))
        assert set(page.evaluate("watched.sent.map((s) => s.name)")) == {"good.png"}
        assert page.evaluate("watched.live()") == []
        page.close()


@pytest.mark.parametrize("name", ["made-up.html", "made-up.png"])
def test_what_is_sent_is_the_chosen_file_itself(edge, clips, tmp_path, name) -> None:  # noqa: ANN001
    data = _picture("PNG") + PAGE
    with App(tmp_path / "app", clips) as app:
        page = _open(edge, app, WATCH)
        expect(_choose(page, "seed-file", _file(tmp_path, name, data))).to_have_count(1)
        page.get_by_test_id("seed-start").click()
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)
        sent = page.evaluate("""async () => Promise.all(watched.sent.map(async ({ path, name, type, file }) => [path, name, type,
            [...new Uint8Array(await crypto.subtle.digest("SHA-256", await file.arrayBuffer()))]
              .map((b) => b.toString(16).padStart(2, "0")).join("")]))""")  # fmt: skip
        assert {s[0] for s in sent} == {"/api/seed/frame", "/api/seed"}
        stated = {"made-up.html": "text/html", "made-up.png": "image/png"}[name]
        assert all(s[1:] == [name, stated, hashlib.sha256(data).hexdigest()] for s in sent), json.dumps(sent)
        page.close()


def test_changing_the_file_quickly_shows_only_the_last_one_and_keeps_one_address(edge, clips, tmp_path) -> None:  # noqa: ANN001
    files = [_file(tmp_path, f"made-up-{n}.{ext}", _picture(fmt, 640 + n)) for n, (fmt, ext) in
             enumerate([("PNG", "png"), ("JPEG", "jpg"), ("WEBP", "webp"), ("PNG", "html"), ("JPEG", "jpg")])]  # fmt: skip
    with App(tmp_path / "app", clips) as app:
        page = _open(edge, app, WATCH)
        for path in files:
            shown = _choose(page, "seed-file", path)
        page.wait_for_function("() => document.querySelector('.seed-frame-stage img')?.naturalWidth === 644")
        page.wait_for_function("() => watched.live().length === 1")
        assert page.evaluate("watched.live()[0]") == {"url": shown.get_attribute("src"), "type": "image/jpeg"}
        page.close()


def test_one_files_preview_is_never_shown_for_another(edge, clips, tmp_path) -> None:  # noqa: ANN001
    first, second = _file(tmp_path, "first.png", _picture("PNG", 640)), _file(tmp_path, "held.png", _picture("PNG", 800))
    with App(tmp_path / "app", clips) as app:
        page = _open(edge, app, WATCH, HOLD)
        page.route("**/api/uploads/limits", lambda route: route.abort())  # the file is chosen as it is (no reduction)
        page.reload()
        shown = _choose(page, "seed-file", first)
        page.wait_for_function("() => document.querySelector('.seed-frame-stage img')?.naturalWidth === 640")
        _choose(page, "seed-file", second)
        page.wait_for_function("() => window.reading > 0")  # the second file's type is not known yet
        expect(page.locator(".seed-file").first).to_have_text("held.png")
        expect(shown).to_have_count(0)
        assert page.evaluate("watched.live()") == []  # the first file's address is gone already
        page.evaluate("letGo()")
        page.wait_for_function("() => document.querySelector('.seed-frame-stage img')?.naturalWidth === 800")
        assert len(page.evaluate("watched.live()")) == 1
        page.close()


def test_a_preview_closed_before_its_type_is_known_makes_no_address(edge, clips, tmp_path) -> None:  # noqa: ANN001
    held, plain = _file(tmp_path, "held.png", _picture("PNG")), _file(tmp_path, "plain.png", _picture("PNG", 800))
    with App(tmp_path / "app", clips) as app:
        page = _open(edge, app, WATCH, HOLD)
        page.route("**/api/uploads/limits", lambda route: route.abort())
        page.reload()
        _choose(page, "seed-reference-files", held)
        item = page.get_by_test_id("draft-item")
        page.wait_for_function("() => window.reading > 0")
        item.get_by_role("button", name="Remove").click()
        expect(item).to_have_count(0)
        page.evaluate("letGo()")
        # A later file's whole way to its preview: the closed one's answer came before.
        shown = _choose(page, "seed-reference-files", plain)
        page.wait_for_function("() => document.querySelector('[data-testid=draft-item] img')?.naturalWidth === 800")
        assert page.evaluate("watched.made") == [{"url": shown.get_attribute("src"), "type": "image/png"}]
        item.get_by_role("button", name="Remove").click()  # and a shown one's address goes with it
        expect(item).to_have_count(0)
        page.wait_for_function("() => watched.live().length === 0")
        page.close()


def test_a_row_keeps_its_preview_and_label_while_it_is_typed_in_and_moved(edge, clips, tmp_path) -> None:  # noqa: ANN001
    files = [_file(tmp_path, "one.html", _picture("JPEG", 640)), _file(tmp_path, "two.svg", _picture("WEBP", 700))]
    with App(tmp_path / "app", clips) as app:
        page = _open(edge, app, WATCH)
        _choose(page, "seed-reference-files", *files)
        rows = page.get_by_test_id("draft-item")
        expect(rows).to_have_count(2)
        page.wait_for_function("() => [...document.querySelectorAll('[data-testid=draft-item] img')]"
                               ".map((img) => img.naturalWidth).join() === '640,700'")  # fmt: skip
        before = page.evaluate("watched.made.map((m) => m.type)")
        label = rows.nth(0).get_by_test_id("draft-label")
        label.click()
        label.press_sequentially("Made Up")
        expect(label).to_be_focused()
        rows.nth(1).get_by_role("button", name="Move earlier").click()
        expect(rows.nth(1).get_by_test_id("draft-label")).to_have_value("Made Up")
        assert [rows.nth(n).locator("img").evaluate("(img) => img.naturalWidth") for n in (0, 1)] == [700, 640]
        assert sorted(before) == ["image/jpeg", "image/webp"]
        assert len(page.evaluate("watched.made")) == len(page.evaluate("watched.live()")) == 2  # none made again
        page.close()


@pytest.mark.parametrize("size", [(1280, 900), (390, 844)])
def test_a_normal_preview_fits_the_window(edge, clips, tmp_path, size) -> None:  # noqa: ANN001
    start = _file(tmp_path, "start.png", _picture("PNG", 960, 600))
    extra = [_file(tmp_path, "one.jpg", _picture("JPEG")), _file(tmp_path, "two.webp", _picture("WEBP"))]
    with App(tmp_path / "app", clips) as app:
        page = _open(edge, app, WATCH, width=size[0], height=size[1])
        shown = _choose(page, "seed-file", start)
        _choose(page, "seed-reference-files", *extra)
        expect(page.get_by_test_id("draft-item")).to_have_count(2)
        page.wait_for_function("() => [...document.querySelectorAll('.seed-frame-stage img, [data-testid=draft-item] img')]"
                               ".filter((img) => img.complete && img.naturalWidth > 0).length === 3")  # fmt: skip
        expect(page.get_by_test_id("seed-frame-note")).not_to_contain_text("Finding the faces")
        expect(page.get_by_test_id("preview-problem")).to_have_count(0)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        box = shown.bounding_box()
        assert 0 < box["height"] <= 320 and abs(box["width"] / box["height"] - 1.6) < 0.02
        page.wait_for_function("() => document.getAnimations().every((a) => a.effect?.getTiming().iterations === Infinity)")
        player._shot(page, f"normal-preview-{size[0]}")
        page.get_by_test_id("draft-item").first.scroll_into_view_if_needed()
        player._shot(page, f"normal-drafts-{size[0]}")
        page.close()
