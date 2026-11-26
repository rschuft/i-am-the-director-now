"""Browser contract for big images reduced in the page before they are sent (post-S13 U2), in headless Microsoft Edge.

The Owner's requests of 2026-11-25: "If I use a huge image, the system should just downscale it to avoid errors like:
the image exceeds 33554432 bytes" and "Shrink it to the size the video or training can use then."

The real app (runtime, API, cast library with the real reference normalization, built ``web/dist``) with the browser
fakes of ``test_browser_cast.py``. A synthetic 8000x6000 noise PNG (over 32 MiB, over the server's per-image limit) goes
in as the starting image and as a Cast photo: each is reduced in the page to the size the app uses (the cover of the
largest render size; the long side the Cast keeps), the note says so, the file sent is under the limit and the upload
succeeds (the scene starts; the photo is stored). A small starting image is sent byte for byte as it was picked. A
phone-style JPEG whose EXIF orientation says "rotate 90" is stored upright. The server's guards are unchanged.

Post-S13 U2b (fix-forward): no picker offers a file the server then refuses. Every picker's list is the server's
formats plus BMP and GIF; a small BMP is converted (to JPEG) as a starting image and as a Cast photo, and a TIFF chosen
anyway (Edge cannot decode it) is not sent: the page names the formats that work.

Skips like ``test_browser_player.py``. ``IATDN_SHOTS_DIR=<folder>`` saves the screenshots.
"""

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from i_am_the_director_now.media.anchors import MAX_UPLOAD_BYTES

_spec = importlib.util.spec_from_file_location("browser_cast", Path(__file__).with_name("test_browser_cast.py"))
cast_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cast_tests)

player = cast_tests.player
pytestmark = player.pytestmark
edge = player.edge
clips = player.clips
expect = player.expect
TIMEOUT = player.TIMEOUT

# Records every file the page sends in a FormData (the browser does not hand multipart blob bodies to the test): its
# field, name, type, size and SHA-256.
RECORD_UPLOADS = """
(() => {
  const original = window.fetch;
  window.__iatdnUploads = [];
  window.fetch = async (input, init) => {
    const body = init && init.body;
    if (body instanceof FormData) {
      for (const [field, value] of body.entries()) {
        if (value instanceof File) {
          const digest = await crypto.subtle.digest("SHA-256", await value.arrayBuffer());
          const sha256 = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
          window.__iatdnUploads.push({ url: String(input), field, name: value.name, type: value.type, size: value.size, sha256 });
        }
      }
    }
    return original(input, init);
  };
})();
"""


def _noise_png(path: Path) -> Path:
    """8000x6000 RGB noise as a PNG: about 144 MB, far over the 32 MiB per-image limit."""
    rng = np.random.default_rng(20261125)
    Image.fromarray(rng.integers(0, 256, (6000, 8000, 3), dtype=np.uint8), "RGB").save(path, "PNG", compress_level=1)
    assert path.stat().st_size > MAX_UPLOAD_BYTES
    return path


def _rotated_jpeg(path: Path) -> Path:
    """A 6000x4000 JPEG stored sideways (left half red, right half blue) whose EXIF orientation (6) turns it upright to
    4000x6000, as a phone writes it."""
    image = Image.new("RGB", (6000, 4000), (200, 30, 30))
    image.paste((30, 30, 200), (3000, 0, 6000, 4000))
    exif = Image.Exif()
    exif[0x0112] = 6
    image.save(path, "JPEG", quality=90, exif=exif.tobytes())
    return path


def _small_bmp(path: Path) -> Path:
    """A 640x480 BMP (a format the server does not take): a gradient with a face-free block."""
    ramp = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (480, 1))
    Image.fromarray(np.stack([ramp, ramp[::-1], np.full_like(ramp, 90)], axis=2), "RGB").save(path, "BMP")
    return path


def _tiff(path: Path) -> Path:
    Image.new("RGB", (320, 240), (40, 120, 60)).save(path, "TIFF")
    return path


PICKER_ACCEPT = "image/png,image/jpeg,image/webp,image/bmp,image/gif"
WORKING = "choose a PNG, JPEG, WebP, BMP or GIF image instead."


def _uploads(page, suffix: str) -> list[dict]:
    return [u for u in page.evaluate("window.__iatdnUploads") if u["url"].endswith(suffix)]


def _post(request, suffix: str) -> bool:
    return request.method == "POST" and request.url.endswith(suffix)


def test_big_images_are_reduced_to_the_size_the_app_uses_before_they_are_sent(edge, clips, tmp_path) -> None:
    big = _noise_png(tmp_path / "huge-noise.png")
    sideways = _rotated_jpeg(tmp_path / "phone-photo.jpg")
    bmp = _small_bmp(tmp_path / "scan.bmp")
    tiff = _tiff(tmp_path / "scan.tiff")
    small = player.IMAGE
    with cast_tests.App(tmp_path, clips) as app:
        page = edge.new_page()
        page.set_viewport_size({"width": 1400, "height": 1400})
        page.add_init_script(RECORD_UPLOADS)
        page.goto(app.base + "/")
        limits = page.evaluate("fetch('/api/uploads/limits').then((r) => r.json())")
        assert limits["start"] == {"cover": {"width": 1536, "height": 896}} and limits["cast"] == {"long_side": 4096}

        # A small starting image is sent as it was picked, byte for byte, without a note.
        with page.expect_request(lambda r: _post(r, "/api/seed/frame"), timeout=TIMEOUT * 1000):
            page.get_by_test_id("seed-file").set_input_files(str(small))
        [sent] = _uploads(page, "/api/seed/frame")
        assert (sent["name"], sent["size"], sent["sha256"]) == (
            small.name, small.stat().st_size, hashlib.sha256(small.read_bytes()).hexdigest())  # fmt: skip
        expect(page.get_by_test_id("seed-file-reduced")).to_have_count(0)
        expect(page.get_by_test_id("seed-file")).to_have_attribute("accept", PICKER_ACCEPT)  # U2b: no TIFF offered

        # U2b: a small BMP is converted (the server takes PNG, JPEG and WebP only); a TIFF is not sent at all.
        with page.expect_request(lambda r: _post(r, "/api/seed/frame"), timeout=TIMEOUT * 1000):
            page.get_by_test_id("seed-file").set_input_files(str(bmp))
        expect(page.get_by_test_id("seed-file-reduced")).to_have_text("Converted from BMP to JPEG.", timeout=TIMEOUT * 1000)
        sent = _uploads(page, "/api/seed/frame")[-1]
        assert (sent["name"], sent["type"]) == ("scan.jpg", "image/jpeg")
        frames = len(_uploads(page, "/api/seed/frame"))
        page.get_by_test_id("seed-file").set_input_files(str(tiff))
        expect(page.get_by_test_id("seed-file-reduced-problem")).to_have_text(
            f"TIFF images cannot be used here: {WORKING}", timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("seed-start")).to_be_disabled()
        assert len(_uploads(page, "/api/seed/frame")) == frames  # nothing sent
        player._shot(page, "u2b-01-start-tiff-refused")

        # The huge one: reduced in the page to cover 1536x896, the note says so, the file sent is under the limit.
        with page.expect_request(lambda r: _post(r, "/api/seed/frame"), timeout=TIMEOUT * 1000):
            page.get_by_test_id("seed-file").set_input_files(str(big))
        note = page.get_by_test_id("seed-file-reduced")
        expect(note).to_have_text("Reduced from 8000×6000 to 1536×1152 to the size the app uses.", timeout=TIMEOUT * 1000)
        sent = _uploads(page, "/api/seed/frame")[-1]
        assert sent["type"] == "image/jpeg" and sent["size"] < MAX_UPLOAD_BYTES  # noise has no transparency: a JPEG
        expect(page.locator(".seed-file")).to_have_text("huge-noise.jpg")
        player._shot(page, "u2-01-start-reduced")
        with page.expect_response(lambda r: _post(r.request, "/api/seed"), timeout=TIMEOUT * 1000) as seeded:
            page.get_by_test_id("seed-start").click()
        assert seeded.value.ok, seeded.value.status
        assert _uploads(page, "/api/seed")[-1]["sha256"] == sent["sha256"]  # the same reduced file the frame was made for
        app.published(app.record(lambda r: r.kind == "literal_anchor").revision)

        # A scene reference: reduced to the long side the server keeps of it (2048).
        references = page.get_by_test_id("references")
        if references.get_attribute("open") is None:
            references.locator("summary").click()
        adder = page.get_by_test_id("ref-add")
        adder.get_by_test_id("ref-add-file").set_input_files(str(big))
        expect(adder.get_by_test_id("ref-add-reduced")).to_have_text(
            "Reduced from 8000×6000 to 2048×1536 to the size the app uses.", timeout=TIMEOUT * 1000)
        adder.get_by_test_id("ref-add-label").fill("Wren")
        with page.expect_response(lambda r: _post(r.request, "/api/references"), timeout=TIMEOUT * 1000) as referenced:
            adder.get_by_test_id("ref-add-submit").click()
        assert referenced.value.ok, referenced.value.status
        assert _uploads(page, "/api/references")[-1]["size"] < MAX_UPLOAD_BYTES
        expect(page.get_by_test_id("references-count")).to_have_text("1/5")

        # A Cast photo: the huge PNG is reduced to the long side the Cast keeps (4096) and stored.
        page.get_by_test_id("cast-open").click()
        page.get_by_test_id("cast-add-name").fill("Wren")
        page.get_by_test_id("cast-add-submit").click()
        expect(page.get_by_test_id("cast-actor")).to_have_count(1)
        with page.expect_response(lambda r: _post(r.request, "/photos"), timeout=TIMEOUT * 1000) as added:
            page.get_by_test_id("cast-photo-files").set_input_files(str(big))
        assert added.value.ok, added.value.status
        assert _uploads(page, "/photos")[-1]["size"] < MAX_UPLOAD_BYTES
        expect(page.get_by_test_id("cast-photos-reduced")).to_have_text(
            "Reduced from 8000×6000 to 4096×3072 to the size the app uses.", timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("cast-photo")).to_have_count(1, timeout=TIMEOUT * 1000)
        cast_tests._shot(page, "u2-02-cast-reduced")

        # A phone photo stored sideways with an EXIF orientation: reduced upright (the orientation applied in the page).
        with page.expect_response(lambda r: _post(r.request, "/photos"), timeout=TIMEOUT * 1000) as added:
            page.get_by_test_id("cast-photo-files").set_input_files(str(sideways))
        assert added.value.ok, added.value.status
        expect(page.get_by_test_id("cast-photos-reduced")).to_have_text(
            "Reduced from 4000×6000 to 2731×4096 to the size the app uses.", timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("cast-photo")).to_have_count(2, timeout=TIMEOUT * 1000)
        rows = sorted(app.runtime.cast.rows.photos(), key=lambda p: p["position"])
        assert [(p["width"], p["height"]) for p in rows] == [(4096, 3072), (2731, 4096)]
        stored = app.cast_root / rows[1]["actor_id"] / rows[1]["file"]
        with Image.open(sideways) as original, Image.open(stored) as kept:
            upright = ImageOps.exif_transpose(original)
            for y in (0.1, 0.9):  # the colour at the top and at the bottom, as a viewer shows the photo
                want = upright.getpixel((upright.width // 2, int(upright.height * y)))
                got = kept.getpixel((kept.width // 2, int(kept.height * y)))
                assert max(abs(a - b) for a, b in zip(want, got, strict=True)) < 24, (y, want, got)
        cast_tests._shot(page, "u2-03-cast-upright")

        # U2b: a small BMP Cast photo is converted and stored; a TIFF is not sent, and the page says what works.
        expect(page.get_by_test_id("cast-photo-files")).to_have_attribute("accept", PICKER_ACCEPT)
        with page.expect_response(lambda r: _post(r.request, "/photos"), timeout=TIMEOUT * 1000) as added:
            page.get_by_test_id("cast-photo-files").set_input_files(str(bmp))
        assert added.value.ok, added.value.status
        expect(page.get_by_test_id("cast-photos-reduced")).to_have_text("Converted from BMP to JPEG.", timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("cast-photo")).to_have_count(3, timeout=TIMEOUT * 1000)
        assert _uploads(page, "/photos")[-1]["type"] == "image/jpeg"
        photos_sent = len(_uploads(page, "/photos"))
        page.get_by_test_id("cast-photo-files").set_input_files(str(tiff))
        expect(page.get_by_test_id("cast-photos-reduced-problem")).to_have_text(
            f"TIFF images cannot be used here: {WORKING}", timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("cast-uploading")).to_have_count(0, timeout=TIMEOUT * 1000)
        expect(page.get_by_test_id("cast-photo")).to_have_count(3)
        assert len(_uploads(page, "/photos")) == photos_sent and len(app.runtime.cast.rows.photos()) == 3
        cast_tests._shot(page, "u2b-02-cast-tiff-refused")
        page.close()
