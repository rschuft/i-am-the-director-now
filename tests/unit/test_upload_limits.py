"""Post-S13 U2: the size each kind of upload is reduced to in the page, served by the API and derived from the code.

The Owner's requests of 2026-11-25: "If I use a huge image, the system should just downscale it to avoid errors like:
the image exceeds 33554432 bytes" and "Shrink it to the size the video or training can use then."
"""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.cast.library import MAX_PHOTO_SIDE
from i_am_the_director_now.imagegen import sources, start_compose, still
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media import anchors, fitting, framing
from i_am_the_director_now.server import upload_limits

from .test_api import BASE, Rig


def _cover_target(w: int, h: int, cover: tuple[int, int]) -> tuple[int, int]:
    """What the page reduces a ``w x h`` starting image to (web/src/uploadSizing.ts targetSize, the cover rule)."""
    s = min(1.0, max(cover[0] / w, cover[1] / h))
    return math.ceil(w * s - 1e-9), math.ceil(h * s - 1e-9)


def test_the_starting_image_cover_is_the_largest_canvas_any_use_makes_from_it() -> None:
    cover = upload_limits.start_cover()
    assert cover == (max(w for w, _ in recipe.SIZES), max(h for _, h in recipe.SIZES)) == (1536, 896)
    for w, h in recipe.SIZES:  # Fit's image-model canvases are smaller than the largest scene
        for cw, ch in (still.edit_size(w, h), start_compose.green_size(w, h)):
            assert cw <= cover[0] and ch <= cover[1]


def test_a_starting_image_reduced_to_the_cover_is_only_ever_scaled_down_by_fill_and_fit() -> None:
    """Every render size cuts its first frame from the reduced image at a scale of at most 1 (no enlarging), and Fit's
    box of it is the same as of the original: the reduction loses nothing any use reads."""
    cover = upload_limits.start_cover()
    for src in ((8000, 6000), (6000, 8000), (12000, 2000), (2000, 12000), (4033, 3025), (1537, 897)):
        reduced = _cover_target(*src, cover)
        assert reduced[0] >= cover[0] and reduced[1] >= cover[1]
        for w, h in recipe.SIZES:
            scale, _, _ = framing.cover(*reduced, w, h)
            assert scale <= 1.0 + 1e-9, (src, reduced, (w, h), scale)
            a, b = fitting.fit_box(*reduced, w, h), fitting.fit_box(*src, w, h)
            assert abs(a.w - b.w) <= 1 and abs(a.h - b.h) <= 1  # the same place in the scene, within rounding


def test_references_and_cast_photos_keep_the_long_side_the_server_keeps() -> None:
    limits = upload_limits.limits()
    assert limits["reference"] == {"long_side": anchors.MAX_REFERENCE_SIDE}
    assert limits["cast"] == {"long_side": MAX_PHOTO_SIDE}
    assert (limits["bytes"], limits["pixels"]) == (anchors.MAX_UPLOAD_BYTES, anchors.MAX_UPLOAD_PIXELS)


def test_the_cast_side_leaves_room_for_a_full_size_crop_of_a_small_face_in_a_wide_photo() -> None:
    """The headroom of the Cast photo side (server/upload_limits.py): a head-and-shoulders crop is 2.8 face heights tall,
    so a crop at the bucket's short side without enlarging needs a face of 160 px, the sheet's close-up one of
    ``FACE_PX``; in a wide 16:9 photo at the kept side those are small fractions of the height."""
    above, below, _ = geo._HEAD
    crop_faces = above + 1 + below
    assert math.isclose(crop_faces, 2.8)
    face_for_crop = geo.UPSCALE_SIDE / crop_faces
    face_for_sheet = sources.FACE_PX[sources.CLOSE]
    assert round(face_for_crop) == 160 and face_for_sheet == 288
    height = MAX_PHOTO_SIDE * 9 / 16
    assert face_for_crop / height < 0.07 and face_for_sheet / height <= 0.125
    assert face_for_crop / (height / 2) > 0.13  # half the side: a full-body photo's face would give enlarged crops


def test_the_api_serves_the_limits(tmp_path) -> None:
    rig = Rig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        r = c.get("/api/uploads/limits")
    assert r.status_code == 200
    assert r.json() == {"bytes": 32 << 20, "pixels": 50_000_000, "start": {"cover": {"width": 1536, "height": 896}},
                        "reference": {"long_side": 2048}, "cast": {"long_side": 4096},
                        "formats": ["image/png", "image/jpeg", "image/webp"]}  # fmt: skip


def test_the_formats_served_are_the_ones_the_upload_guard_takes(tmp_path) -> None:
    """Post-S13 U2b: the page converts every other format; a BMP sent anyway is still refused by the guard."""
    from PIL import Image

    assert upload_limits.limits()["formats"] == list(anchors.UPLOAD_FORMATS.values())
    bmp = tmp_path / "photo.bmp"
    Image.new("RGB", (80, 80), (10, 20, 30)).save(bmp, "BMP")
    try:
        anchors.decode_upload(bmp)
    except anchors.AnchorError as exc:
        assert "must be PNG, JPEG or WebP, got BMP" in str(exc)
    else:
        raise AssertionError("a BMP upload was accepted")



def test_every_image_picker_offers_the_server_s_formats_and_the_converted_ones_only() -> None:
    """Post-S13 U2b: the pickers' list (written out in the page, which renders before the API answers) is the served
    formats plus the ones the page converts; no picker writes its own list (TIFF, which the browser cannot decode,
    was offered by the starting-image picker before)."""
    import re
    from pathlib import Path

    web = Path(__file__).resolve().parents[2] / "web" / "src"
    source = (web / "uploadSizing.ts").read_text(encoding="utf-8")
    accept = re.search(r'export const PICKER_ACCEPT = "([^"]+)"', source).group(1).split(",")
    converted = re.findall(r'"(image/[a-z]+)"', re.search(r"export const CONVERTED_TYPES = \[([^\]]*)\]", source).group(1))
    formats = upload_limits.limits()["formats"]
    assert accept == formats + [t for t in converted if t not in formats]
    assert "image/tiff" not in accept and set(converted) == {"image/bmp", "image/gif"}
    pickers = []
    for path in sorted(web.glob("*.tsx")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if 'type="file"' in line or "accept=" in line:
                pickers.append((path.name, line.strip()))
    accepts = [line for _, line in pickers if "accept=" in line]
    # W41: the end keyframe's Upload is the seventh picker; W47s: a storyboard beat card's Upload a picture the eighth.
    assert len([line for _, line in pickers if 'type="file"' in line]) == len(accepts) == 8, pickers
    assert all(line in ("accept={ACCEPT}", "accept={PICKER_ACCEPT}") for line in accepts), accepts
    for name in ("castShared.ts", "References.tsx"):
        assert "const ACCEPT = PICKER_ACCEPT;" in (web / name).read_text(encoding="utf-8")
