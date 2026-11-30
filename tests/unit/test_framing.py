"""Where the starting image is cut (post-S13 U4, the Owner's request of 2026-11-24): around its faces, or as dragged.

The window geometry (``media/framing.py``), the cut ``normalize_upload`` makes with it (the same cover scale and
size, the same pixels as a crop of the scaled image at that place; no framing: byte for byte the centred cut of
before), and the real YuNet detector on the repo's generated portrait when it is installed.
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from i_am_the_director_now.media import anchors
from i_am_the_director_now.media import framing as fr
from i_am_the_director_now.models.face_detector import DetectorUnavailable, verified_model

REPO = Path(__file__).resolve().parents[2]
PORTRAIT = REPO / "tests" / "fixtures" / "images" / "portrait.jpg"
MODEL_DIR = REPO / ".local" / "models" / "downloaded" / "face-detector"
W, H = 768, 448


def _inside(framing: fr.Framing, face: tuple[float, float, float, float], *, headroom: bool = True) -> bool:
    box = framing.box()
    x, y, w, h = face
    top = y - (fr.HEADROOM * h if headroom else 0)
    return box["y"] - 0.5 <= top and y + h <= box["y"] + box["h"] + 0.5 and box["x"] - 0.5 <= x <= x + w <= box["x"] + box["w"] + 0.5


# --- the geometry -------------------------------------------------------------------------------------------


def test_the_centred_cut_is_upstreams() -> None:
    for src in ((1080, 1920), (1920, 1080), (768, 448), (1000, 1000), (641, 333)):
        centre = fr.centre_framing(*src, W, H)
        (new_w, new_h), box = anchors._cover_crop_box(*src, W, H)
        assert centre.crop_box() == box and centre.reason == "center" and centre.centred


def test_a_portrait_with_a_face_near_the_top_keeps_the_face_and_headroom() -> None:
    face = (400.0, 150.0, 200.0, 260.0)  # 1080x1920 portrait: the window is 1080 x 630, the centred cut starts at 645
    centre = fr.centre_framing(1080, 1920, W, H)
    assert not _inside(centre, face)  # the centred cut loses the face (the Owner's report)
    found = fr.face_framing(1080, 1920, W, H, [face])
    assert found.reason == "faces" and found.axis == "y" and (found.faces, found.kept) == (1, 1)
    assert _inside(found, face)
    assert found.box()["x"] == 0 and found.box()["w"] == 1080 and abs(found.box()["h"] - 630) < 0.01
    # A face at the very top: the window stops at the image's edge.
    assert fr.face_framing(1080, 1920, W, H, [(400, 10, 200, 260)]).offset == 0


def test_several_faces_are_all_kept_when_they_fit() -> None:
    faces = [(100.0, 300.0, 150.0, 190.0), (700.0, 520.0, 120.0, 150.0)]  # two people at different heights
    found = fr.face_framing(1080, 1920, W, H, faces)
    assert (found.faces, found.kept) == (2, 2) and all(_inside(found, f) for f in faces)


def test_when_faces_do_not_all_fit_the_largest_wins() -> None:
    small, large, far = (100.0, 100.0, 80.0, 100.0), (500.0, 1300.0, 250.0, 320.0), (800.0, 1500.0, 90.0, 110.0)
    found = fr.face_framing(1080, 1920, W, H, [small, large, far])
    assert found.kept == 2 and _inside(found, large) and _inside(found, far) and not _inside(found, small)
    # A face too large for the window with its margins: its box alone, else centred on its box.
    huge = (100.0, 600.0, 600.0, 560.0)  # 560 + margins > 630
    kept = fr.face_framing(1080, 1920, W, H, [huge])
    assert kept.kept == 1 and _inside(kept, huge, headroom=False)
    giant = (100.0, 500.0, 900.0, 900.0)
    centred = fr.face_framing(1080, 1920, W, H, [giant])
    assert centred.kept == 0 and abs(centred.box()["y"] + centred.box()["h"] / 2 - 950) < 1


def test_no_face_or_no_free_axis_is_the_centred_cut() -> None:
    assert fr.face_framing(1080, 1920, W, H, []) == fr.centre_framing(1080, 1920, W, H)
    same = fr.face_framing(1536, 896, W, H, [(10.0, 10.0, 50.0, 60.0)])  # the scene's shape: nothing is cut
    assert same.axis is None and same.reason == "center" and same.box() == {"x": 0, "y": 0, "w": 1536, "h": 896}
    # A wide image slides sideways (the free axis is x) and keeps the face with its sides.
    wide = fr.face_framing(1920, 800, W, H, [(1600.0, 200.0, 150.0, 190.0)])
    assert wide.axis == "x" and _inside(wide, (1600.0, 200.0, 150.0, 190.0), headroom=False)
    assert wide.box()["x"] + wide.box()["w"] >= 1600 + 150 * (1 + fr.SIDE) - 0.5


def test_a_landscape_image_with_the_scenes_height_has_no_vertical_cut() -> None:
    found = fr.face_framing(1600, 800, W, H, [(700.0, 50.0, 100.0, 130.0)])
    box = found.box()
    assert found.axis == "x" and box["y"] == 0 and abs(box["h"] - 800) < 0.01  # the whole height is kept


def test_a_dragged_window_is_checked_clamped_within_two_pixels_and_refused_beyond() -> None:
    centre = fr.centre_framing(1080, 1920, W, H)
    expected = centre.box()
    dragged = fr.user_framing(1080, 1920, W, H, {**expected, "y": 100.0})
    assert dragged.reason == "user" and abs(dragged.box()["y"] - 100) < 1
    top = fr.user_framing(1080, 1920, W, H, {**expected, "y": -1.5})  # rounding outside: clamped
    assert top.offset == 0
    bottom = fr.user_framing(1080, 1920, W, H, {**expected, "y": 1920 - expected["h"] + 1.9})
    assert bottom.offset == bottom.limit
    with pytest.raises(fr.FramingRejected, match="inside the image"):
        fr.user_framing(1080, 1920, W, H, {**expected, "y": -10.0})
    with pytest.raises(fr.FramingRejected, match="inside the image"):
        fr.user_framing(1080, 1920, W, H, {**expected, "y": 1920 - expected["h"] + 5})
    with pytest.raises(fr.FramingRejected, match="768x448 shape"):
        fr.user_framing(1080, 1920, W, H, {**expected, "h": expected["h"] + 40})  # another aspect
    with pytest.raises(fr.FramingRejected, match="768x448 shape"):
        fr.user_framing(1080, 1920, W, H, {"x": 0, "y": 0, "w": 540, "h": 315})  # a zoom: not offered
    for bad in ({"x": 0, "y": 0, "w": 1080}, {"x": "a", "y": 0, "w": 1080, "h": 630},
                {"x": float("nan"), "y": 0, "w": 1080, "h": 630}):  # fmt: skip
        with pytest.raises(fr.FramingRejected, match=r"\{x, y, w, h\}"):
            fr.user_framing(1080, 1920, W, H, bad)


# --- the cut ---------------------------------------------------------------------------------------------


def _tall(path: Path) -> Path:
    """A 600x1200 image of horizontal bands, a distinct grey per row (the cut's rows are readable)."""
    image = Image.new("RGB", (600, 1200))
    image.putdata([(y % 256, (y // 256) * 40, 90) for y in range(1200) for _ in range(600)])
    image.save(path)
    return path


def test_normalize_upload_cuts_exactly_the_window(tmp_path) -> None:
    source = _tall(tmp_path / "tall.png")
    plain = anchors.normalize_upload(source, tmp_path / "plain.png", width=W, height=H)
    centred = anchors.normalize_upload(source, tmp_path / "centred.png", width=W, height=H,
                                       framing=fr.centre_framing(600, 1200, W, H))  # fmt: skip
    assert plain.sha256 == centred.sha256  # no framing = the centred cut of before, byte for byte
    dragged = fr.user_framing(600, 1200, W, H, {**fr.centre_framing(600, 1200, W, H).box(), "y": 0.0})
    out = anchors.normalize_upload(source, tmp_path / "top.png", width=W, height=H, framing=dragged)
    scale, new_w, new_h = fr.cover(600, 1200, W, H)
    with Image.open(source) as img:
        expected = img.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS).crop(dragged.crop_box())
    with Image.open(out.path) as got:
        assert got.size == (W, H) and got.tobytes() == expected.tobytes() and not got.info.get("exif")
    assert out.sha256 == hashlib.sha256(out.path.read_bytes()).hexdigest() != plain.sha256
    with pytest.raises(anchors.AnchorError, match="framing is for"):
        anchors.normalize_upload(source, tmp_path / "x.png", width=W, height=H,
                                 framing=fr.centre_framing(601, 1200, W, H))  # fmt: skip


def test_frame_upload_falls_back_to_the_centre_and_says_why(tmp_path) -> None:
    source = _tall(tmp_path / "tall.png")
    none, _ = anchors.frame_upload(source, W, H)
    assert none.reason == "center" and none.note == "no face detector is installed"
    nobody, faces = anchors.frame_upload(source, W, H, detector=SimpleNamespace(detect=lambda image: []))
    assert nobody.reason == "center" and nobody.note == "no face was found" and faces == []

    def broken(image):
        raise RuntimeError("model")

    failed, _ = anchors.frame_upload(source, W, H, detector=SimpleNamespace(detect=broken))
    assert failed.reason == "center" and failed.note == "face detection failed: the picture is centred"  # W4: no class name
    face = SimpleNamespace(x=200.0, y=60.0, w=150.0, h=190.0)
    found, faces = anchors.frame_upload(source, W, H, detector=SimpleNamespace(detect=lambda image: [face]))
    assert found.reason == "faces" and faces == [face] and found.offset < found.limit // 2
    dragged, _ = anchors.frame_upload(source, W, H, frame={**found.box(), "y": 500.0})
    assert dragged.reason == "user"
    with pytest.raises(fr.FramingRejected):
        anchors.frame_upload(source, W, H, frame={"x": 0, "y": 0, "w": 10, "h": 10})


# --- the real detector (when installed) -------------------------------------------------------------------


def _detector_installed() -> bool:
    try:
        verified_model(MODEL_DIR)
    except DetectorUnavailable:
        return False
    return True


@pytest.mark.skipif(not _detector_installed(), reason="the YuNet face detector is not installed (models fetch)")
def test_real_yunet_keeps_a_face_near_the_top_of_a_tall_photo(tmp_path) -> None:
    from i_am_the_director_now.cast.faces import FaceDetector

    detector = FaceDetector(MODEL_DIR)
    # The generated portrait near the top of a tall grey canvas: the centred cut would show only the grey.
    tall = Image.new("RGB", (1000, 2000), (128, 128, 128))
    with Image.open(PORTRAIT) as portrait:
        tall.paste(portrait.convert("RGB").resize((300, 451), Image.Resampling.LANCZOS), (350, 150))
    source = tmp_path / "tall.jpg"
    tall.save(source, quality=95)
    found, faces = anchors.frame_upload(source, W, H, detector=detector)
    assert len(faces) == 1 and (found.reason, found.kept) == ("faces", 1)
    face = (faces[0].x, faces[0].y, faces[0].w, faces[0].h)
    centre = fr.centre_framing(1000, 2000, W, H)
    assert centre.box()["y"] > face[1] + face[3]  # the centred cut starts below the whole face
    assert _inside(found, face)  # the face and its headroom are in the window
    out = anchors.normalize_upload(source, tmp_path / "a0.png", width=W, height=H, framing=found)
    with Image.open(out.path) as a0:
        assert a0.size == (W, H)
        again = detector.detect(a0.convert("RGB"))
    assert len(again) == 1  # the first frame shows the face
