"""Three ways to begin a scene (post-S13 S1, the Owner's requests of 2026-11-24): Fill, Fit and Generate.

No model runs: the image driver is the fake of ``imagegen_fakes.py`` with a script that paints like a model would (the
Fit canvas's grey margins coloured, the photo slightly changed; Generate a plain picture), so the composite, the seam
blend, the job's composition per mode, the reference pictures, the records and the refusals are checked exactly.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter, ImageOps

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.imagegen import cutouts, detect, sources, start_compose, start_jobs, start_prompts
from i_am_the_director_now.imagegen.still import edit_size
from i_am_the_director_now.media import anchors
from i_am_the_director_now.media.fitting import fit_box
from i_am_the_director_now.models import picks
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.guidance import GuideLibrary

from .test_api import BASE, Rig

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

REPO = Path(__file__).resolve().parents[2]
SHIPPED = REPO / "config" / "guidance"
ACTOR, OTHER = "actor_0000000000000001", "actor_0000000000000002"
SIZE = (768, 448)
OUT = start_jobs.OUTPAINT  # post-S13 F2: the model path (Fit's default is blurred sides, no model)


# --- the fake model -----------------------------------------------------------------------------------------------


paints = fakes.paints_start  # the fake model of the starting-image jobs (imagegen_fakes.py)


def paints_seen(proc) -> None:
    """:func:`paints`, keeping the sizes of the pictures it was sent (the job's inputs go when it ends)."""
    proc.sizes = []
    for path in proc.job["views"][0]["images"]:
        with Image.open(path) as picture:
            proc.sizes.append(picture.size)
    paints(proc)


def held(gate: threading.Event):
    def script(proc) -> None:
        proc.emit("phase", phase="rendering", load_s=1.0)
        gate.wait(10)
        if proc.killed:
            return
        paints(proc)

    return script


class Sink:
    """The cast as the start job sees it: names and cropped photos (``SheetLibrary``)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.photos: dict[str, list[sources.SourcePhoto]] = {}
        for n, (actor, shade) in enumerate(((ACTOR, 100), (OTHER, 160))):
            path = root / f"{actor}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (448, 768), (shade, 80, 70)).save(path)
            face = geo.Face(174, 100, 100, 120, 0.95)
            self.photos[actor] = [sources.SourcePhoto(f"photo_{n:016x}", 0, "face", path, geo.Box(0, 0, 448, 768), face)]
        self.names = {ACTOR: "Ada", OTHER: "Bo"}

    def actor_name(self, actor_id):
        if actor_id not in self.names:
            raise KeyError(actor_id)
        return self.names[actor_id]

    def sources(self, actor_id):
        return list(self.photos.get(actor_id, []))


class Store:
    def __init__(self, prefs=None) -> None:
        self.prefs = dict(prefs or {})

    def load_preferences(self):
        return dict(self.prefs)


class SavingStore(Store):
    def save_preferences(self, changes) -> None:
        self.prefs.update(changes)


def _settings(tmp_path: Path):
    real = Settings(REPO)
    return type("S", (), {"venv_dir": real.venv_dir, "logs_dir": tmp_path / "logs", "models_overrides_dir": tmp_path,
                          "default_guidance_dir": SHIPPED,
                          "guidance_override_dir": tmp_path / "config" / "guidance"})()  # fmt: skip


def _runner(tmp_path, *, script=paints, host=None, slot_kw=None, prefs=None, seen=None, cutout=None, actors=True):
    slot = fakes.image_slot(tmp_path / "models", **({"lora": False} | (slot_kw or {})))
    host = host or fakes.Host()
    runner = start_jobs.StartImageRunner(
        _settings(tmp_path), host, root=tmp_path / "media" / "start-images",
        actors=Sink(tmp_path / "cast") if actors else None, spawn=fakes.spawner(script, seen=seen),
        scan=lambda s: detect.scan(slot), poll_s=0.01,
        # Without BiRefNet in the rig the Owner chose the original photos (W16: never a silent fall-back to them).
        store=Store(({} if cutout is not None else {"sheet_sources": "original"}) | dict(prefs or {})),
        cutout_model=cutout or (lambda s: fakes.NO_CUTOUT_MODEL))  # fmt: skip
    return runner, host


def _wait(runner, timeout=10.0):
    deadline = time.monotonic() + timeout
    while runner.running and time.monotonic() < deadline:
        threading.Event().wait(0.01)
    assert not runner.running


def _photo(path: Path, size=(768, 1344)) -> Path:
    """A photo-like picture with pixel-level detail (every pixel differs from its neighbours)."""
    rng = np.random.default_rng(size[0] * 7 + size[1])
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


# --- Fit geometry -------------------------------------------------------------------------------------------------


def test_fit_places_a_portrait_photo_into_a_landscape_scene_centred_with_side_margins() -> None:
    fit = fit_box(768, 1344, 768, 448)
    assert (fit.x, fit.y, fit.w, fit.h) == (256, 0, 256, 448) and fit.axis == "x" and fit.margins == (256, 256)
    assert fit.sides == "left and right" and not fit.exact
    assert fit.scaled(1344, 784) == (448, 0, 896, 784)  # the same box on the model's canvas
    odd = fit_box(1000, 1001, 768, 448)
    assert (odd.w, odd.h, odd.x) == (448, 448, 160) and sum(odd.margins) == 768 - 448
    record = fit.record()
    assert record["box"] == {"x": 256, "y": 0, "w": 256, "h": 448} and record["placement"] == "centred"


def test_fit_places_a_landscape_photo_into_a_portrait_scene_with_top_and_bottom_margins() -> None:
    fit = fit_box(1344, 768, 448, 768)
    assert (fit.x, fit.y, fit.w, fit.h) == (0, 256, 448, 256) and fit.axis == "y" and fit.sides == "top and bottom"
    wide = fit_box(2000, 500, 768, 448)
    assert (wide.w, wide.h, wide.y) == (768, 192, 128) and wide.margins == (128, 128)


def test_a_photo_of_the_scenes_shape_fits_exactly() -> None:
    for src in ((768, 448), (1536, 896), (384, 224)):
        fit = fit_box(*src, 768, 448)
        assert fit.exact and fit.axis is None and fit.box() == (0, 0, 768, 448) and fit.margins == (0, 0)


# --- Fit with blurred sides (post-S13 F2) ---------------------------------------------------------------------------


def _halves(size) -> Image.Image:
    """A photo whose left half is red and right half blue, with pixel-level noise (its pixels are checked exactly)."""
    w, h = size
    rng = np.random.default_rng(w * 13 + h)
    arr = rng.integers(0, 40, (h, w, 3), dtype=np.uint8)
    arr[:, : w // 2, 0] += 200
    arr[:, w // 2:, 2] += 200
    return Image.fromarray(arr)


@pytest.mark.parametrize("src", [(600, 800), (720, 1280)], ids=["portrait-3x4", "portrait-9x16"])
def test_blurred_sides_keep_the_photo_bit_exact_and_fill_the_margins_with_its_blurred_darkened_copy(src) -> None:
    photo = _halves(src)
    fit = fit_box(*src, *SIZE)
    assert fit.axis == "x" and fit.h == 448 and min(fit.margins) > 0
    made = start_compose.blurred_sides(photo, fit)
    assert made.size == SIZE and made.mode == "RGB"
    assert made.crop(fit.box()).tobytes() == start_compose.original_pixels(photo, fit).tobytes()  # bit for bit
    arr = np.asarray(made, dtype=np.int16)
    left, right = arr[:, : fit.x - 1], arr[:, fit.x + fit.w + 1:]
    assert left.size and right.size
    # The same photo, cover-scaled: its red left half is behind the left margin, its blue right half behind the right.
    assert left[..., 0].mean() > 3 * left[..., 2].mean() and right[..., 2].mean() > 3 * right[..., 0].mean()
    # Darkened: the margins' red (left) / blue (right) is about BLURRED_DARKEN of the photo's (200 + noise ~19.5).
    assert abs(left[: , : fit.x // 2, 0].mean() - start_compose.BLURRED_DARKEN * 219.5) < 4
    assert abs(right[:, -(right.shape[1] // 2):, 2].mean() - start_compose.BLURRED_DARKEN * 219.5) < 4
    # Blurred: the photo's pixel noise is gone (neighbours differ by a few levels at most; the photo's by up to 39).
    for side in (left, right):
        assert np.abs(np.diff(side, axis=0)).max() <= 4 and np.abs(np.diff(side, axis=1)).max() <= 4
    # As the module says: cover-scaled (cut centred), darkened, then a Gaussian of the longer side / 32.
    cover = np.asarray(ImageOps.fit(photo, SIZE, Image.Resampling.LANCZOS, centering=(0.5, 0.5)), dtype=np.float64)
    dark = Image.fromarray(np.clip(np.rint(cover * 0.8), 0, 255).astype(np.uint8))
    expected = np.asarray(dark.filter(ImageFilter.GaussianBlur(24.0)))
    assert start_compose.blurred_sigma(*SIZE) == 24.0 and start_compose.BLURRED_DARKEN == 0.8
    outside = _outside(fit.box(), SIZE)
    assert (np.asarray(made)[outside] == expected[outside]).all()
    assert start_compose.blurred_sides(photo, fit).tobytes() == made.tobytes()  # deterministic


def test_blurred_sides_go_top_and_bottom_for_a_wide_photo_and_a_photo_that_fits_has_none() -> None:
    photo = _halves((2000, 500))
    fit = fit_box(2000, 500, *SIZE)
    made = start_compose.blurred_sides(photo, fit)
    assert fit.axis == "y" and made.crop(fit.box()).tobytes() == start_compose.original_pixels(photo, fit).tobytes()
    top = np.asarray(made, dtype=np.int16)[: fit.y - 1]
    assert np.abs(np.diff(top, axis=1)).max() <= 6 and top[:, :200, 0].mean() > 3 * top[:, :200, 2].mean()
    exact = fit_box(1536, 896, *SIZE)
    landscape = _halves((1536, 896))
    assert exact.exact and start_compose.blurred_sides(landscape, exact).tobytes() == \
        start_compose.original_pixels(landscape, exact).tobytes()  # fmt: skip
    with pytest.raises(ValueError):
        start_compose.blurred_sides(landscape, fit)  # the fit is for another image
    assert start_compose.blurred_record(fit) == {"cover": "centred", "darken": 0.8, "blur": "gaussian", "sigma_px": 24.0}


# --- the composite -------------------------------------------------------------------------------------------------


def _composite_case():
    fit = fit_box(500, 900, 768, 448)
    rng = np.random.default_rng(3)
    original = Image.fromarray(rng.integers(0, 256, (fit.h, fit.w, 3), dtype=np.uint8))
    model = Image.fromarray(rng.integers(0, 256, (784, 1344, 3), dtype=np.uint8))
    return fit, original, model


def test_the_composite_keeps_the_original_pixels_bit_exact() -> None:
    fit, original, model = _composite_case()
    final, info = start_compose.composite(model, original, fit)
    assert final.size == (768, 448) and final.mode == "RGB"
    assert final.crop(fit.box()).tobytes() == original.tobytes()
    assert start_compose.box_sha256(final, fit.box()) == hashlib.sha256(original.tobytes()).hexdigest()
    assert info["feather_px"] == start_compose.FEATHER_PX and info["edge_difference"] > 0


def test_the_seam_blend_is_confined_to_the_margin_next_to_the_photo() -> None:
    fit, original, model = _composite_case()
    final, _ = start_compose.composite(model, original, fit)
    scene = np.asarray(model.resize((768, 448), Image.Resampling.LANCZOS), dtype=np.int16)
    out = np.asarray(final, dtype=np.int16)
    feather = start_compose.FEATHER_PX
    left, right = fit.x, fit.x + fit.w
    changed = np.any(out != scene, axis=(0, 2))  # per column: anything different from the model's output
    assert not changed[: left - feather].any() and not changed[right + feather:].any()  # beyond the feather: the model's
    assert changed[left - feather: left].sum() >= feather - 1 and changed[right: right + feather].sum() >= feather - 1
    # The blend fades out: the column next to the photo moves the most.
    moved = np.abs(out - scene).mean(axis=(0, 2))
    assert moved[left - 1] > moved[left - feather] and moved[right] > moved[right + feather - 1]
    assert [start_compose.seam_weight(d) for d in (0, 1, feather, feather + 1)] == [0.0, feather / (feather + 1),
                                                                                    1 / (feather + 1), 0.0]


# --- the margin fills (post-S13 F1) ------------------------------------------------------------------------------------


def _fill_cases():
    """(photo, fit, canvas size) for side margins (a tall photo, a landscape scene) and top/bottom margins."""
    rng = np.random.default_rng(11)
    tall = Image.fromarray(rng.integers(0, 256, (1344, 768, 3), dtype=np.uint8))
    wide = Image.fromarray(rng.integers(0, 256, (500, 1500, 3), dtype=np.uint8))
    return [(tall, fit_box(768, 1344, *SIZE), edit_size(*SIZE)), (wide, fit_box(1500, 500, 448, 768), (448, 768))]


def _outside(box, size):
    left, top, right, bottom = box
    inside = np.zeros((size[1], size[0]), dtype=bool)
    inside[top:bottom, left:right] = True
    return ~inside


def test_the_models_canvas_is_the_photo_in_its_box_on_plain_grey() -> None:
    for photo, fit, size in _fill_cases():
        left, top, right, bottom = fit.scaled(*size)
        expected = Image.new("RGB", size, start_compose.FILL)
        expected.paste(photo.resize((right - left, bottom - top), Image.Resampling.LANCZOS), (left, top))
        canvas = start_compose.model_canvas(photo, fit, size)
        assert canvas.tobytes() == expected.tobytes()
        outside = _outside((left, top, right, bottom), size)
        assert outside.sum() > 0 and (np.asarray(canvas)[outside] == 128).all()


def test_the_blend_band_cross_fades_inside_the_box_and_keeps_the_rest_of_the_photo_exact() -> None:
    fit, original, model = _composite_case()  # side margins
    assert start_compose.band_px(fit, (1344, 784), 0) == 0
    band = start_compose.band_px(fit, (1344, 784), 64)
    assert band == 64 * 768 // 1344 == 36
    ramp = start_compose.band_ramp(band)
    assert ramp[0] > 0 and ramp[-1] < 1 and (np.diff(ramp) > 0).all()  # inner edge -> photo's edge, never 0 or 1
    np.testing.assert_allclose(ramp + ramp[::-1], 1.0)  # a symmetric raised cosine
    final, info = start_compose.composite(model, original, fit, band=band)
    assert info["band_px"] == band and info["ramp"] == "cosine" and info["sides"] == ["left", "right"]
    out = np.asarray(final, dtype=np.int64)
    box = out[fit.y:fit.y + fit.h, fit.x:fit.x + fit.w]
    orig = np.asarray(original, dtype=np.int64)
    scene = np.asarray(model.resize((768, 448), Image.Resampling.LANCZOS), dtype=np.int64)
    assert (box[:, band:fit.w - band] == orig[:, band:fit.w - band]).all()  # box minus the band: exact
    model_box = scene[fit.y:fit.y + fit.h, fit.x:fit.x + fit.w]
    for j, wgt in enumerate(ramp):  # left band: the photo's edge is column 0 (the most model), inner edge column band-1
        expected = np.rint((1 - wgt) * orig[:, band - 1 - j] + wgt * model_box[:, band - 1 - j])
        assert (box[:, band - 1 - j] == expected).all()
        right = fit.w - band + j
        assert (box[:, right] == np.rint((1 - wgt) * orig[:, right] + wgt * model_box[:, right])).all()
    margins = np.ones(768, dtype=bool)
    margins[fit.x:fit.x + fit.w] = False
    assert (out[:, margins] == scene[:, margins]).all()  # the margins: the model's output unchanged
    top = fit_box(1344, 768, 448, 768)  # top/bottom margins: the band runs along rows
    rng = np.random.default_rng(9)
    o2 = Image.fromarray(rng.integers(0, 256, (top.h, top.w, 3), dtype=np.uint8))
    m2 = Image.fromarray(rng.integers(0, 256, (1344, 784, 3), dtype=np.uint8))
    b2 = start_compose.band_px(top, (784, 1344), 64)
    f2, i2 = start_compose.composite(m2, o2, top, band=b2)
    assert i2["sides"] == ["top", "bottom"] and b2 == 64 * 768 // 1344
    a2 = np.asarray(f2)[top.y:top.y + top.h, top.x:top.x + top.w]
    assert (a2[b2:top.h - b2] == np.asarray(o2)[b2:top.h - b2]).all()


def test_a_matching_model_rendition_leaves_the_margins_as_the_model_drew_them() -> None:
    fit = fit_box(500, 900, 768, 448)
    rng = np.random.default_rng(5)
    scene = Image.fromarray(rng.integers(0, 256, (448, 768, 3), dtype=np.uint8))
    original = scene.crop(fit.box())
    final, info = start_compose.composite(scene, original, fit)
    assert final.tobytes() == scene.tobytes() and info["edge_difference"] == 0.0


# --- the prompts ---------------------------------------------------------------------------------------------------


def test_the_prompts_come_from_the_guidance_files_and_an_override_replaces_them(tmp_path) -> None:
    lib = GuideLibrary(SHIPPED, tmp_path / "guidance")
    fit = start_prompts.load(lib, start_prompts.FIT_TASK)
    assert fit.file == "tasks/start-fit.md" and not fit.errors
    words = start_prompts.fit_prompt(fit, "image", "left and right")
    assert words.startswith("image 1 is a photograph") and "grey bands at the left and right" in words
    assert "{" not in words and "<!--" not in words
    gen = start_prompts.load(lib, start_prompts.GENERATE_TASK)
    assert start_prompts.generate_prompt(gen, "image", "A woman on a pier at dawn.", []) == "A woman on a pier at dawn."
    two = start_prompts.generate_prompt(gen, "image", "Two hikers at a lake.", ["Ada", "Bo"])
    assert two == ("Two hikers at a lake. Exactly one person in this picture is Ada, the person shown in image 1. Exactly "
                   "one person in this picture is Bo, the person shown in image 2. Each reference picture (image 1 and "
                   "image 2) shows identity only, not another person to place in the scene: keep each person's face, "
                   "hair, skin tone, age and build exactly as in their picture. Show them in the scene described above, "
                   "in its own setting and light.")  # S1b's W1, one sentence per actor
    (tmp_path / "w1" / "tasks").mkdir(parents=True)  # the measured wording, as the measurement sent it (an override)
    shutil.copyfile(REPO / "tests" / "fixtures" / "guidance" / "start-generate-measured.md",
                    tmp_path / "w1" / "tasks" / "start-generate.md")
    measured = start_prompts.load(GuideLibrary(SHIPPED, tmp_path / "w1"), start_prompts.GENERATE_TASK)
    assert measured.file.endswith("(override)") and not measured.errors
    for text, cast in (("A woman sits on a bench.", ["Wren"]), ("Two hikers.", ["Ada", "Bo"]), ("A lake.", [])):
        for word in ("image", "Picture"):  # the shipped file sends exactly what S1b measured
            assert start_prompts.generate_prompt(gen, word, text, cast) == start_prompts.generate_prompt(measured, word,
                                                                                                         text, cast)
    (tmp_path / "guidance" / "tasks").mkdir(parents=True)
    (tmp_path / "guidance" / "tasks" / "start-generate.md").write_text("Cinematic still: {text}\n[actors] With {cast}.\n",
                                                                     encoding="utf-8")  # fmt: skip
    over = start_prompts.load(lib, start_prompts.GENERATE_TASK)
    assert over.file == "tasks/start-generate.md (override)"
    assert start_prompts.generate_prompt(over, "image", "A lake.", ["Ada"]) == "Cinematic still: A lake. With image 1 shows Ada."
    (tmp_path / "guidance" / "tasks" / "start-fit.md").write_text("", encoding="utf-8")
    empty = start_prompts.load(lib, start_prompts.FIT_TASK)
    assert empty.file == "tasks/start-fit.md" and "empty override is not used" in empty.errors[0]
    with pytest.raises(start_prompts.TextRejected):
        start_prompts.text_of("   ")
    assert start_prompts.text_of(" a  red\n door ") == "a red door"


def test_an_each_actor_line_is_kept_once_per_actor_and_count_says_how_many(tmp_path) -> None:
    lib = GuideLibrary(SHIPPED, tmp_path / "guidance")
    (tmp_path / "guidance" / "tasks").mkdir(parents=True)
    (tmp_path / "guidance" / "tasks" / "start-generate.md").write_text(
        "<!-- note -->\n{text}\n[actors] This picture shows exactly {count}.\n"
        "[each-actor] {name} is the person shown in {picture}.\n[actors] Keep {photos} as identity only.\n",
        encoding="utf-8")  # fmt: skip
    over = start_prompts.load(lib, start_prompts.GENERATE_TASK)
    assert start_prompts.generate_prompt(over, "image", "A lake.", []) == "A lake."  # no actor: no actor line
    assert start_prompts.generate_prompt(over, "image", "A lake.", ["Ada"]) == (
        "A lake. This picture shows exactly one person. Ada is the person shown in image 1. Keep image 1 as identity only.")
    assert start_prompts.generate_prompt(over, "Picture", "A {name} lake.", ["Ada", "Bo"]) == (
        "A {name} lake. This picture shows exactly two people. Ada is the person shown in Picture 1. Bo is the person "
        "shown in Picture 2. Keep Picture 1 and Picture 2 as identity only.")  # the Owner's braces are kept as typed


# --- the jobs ------------------------------------------------------------------------------------------------------


def test_fit_runs_the_image_model_on_the_canvas_and_puts_the_original_pixels_back(tmp_path) -> None:
    seen = []
    runner, host = _runner(tmp_path, seen=seen)
    photo = _photo(tmp_path / "tall.png")
    started = runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo)
    assert started["state"] == "queued" and started["running"] and started["seed"] == start_jobs.seed_for("fit", 0)
    _wait(runner)
    view = runner.view()
    assert view["last"]["state"] == "done" and view["last"]["message"].startswith("Made with flux2-klein-4b")
    assert host.calls == ["pause", "stop", "resume"]  # the sheet's GPU hand-off, both ways
    job = seen[0].job
    assert seen[0].args[-3] == "render" and job["family"] == "flux2-klein" and job["loras"] == []
    (plan,) = job["views"]
    ew, eh = edit_size(*SIZE)
    assert (plan["width"], plan["height"]) == (ew, eh) and len(plan["images"]) == 1 and plan["steps"] == 4
    assert plan["prompt"].startswith("image 1 is a photograph") and "left and right" in plan["prompt"]
    result = view["result"]
    assert result["mode"] == "fit" and result["url"] == f"/api/seed/start-image/{started['job_id']}/image.png"
    assert result["box"] == {"x": 256, "y": 0, "w": 256, "h": 448} and result["size"] == list(SIZE)
    path, record = runner.take(started["job_id"], SIZE)
    fit = fit_box(768, 1344, *SIZE)
    original = start_compose.original_pixels(anchors.decode_upload(photo), fit)
    with Image.open(path) as made:
        assert made.size == SIZE and made.crop(fit.box()).tobytes() == original.tobytes()  # bit for bit
        left = np.asarray(made.crop((0, 0, fit.x - start_compose.FEATHER_PX, 448)))
        assert left[..., 1].min() == 90 and left[..., 2].max() == 40  # the painted margins, untouched
    assert record["mode"] == "fit" and record["model"]["id"] == "flux2-klein-4b" and record["seed"] == plan["seed"]
    assert record["prompt"] == plan["prompt"] and record["axis"] == "x" and record["canvas_box"] == list(fit.scaled(ew, eh))
    assert record["original_sha256"] == hashlib.sha256(original.tobytes()).hexdigest()
    assert record["source_sha256"] == hashlib.sha256(photo.read_bytes()).hexdigest()
    assert record["timings"]["render_s"] == 1.25 and record["timings"]["load_s"] == 2.5 and record["seam"]["feather_px"]
    assert record["prompt_files"] == ["tasks/start-fit.md"] and record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert not (path.parent / "inputs").exists()  # working files go; the result stays until used


def test_fit_by_default_blurs_the_sides_at_once_without_a_model_or_the_gpu(tmp_path) -> None:
    seen = []
    runner, host = _runner(tmp_path, seen=seen)  # both models installed: blurred sides still use none
    photo = _photo(tmp_path / "tall.png")
    done = runner.start(start_jobs.FIT, size=SIZE, image=photo)  # no fit_mode: blurred (post-S13 F2)
    assert done["state"] == "done" and not done["running"] and done["fit_mode"] == "blurred"
    assert seen == [] and host.calls == [] and not runner.running  # no driver child, rendering never paused
    view = runner.view()
    result = view["result"]
    assert result["job_id"] == done["job_id"] and result["fit_mode"] == "blurred" and result["model"] is None
    assert result["seed"] is None and result["box"] == {"x": 256, "y": 0, "w": 256, "h": 448} and not result["exact"]
    path, record = runner.take(done["job_id"], SIZE)
    fit = fit_box(768, 1344, *SIZE)
    decoded = anchors.decode_upload(photo)
    with Image.open(path) as made:
        assert made.tobytes() == start_compose.blurred_sides(decoded, fit).tobytes()
        assert made.crop(fit.box()).tobytes() == start_compose.original_pixels(decoded, fit).tobytes()
    assert record["mode"] == "fit" and record["fit_mode"] == "blurred" and record["exact"] is False
    assert record["blurred"] == start_compose.blurred_record(fit) and record["model"] is None and record["seed"] is None
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() and record["axis"] == "x"
    assert record["original_sha256"] == hashlib.sha256(start_compose.original_pixels(decoded, fit).tobytes()).hexdigest()
    assert record["source_sha256"] == hashlib.sha256(photo.read_bytes()).hexdigest()
    assert sorted(p.name for p in path.parent.iterdir()) == ["image.png", "source.png"]
    blurred = runner.start(start_jobs.FIT, size=SIZE, fit_mode=start_jobs.BLURRED, image=photo, attempt=3)
    assert runner.view()["result"]["job_id"] == blurred["job_id"] and runner.result_file(done["job_id"]) is None
    again = runner.result_file(blurred["job_id"])
    assert hashlib.sha256(again.read_bytes()).hexdigest() == record["sha256"]  # deterministic: the same bytes again
    with pytest.raises(start_jobs.StartRejected, match="blurred or outpaint"):
        runner.start(start_jobs.FIT, size=SIZE, fit_mode="smear", image=photo)
    with pytest.raises(start_jobs.StartRejected, match="no Fit mode"):
        runner.start(start_jobs.GENERATE, size=SIZE, fit_mode=start_jobs.BLURRED, text="a lake")
    none, none_host = _runner(tmp_path / "none", slot_kw={"flux": False})  # no image model at all
    assert none.start(start_jobs.FIT, size=SIZE, image=photo)["state"] == "done" and none_host.calls == []
    busy, busy_host = _runner(tmp_path / "busy", host=fakes.Host(busy="a reference sheet is being made"))
    assert busy.start(start_jobs.FIT, size=SIZE, image=photo)["state"] == "done"  # no GPU: a sheet does not block it
    assert busy_host.calls == []


def test_outpaint_records_its_fit_mode(tmp_path) -> None:
    runner, _ = _runner(tmp_path)
    started = runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=_photo(tmp_path / "tall.png"))
    assert started["running"] and started["fit_mode"] == "outpaint"
    _wait(runner)
    _, record = runner.take(started["job_id"], SIZE)
    assert record["fit_mode"] == "outpaint" and record["model"]["id"] == "flux2-klein-4b" and "blurred" not in record
    assert runner.view()["result"]["fit_mode"] == "outpaint"


def test_the_fit_mode_is_a_preference_kept_across_launches(tmp_path) -> None:
    store = SavingStore()
    runner, _ = _runner(tmp_path / "a", prefs=None)
    runner._store = store
    assert runner.fit_mode() == "blurred" and runner.view()["fit_mode"] == "blurred"  # nothing stored: the default
    view = runner.set_fit_mode(OUT)
    assert view["fit_mode"] == "outpaint" and store.prefs == {start_jobs.FIT_MODE_PREFERENCE_KEY: "outpaint"}
    later, _ = _runner(tmp_path / "b")
    later._store = store  # the next launch reads the same store
    assert later.fit_mode() == "outpaint"
    with pytest.raises(start_jobs.StartRejected, match="blurred or outpaint"):
        later.set_fit_mode("smear")
    store.prefs[start_jobs.FIT_MODE_PREFERENCE_KEY] = "smear"  # a value no build knows: the default
    assert later.fit_mode() == "blurred"
    plain, _ = _runner(tmp_path / "c", actors=False)
    plain._store = None
    assert plain.set_fit_mode(OUT)["fit_mode"] == "outpaint"  # without a store: kept for this launch


def paints_canvas(proc) -> None:
    """:func:`paints`, keeping the canvas it was sent (the job's inputs go when it ends)."""
    with Image.open(proc.job["views"][0]["images"][0]) as canvas:
        proc.canvas = canvas.convert("RGB").copy()
    paints(proc)


def test_fit_edits_the_grey_canvas_without_a_mask(tmp_path) -> None:
    seen = []
    runner, _ = _runner(tmp_path / "c", seen=seen, script=paints_canvas)
    runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=_photo(tmp_path / "tall.png"))
    _wait(runner)
    outside = _outside(fit_box(768, 1344, *SIZE).scaled(*edit_size(*SIZE)), edit_size(*SIZE))
    assert (np.asarray(seen[0].canvas)[outside] == 128).all()  # the edit path: the grey canvas
    assert "mask" not in seen[0].job["views"][0] and "inpaint" not in seen[0].job
    record = runner.take(runner.view()["result"]["job_id"], SIZE)[1]
    assert record["fit_path"] == "edit" and record["fill"] == [128, 128, 128] and "blend" not in record


def test_fits_outpaint_without_the_green_path_says_it_is_experimental(tmp_path) -> None:
    seen = []
    runner, _ = _runner(tmp_path, seen=seen)  # klein without its outpaint LoRA, no pick
    view = runner.view()
    fit = next(m for m in view["modes"] if m["id"] == "fit")
    assert fit["available"] and fit["model"] is None and fit["caveat"] is None  # post-S13 F2: blurred needs no model
    blurred, outpaint = view["fit_modes"]
    assert (blurred["id"], blurred["available"], blurred["caveat"]) == ("blurred", True, None)
    assert outpaint["id"] == "outpaint" and outpaint["label"] == "Outpaint (experimental)"
    assert outpaint["model"]["id"] == "flux2-klein-4b" and outpaint["caveat"] == start_jobs.FIT_CAVEAT
    assert start_jobs.FIT_CAVEAT.startswith("Experimental") and "Blurred sides is the reliable option" in outpaint["caveat"]
    assert next(m for m in view["modes"] if m["id"] == "generate")["caveat"] is None
    assert view["actors_caveat"] is None and start_jobs.ACTORS_CAVEAT is None  # passed S1b's test: no mark
    runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=_photo(tmp_path / "tall.png"))
    _wait(runner)
    assert seen[0].job["family"] == "flux2-klein"


def test_fill_again_uses_the_next_seed_and_replaces_the_previous_result(tmp_path) -> None:
    seen = []
    runner, _ = _runner(tmp_path, seen=seen)
    photo = _photo(tmp_path / "tall.png")
    first = runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo)
    _wait(runner)
    again = runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo, attempt=1)
    _wait(runner)
    assert [p.job["views"][0]["seed"] for p in seen] == [start_jobs.seed_for("fit", 0), start_jobs.seed_for("fit", 1)]
    assert runner.view()["result"]["job_id"] == again["job_id"] and runner.view()["result"]["attempt"] == 1
    assert runner.result_file(first["job_id"]) is None and not (runner.root / first["job_id"]).exists()


def test_the_owners_image_model_pick_chooses_the_fit_model(tmp_path) -> None:
    seen = []
    prefs = {picks.PREFERENCE_KEY: {picks.IMAGE_MODEL: "flux2-klein-4b"}}
    runner, _ = _runner(tmp_path, seen=seen, prefs=prefs)
    fit = next(m for m in runner.view()["fit_modes"] if m["id"] == OUT)
    assert fit["available"] and fit["model"]["id"] == "flux2-klein-4b"
    runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=_photo(tmp_path / "tall.png"))
    _wait(runner)
    assert seen[0].job["family"] == "flux2-klein"
    gone = {picks.PREFERENCE_KEY: {picks.IMAGE_MODEL: "my-other-model"}}
    runner, _ = _runner(tmp_path / "gone", seen=seen, prefs=gone)
    generate = next(m for m in runner.view()["modes"] if m["id"] == "generate")
    assert generate["available"] and generate["model"]["id"] == "flux2-klein-4b"  # a pick gone: the first found
    assert generate["notes"][0].startswith("the picked image model my-other-model is not usable")


def test_an_exact_fit_needs_no_model_and_no_gpu(tmp_path) -> None:
    seen = []
    runner, host = _runner(tmp_path, seen=seen, slot_kw={"flux": False})  # no model at all
    photo = _photo(tmp_path / "wide.png", (1536, 896))
    expected = anchors.normalize_upload(photo, tmp_path / "fill.png", width=768, height=448)
    for fit_mode in (None, start_jobs.BLURRED, OUT):  # post-S13 F2: in either Fit mode (None: blurred)
        done = runner.start(start_jobs.FIT, size=SIZE, fit_mode=fit_mode, image=photo)
        assert done["state"] == "done" and "fits exactly" in done["message"] and not done["running"]
        assert seen == [] and host.calls == []
        path, record = runner.take(done["job_id"], SIZE)
        with Image.open(path) as made, Image.open(expected.path) as filled:
            assert made.tobytes() == filled.tobytes()  # the same pixels as a Fill of the same photo
        assert record["exact"] is True and record["model"] is None and record["fit_mode"] == (fit_mode or "blurred")


def test_generate_from_words_alone_sends_no_picture_and_the_text_is_the_prompt(tmp_path) -> None:
    seen = []
    runner, host = _runner(tmp_path, seen=seen)
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse keeper on a stormy cliff at dusk.")
    _wait(runner)
    plan = seen[0].job["views"][0]
    assert seen[0].job["family"] == "flux2-klein" and plan["images"] == [] and plan["kind"] == "generate"
    assert plan["prompt"] == "A lighthouse keeper on a stormy cliff at dusk." and plan["seed"] == start_jobs.seed_for("generate")
    result = runner.view()["result"]
    path, record = runner.take(result["job_id"], SIZE)
    with Image.open(path) as made:
        assert made.size == SIZE and made.getpixel((10, 10)) == (60, 120, 160)
    assert record["mode"] == "generate" and record["text"] == plan["prompt"] and "box" not in record
    assert record["model_output_size"] == list(edit_size(*SIZE)) and host.calls == ["pause", "stop", "resume"]


def test_generate_takes_the_owners_klein_lora_at_full_strength_and_a_switch_turns_it_off(tmp_path) -> None:
    """Post-S13 L6: FLUX.2 [klein] takes LoRAs; an override LoRA of no known role is on by default."""
    seen = []
    runner, _ = _runner(tmp_path, seen=seen)
    fakes.klein_lora(tmp_path / "models" / "image" / "flux2-klein-4b" / "lora")
    runner.start(start_jobs.GENERATE, size=SIZE, text="A woman with short red hair on a bench by a cabin.")
    _wait(runner)
    job = seen[0].job
    assert job["family"] == "flux2-klein" and [(x["id"], x["role"], x["strength"]) for x in job["loras"]] == [
        ("t2gloss", "other", 1.0)]
    assert not any("takes no LoRA" in n for n in job["selection_notes"])
    seen.clear()
    runner2, _ = _runner(tmp_path / "b", seen=seen, prefs={picks.PREFERENCE_KEY: {"lora-on:flux2-klein-4b:t2gloss": "off"}})
    fakes.klein_lora(tmp_path / "b" / "models" / "image" / "flux2-klein-4b" / "lora")
    runner2.start(start_jobs.GENERATE, size=SIZE, text="A woman with short red hair on a bench by a cabin.")
    _wait(runner2)
    assert seen[0].job["loras"] == []


def test_generate_with_cast_actors_sends_each_actors_face_picture_and_names_them(tmp_path) -> None:
    seen = []
    runner, _ = _runner(tmp_path, seen=seen, script=paints_seen)
    runner.start(start_jobs.GENERATE, size=SIZE, text="Two friends share a picnic.", actors=[OTHER, ACTOR])
    _wait(runner)
    plan = seen[0].job["views"][0]
    assert len(plan["images"]) == 2
    assert seen[0].sizes == [sources.CANVAS[sources.CLOSE]] * 2  # each a sheet's face close-up picture
    assert ("Exactly one person in this picture is Bo, the person shown in image 1. Exactly one person in this picture is "
            "Ada, the person shown in image 2. Each reference picture (image 1 and image 2)") in plan["prompt"]
    record = runner.view()["result"]
    _, stored = runner.take(record["job_id"], SIZE)
    assert [(a["actor_id"], a["name"], a["role"]) for a in stored["actors"]] == [(OTHER, "Bo", "face"), (ACTOR, "Ada", "face")]
    # No BiRefNet in this rig: the Owner chose the original photos (W16: never a silent fall-back to them).
    assert stored["sources_setting"] == cutouts.ORIGINAL and stored["sources_mode"] == cutouts.ORIGINAL
    assert stored["sources_reason"] is None
    assert record["actors"] == [OTHER, ACTOR]
    # The cut-out setting without BiRefNet asks to download it first (models_needed); a job that starts anyway
    # (the model went missing) fails plainly instead of using the original photos.
    asking, _ = _runner(tmp_path / "asking", prefs={cutouts.PREFERENCE_KEY: cutouts.CUTOUT})
    assert asking.models_needed(start_jobs.GENERATE, None, [ACTOR]) == ("birefnet",)
    assert asking.models_needed(start_jobs.GENERATE, None, []) == ()
    asking.start(start_jobs.GENERATE, size=SIZE, text="Two friends share a picnic.", actors=[ACTOR])
    _wait(asking)
    failed = asking.view()["last"]
    assert failed["state"] == "failed" and "background-removal model (BiRefNet) is not installed" in failed["message"]


def test_generate_cuts_the_actors_photos_out_when_the_sheet_setting_says_so(tmp_path) -> None:
    seen = []
    runner, _ = _runner(tmp_path, seen=seen, script=fakes.by_command(render=paints),
                        cutout=lambda s: fakes.CUTOUT_MODEL)  # fmt: skip
    runner.start(start_jobs.GENERATE, size=SIZE, text="Ada at a market.", actors=[ACTOR])
    _wait(runner)
    assert [p.args[-3] for p in seen] == ["cutout", "render"]
    _, record = runner.take(runner.view()["result"]["job_id"], SIZE)
    assert record["sources_mode"] == cutouts.CUTOUT and record["cutout_model"] == fakes.CUTOUT_MODEL.id


def test_refusals_change_nothing_and_say_why(tmp_path) -> None:
    runner, host = _runner(tmp_path)
    photo = _photo(tmp_path / "tall.png")
    cases = [
        (lambda: runner.start("fill", size=SIZE, image=photo), "needs no job"),
        (lambda: runner.start(start_jobs.FIT, size=SIZE), "photo alone"),
        (lambda: runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo, attempt=-1), "whole number"),
        (lambda: runner.start(start_jobs.GENERATE, size=SIZE, text="  "), "in words"),
        (lambda: runner.start(start_jobs.GENERATE, size=SIZE, image=photo, text="x"), "takes no photo"),
        (lambda: runner.start(start_jobs.GENERATE, size=SIZE, text="x", actors=[ACTOR, ACTOR]), "appears once"),
        (lambda: runner.start(start_jobs.GENERATE, size=SIZE, text="x", actors=[ACTOR] * 0 + [f"actor_{i:016x}" for i in range(5)]),
         "at most 4"),
    ]
    for call, words in cases:
        with pytest.raises(start_jobs.StartRejected, match=words):
            call()
    with pytest.raises(KeyError):
        runner.start(start_jobs.GENERATE, size=SIZE, text="x", actors=["actor_00000000000000ff"])
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(start_jobs.StartRejected, match="unusable image"):
        runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=bad)
    runner.actors.photos[ACTOR] = []
    with pytest.raises(start_jobs.StartRejected, match="Ada has no cropped photo"):
        runner.start(start_jobs.GENERATE, size=SIZE, text="x", actors=[ACTOR])
    assert host.calls == [] and runner.view()["result"] is None and not runner.running

    busy, _ = _runner(tmp_path / "busy", host=fakes.Host(busy="a reference sheet is being made; wait for it to finish"))
    with pytest.raises(start_jobs.StartRejected, match="reference sheet is being made"):
        busy.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo)
    assert not any((busy.root).glob("start_*"))  # nothing kept

    none, _ = _runner(tmp_path / "none", slot_kw={"flux": False})
    assert [m["available"] for m in none.view()["modes"]] == [True, True, False]  # Fill and Fit (blurred) always work
    assert [(m["id"], m["available"]) for m in none.view()["fit_modes"]] == [("blurred", True), ("outpaint", False)]
    assert none.view()["fit_modes"][1]["note"] == start_jobs.NO_IMAGE_MODEL
    with pytest.raises(start_jobs.StartRejected, match="No image model is installed"):
        none.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo)


def test_one_job_at_a_time_cancel_kills_it_and_resumes_rendering_and_a_result_must_match(tmp_path) -> None:
    gate = threading.Event()
    seen = []
    runner, host = _runner(tmp_path, script=held(gate), seen=seen)
    photo = _photo(tmp_path / "tall.png")
    job = runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo)
    deadline = time.monotonic() + 10
    while runner.view()["running"]["state"] != "rendering" and time.monotonic() < deadline:
        threading.Event().wait(0.01)
    assert runner.view()["paused_note"] == start_jobs.PAUSED_NOTE
    with pytest.raises(start_jobs.StartRejected, match="one at a time"):
        runner.start(start_jobs.GENERATE, size=SIZE, text="a lake")
    with pytest.raises(start_jobs.StartRejected, match="being made"):
        runner.take(job["job_id"], SIZE)
    assert runner.cancel()["job_id"] == job["job_id"]
    _wait(runner)
    assert seen[0].killed and runner.view()["last"]["state"] == "cancelled"
    assert host.calls == ["pause", "stop", "resume"] and runner.view()["result"] is None
    assert runner.cancel() is None

    gate.set()
    done = runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo, attempt=1)
    _wait(runner)
    with pytest.raises(start_jobs.StartRejected, match="made for 768x448"):
        runner.take(done["job_id"], (1024, 576))
    with pytest.raises(start_jobs.StartRejected, match="not here any more"):
        runner.take("start_0000000000000000", SIZE)
    path, _ = runner.take(done["job_id"], SIZE)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(start_jobs.StartRejected, match="changed on disk"):
        runner.take(done["job_id"], SIZE)


def test_a_failed_render_keeps_the_previous_result_and_says_why(tmp_path, caplog) -> None:
    runner, _ = _runner(tmp_path)
    photo = _photo(tmp_path / "tall.png")
    first = runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo)
    _wait(runner)
    runner._spawn = fakes.spawner(fakes.fails_after_first)
    runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=photo, attempt=1)
    _wait(runner)
    last = runner.view()["last"]
    assert last["state"] == "failed" and last["message"] == (
        "The starting image failed while making the picture. Try again; if it fails again, restart the app.")
    assert "the image model stopped (exit " in caplog.text  # with its last error line
    assert runner.view()["result"]["job_id"] == first["job_id"]


def _runs_out_of_memory(proc) -> None:  # noqa: ANN001
    """The driver's ``render`` when torch runs out of the card's memory while the model loads (W48b2's event)."""
    proc.emit("phase", phase="loading", vram_total_gib=15.99, vram_cap_gib=13.99, host_avail_gib=40.0)
    proc.emit("out_of_memory", vram_total_gib=15.99)
    proc.exit(1)


@pytest.mark.parametrize("mode", [start_jobs.GENERATE, start_jobs.FIT])
def test_running_out_of_the_cards_memory_says_so_and_what_to_do_instead(tmp_path, mode) -> None:
    """W48b2: the image model running out of the graphics card's memory (Generate, Fit's outpaint) is said in plain
    words with what to do instead, never the exception's text; the technical line stays in the log."""
    runner, host = _runner(tmp_path, script=_runs_out_of_memory)
    if mode == start_jobs.FIT:
        runner.start(start_jobs.FIT, size=SIZE, fit_mode=OUT, image=_photo(tmp_path / "tall.png"))
    else:
        runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    last = runner.view()["last"]
    assert last["state"] == "failed" and last["message"] == start_jobs.out_of_memory_text(mode, 15.99)
    assert "OutOfMemoryError" not in last["message"] and "16 GB" in last["message"]
    assert host.calls[-1] == "resume"  # rendering resumes as after any failure


def test_the_drivers_render_names_an_out_of_memory_failure(tmp_path, monkeypatch) -> None:
    """W48b2: the driver's ``render`` command reports torch's out-of-memory error as its own event (with the card's
    memory) and still fails, so the job's message can say it in plain words."""
    import json

    import torch

    from i_am_the_director_now.imagegen import driver
    from i_am_the_director_now.training.driver import Events

    class Runner:
        def __init__(self, job, events) -> None:  # noqa: ANN001
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")

    monkeypatch.setattr(driver, "Flux2Klein", Runner)
    monkeypatch.setattr(driver, "memory", lambda: {})
    monkeypatch.setattr(driver.vram_cap, "read_card", lambda cap: driver.device_memory.Card(22.5, 31.84))  # whole
    monkeypatch.setattr(driver, "limit_vram", lambda card: 20.38)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"family": "flux2-klein", "views": []}), encoding="utf-8")
    events = tmp_path / "events.jsonl"
    with pytest.raises(torch.cuda.OutOfMemoryError):
        driver.render(job, Events(events))
    kinds = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert kinds[-1]["event"] == "out_of_memory" and kinds[-1]["vram_total_gib"] == 31.84  # the card's, as read


def test_a_new_launch_removes_old_previews(tmp_path) -> None:
    root = tmp_path / "media" / "start-images" / "start_0123456789abcdef"
    root.mkdir(parents=True)
    (root / "image.png").write_bytes(b"x")
    _runner(tmp_path)
    assert not root.parent.exists()


# --- over the API: Start scene from a made image -------------------------------------------------------------------


class StartRig(Rig):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        shutil.copytree(SHIPPED, root / "config" / "guidance", dirs_exist_ok=True)
        self.slot = fakes.image_slot(root / "models", lora=False)

    def factory(self, settings):
        runtime = super().factory(settings)
        self.seen: list = []
        runtime.start_images = start_jobs.StartImageRunner(
            settings, runtime, root=Path(runtime.media.uploads_root).parent / start_jobs.ROOT_DIR, actors=None,
            spawn=fakes.spawner(paints, seen=self.seen), scan=lambda s: detect.scan(self.slot), poll_s=0.01,
            store=runtime.store)  # fmt: skip
        return runtime


@pytest.fixture
def start_client(tmp_path):
    rig = StartRig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        yield client, rig


def _png(path: Path) -> bytes:
    buf = io.BytesIO()
    with Image.open(path) as opened:
        opened.save(buf, "PNG")
    return buf.getvalue()


def mp(image: bytes | None = None, **fields: str) -> list:
    """A multipart body (the page always sends multipart): the fields, and the image file when given."""
    parts = [(name, (None, value)) for name, value in fields.items()]
    return parts + ([("image", ("photo.png", image, "image/png"))] if image is not None else [])


def _made(client, rig, image: bytes | None = None, **form) -> dict:
    """W86 (ruling C4): a finished starting picture of the panel is kept as the next new scene's starting picture (the
    runner holds it no longer): the kept picture's record, with its draft ``id``, ``url`` and ``kept_sha256``."""
    response = client.post("/api/seed/start-image", files=mp(image, **form))
    assert response.status_code == 202, response.text
    _wait(rig.runtime.start_images)
    view = client.get("/api/seed/start-image").json()
    assert view["result"] is None and view["last"]["state"] == "done", view  # handed over before it said done
    return _kept(client)


def _kept(client) -> dict:
    start = client.get("/api/storyboard", params={"scope": "new"}).json()["start"]
    assert start is not None and start["source"] == "start"
    return {**start["made"]["start_record"], "id": start["id"], "url": start["url"], "kept_sha256": start["sha256"]}


def test_start_scene_from_a_fit_result_records_it_and_the_first_frame_is_the_composite(start_client, tmp_path) -> None:
    client, rig = start_client
    modes = client.get("/api/seed/start-image").json()["modes"]
    assert [(m["id"], m["available"]) for m in modes] == [("fill", True), ("fit", True), ("generate", True)]
    photo = _photo(tmp_path / "tall.png")
    result = _made(client, rig, _png(photo), mode="fit", fit_mode="outpaint", attempt="0")
    shown = client.get(result["url"])
    assert shown.status_code == 200 and shown.headers["content-type"] == "image/png"
    # W86 (C4): Start scene starts from the kept starting picture.
    response = client.post("/api/seed", files=mp(start_picture=result["id"], seed_prompt="she waves"))
    assert response.status_code == 202, response.text
    rig.wait_published(response.json()["revision"])
    first = rig.runtime.snapshot().preview
    assert hashlib.sha256(shown.content).hexdigest() == first.sha256 == result["sha256"]  # the composite, exactly
    session = rig.runtime.store.session(response.json()["epoch"])
    assert session.framing["mode"] == "fit" and session.framing["box"] == result["box"]
    assert session.framing["seed"] == result["seed"] and session.framing["prompt"] == result["prompt"]
    scene = next(s for s in client.get("/api/scenes").json()["scenes"] if s["epoch"] == response.json()["epoch"])
    assert scene["start"]["mode"] == "fit" and scene["start"]["model"] == "flux2-klein-4b"
    assert client.get("/api/storyboard", params={"scope": "new"}).json()["start"] is None  # used: it left the row
    rig.runtime.collect_media("test")
    assert client.get(result["url"]).status_code == 404  # removed at the collector's run
    again = client.post("/api/seed", files=mp(start_picture=result["id"]))
    assert again.status_code == 409 and "not kept any more" in again.json()["detail"]


def test_start_scene_from_a_blurred_fit_the_default_for_a_request_without_a_fit_mode(start_client, tmp_path) -> None:
    """Post-S13 F2, end to end without a GPU: an older page's Fit request (no ``fit_mode``) gets blurred sides at once,
    and the scene's first frame is that picture, exactly, through the same seed path as a Fill."""
    client, rig = start_client
    view = client.get("/api/seed/start-image").json()
    assert view["fit_mode"] == "blurred" and [m["id"] for m in view["fit_modes"]] == ["blurred", "outpaint"]
    photo = _photo(tmp_path / "tall.png", (720, 1280))
    made = client.post("/api/seed/start-image", files=mp(_png(photo), mode="fit", attempt="0"))
    assert made.status_code == 202, made.text
    assert made.json()["result"] is None and made.json()["last"]["state"] == "done"  # done at once, kept (W86)
    result = _kept(client)
    assert made.json()["running"] is None and result["fit_mode"] == "blurred" and result["model"] is None
    assert rig.seen == []  # no image driver started
    shown = client.get(result["url"]).content
    response = client.post("/api/seed", files=mp(start_picture=result["id"]))
    assert response.status_code == 202, response.text
    rig.wait_published(response.json()["revision"])
    first = rig.runtime.snapshot().preview
    assert hashlib.sha256(shown).hexdigest() == first.sha256 == result["sha256"]  # the blurred-sides picture, exactly
    fit = fit_box(720, 1280, *SIZE)
    with Image.open(first.path) as a0:
        assert a0.size == SIZE
        assert a0.crop(fit.box()).tobytes() == start_compose.original_pixels(anchors.decode_upload(photo), fit).tobytes()
    session = rig.runtime.store.session(response.json()["epoch"])
    assert session.framing["mode"] == "fit" and session.framing["fit_mode"] == "blurred"
    assert session.framing["blurred"] == start_compose.blurred_record(fit) and session.framing["box"] == result["box"]
    scene = next(s for s in client.get("/api/scenes").json()["scenes"] if s["epoch"] == response.json()["epoch"])
    assert scene["start"]["mode"] == "fit" and scene["start"]["fit_mode"] == "blurred" and scene["start"]["model"] is None


def test_the_fit_mode_over_the_api_a_preference_that_never_changes_the_requests_default(start_client, tmp_path) -> None:
    client, rig = start_client
    stored = client.put("/api/seed/start-image/fit-mode", json={"mode": "outpaint"})
    assert stored.status_code == 200 and stored.json()["fit_mode"] == "outpaint"
    assert rig.runtime.store.load_preferences()[start_jobs.FIT_MODE_PREFERENCE_KEY] == "outpaint"  # persisted
    assert client.get("/api/seed/start-image").json()["fit_mode"] == "outpaint"
    assert client.put("/api/seed/start-image/fit-mode", json={"mode": "smear"}).status_code == 422
    assert client.put("/api/seed/start-image/fit-mode", json={"mode": "blurred", "x": 1}).status_code == 422
    photo = _png(_photo(tmp_path / "tall.png"))
    old = _made(client, rig, photo, mode="fit", attempt="0")  # an older page sends no fit_mode: blurred
    assert old["fit_mode"] == "blurred" and rig.seen == []
    outpaint = _made(client, rig, photo, mode="fit", fit_mode="outpaint", attempt="0")
    assert outpaint["fit_mode"] == "outpaint" and outpaint["model"]["id"] == "flux2-klein-4b" and len(rig.seen) == 1
    for form, words in (({"mode": "fit", "fit_mode": "smear"}, "blurred or outpaint"),
                        ({"mode": "generate", "text": "x", "fit_mode": "blurred"}, "Fit's alone")):  # fmt: skip
        refused = client.post("/api/seed/start-image", files=mp(photo if form["mode"] == "fit" else None, **form))
        assert refused.status_code == 422 and words in refused.json()["detail"], refused.text


def test_a_preview_the_owner_did_not_use_is_removed_when_the_panel_is_closed(start_client) -> None:
    """W7: a Generate preview the Owner closed the panel on stayed until the next launch. W86 changed this test on
    purpose: no picture stays the runner's: the panel's starting picture is kept (ruling C4) and goes on Remove, and a
    picture made for an end picture (``for``) is kept in its end-picture place as its result not used yet."""
    client, rig = start_client
    kept = _made(client, rig, mode="generate", text="A red barn in snow.", attempt="0")
    assert kept["text"] == "A red barn in snow." and client.get(kept["url"]).status_code == 200
    removed = client.post("/api/storyboard/start/remove", json={})
    assert removed.status_code == 200 and removed.json()["start"] is None, removed.text
    rig.runtime.collect_media("test")
    assert client.get(kept["url"]).status_code == 404
    response = client.post("/api/seed/start-image", files=mp(mode="generate", text="A red barn in snow.", attempt="0",
                                                              **{"for": "opening-keyframe"}))  # fmt: skip
    assert response.status_code == 202, response.text
    _wait(rig.runtime.start_images)
    view = client.get("/api/seed/start-image").json()
    assert view["result"] is None and view["last"]["kept"]["source"] == "generate"  # no stray result
    place = client.get("/api/keyframes/place", params={"scope": "new"}).json()
    assert place["result"]["id"] == view["last"]["kept"]["id"]
    assert client.get("/api/storyboard", params={"scope": "new"}).json()["start"] is None
    assert client.post("/api/seed/start-image/discard", json={"job_id": "x"}).status_code in (404, 405)  # gone


def test_a_generate_picture_for_a_storyboard_beat_joins_that_beats_pictures_when_it_is_made(start_client) -> None:
    """W86b: every way of making a picture places it in its row: Generate for a beat's card (``beat``) is kept in that
    beat's pictures by its job (no runner result is left, Use only makes it the beat's end picture)."""
    client, rig = start_client
    beat = client.post("/api/storyboard/beats", json={"scope": "new", "text": "she waves"}).json()["beats"][0]["id"]
    response = client.post("/api/seed/start-image", files=mp(mode="generate", text="A red barn in snow.", attempt="0",
                                                              beat=beat, **{"for": "opening-keyframe"}))  # fmt: skip
    assert response.status_code == 202, response.text
    _wait(rig.runtime.start_images)
    view = client.get("/api/seed/start-image").json()
    kept = view["last"]["kept"]
    assert view["result"] is None and kept["source"] == "generate"
    board = client.get("/api/storyboard", params={"scope": "new"}).json()
    assert [p["id"] for p in board["beats"][0]["pictures"]] == [kept["id"]] and board["beats"][0]["keyframe"] is None
    assert client.get("/api/keyframes/place", params={"scope": "new"}).json()["result"] is None  # not the bar's
    for wrong in ({"beat": "../x", "for": "opening-keyframe"}, {"beat": beat}):
        refused = client.post("/api/seed/start-image", files=mp(mode="generate", text="x", attempt="0", **wrong))
        assert refused.status_code == 422 and "beat" in refused.json()["detail"], refused.text

def test_generate_over_the_api_and_the_refusals(start_client) -> None:
    client, rig = start_client
    result = _made(client, rig, mode="generate", text="A red barn in snow.", attempt="2")
    assert result["seed"] == start_jobs.seed_for("generate", 2) and result["text"] == "A red barn in snow."
    response = client.post("/api/seed", files=mp(start_picture=result["id"]))
    assert response.status_code == 202
    rig.wait_published(response.json()["revision"])
    scene = next(s for s in client.get("/api/scenes").json()["scenes"] if s["epoch"] == response.json()["epoch"])
    assert scene["start"] == {"mode": "generate", "model": "flux2-klein-4b", "seed": result["seed"],
                              "prompt": "A red barn in snow.", "text": "A red barn in snow.", "box": None, "exact": False}
    for form, status, words in (({"mode": "fill"}, 422, "fit or generate"), ({"mode": "fit"}, 422, "needs an 'image'"),
                                ({"mode": "generate", "text": "x", "attempt": "-1"}, 422, "whole number"),
                                ({"mode": "generate", "text": " "}, 409, "in words"),
                                ({"mode": "generate", "text": "x", "cast": "nope"}, 422, "'cast'")):  # fmt: skip
        refused = client.post("/api/seed/start-image", files=mp(**form))
        assert refused.status_code == status and words in refused.json()["detail"], refused.text
    both = client.post("/api/seed", files=mp(b"x", start_image="start_0000000000000000"))
    assert both.status_code == 422 and "not both" in both.json()["detail"]
    assert client.post("/api/seed", files=mp(start_image="../x")).status_code == 422
    assert client.post("/api/seed/start-image/cancel").status_code == 409
    assert client.get("/api/seed/start-image/start_0000000000000000/image.png").status_code == 404


def test_a_fill_scene_reads_as_fill_and_earlier_scenes_too() -> None:
    from i_am_the_director_now.server.api import start_summary

    assert start_summary(None) == {"mode": "fill"}
    assert start_summary({"reason": "faces", "box": {"x": 0}}) == {"mode": "fill"}  # a U4 record
    assert start_summary({"mode": "fit", "model": {"id": "m"}, "seed": 3, "box": {"x": 1}})["box"] == {"x": 1}
    assert start_summary({"mode": "fit", "model": {"id": "m"}})["fit_mode"] == "outpaint"  # a Fit before post-S13 F2
    assert start_summary({"mode": "fit", "model": None, "exact": True})["fit_mode"] is None  # an exact fit before F2
    assert start_summary({"mode": "fit", "fit_mode": "blurred", "model": None})["fit_mode"] == "blurred"
    assert "fit_mode" not in start_summary({"mode": "generate", "model": {"id": "m"}})


def test_a_runtime_without_the_image_jobs_offers_fill_only(tmp_path) -> None:
    rig = Rig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        view = client.get("/api/seed/start-image")
        assert view.status_code == 200
        assert [(m["id"], m["available"]) for m in view.json()["modes"]] == [("fill", True), ("fit", False),
                                                                           ("generate", False)]
        refused = client.post("/api/seed/start-image", files=mp(mode="generate", text="a lake"))
        assert refused.status_code == 409 and "not made in this runtime" in refused.json()["detail"]


def test_an_actor_with_a_full_body_photo_sends_the_face_picture(tmp_path) -> None:
    """Regression (S1's GPU run): an actor with a full-body photo among the crops failed while preparing (the full-body
    candidate's body-canvas quality was not measured)."""
    seen = []
    runner, _ = _runner(tmp_path, seen=seen, script=paints_seen)
    body = tmp_path / "cast" / "body.png"
    Image.new("RGB", (448, 768), (90, 90, 90)).save(body)
    runner.actors.photos[ACTOR].append(sources.SourcePhoto("photo_00000000000000b0", 1, geo.FULL, body,
                                                           geo.Box(0, 0, 448, 768), geo.Face(204, 60, 40, 48, 0.93)))
    runner.start(start_jobs.GENERATE, size=SIZE, text="Ada on a pier.", actors=[ACTOR])
    _wait(runner)
    assert runner.view()["last"]["state"] == "done", runner.view()["last"]["message"]
    assert seen[0].sizes == [sources.CANVAS[sources.CLOSE]]
    _, record = runner.take(runner.view()["result"]["job_id"], SIZE)
    assert [a["role"] for a in record["actors"]] == ["face"]
