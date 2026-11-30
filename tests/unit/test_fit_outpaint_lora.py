"""Post-S13 F3: Fit's outpaint with fal's green-border outpainting LoRA for FLUX.2 [klein] (Owner-approved download).

The LoRA is a system LoRA of klein whose role, ``outpaint``, comes from its file name (the system download keeps no
README) or its card's tags; it is never switched on for any use and never fused into a sheet, Generate or a hold still;
Fit's outpaint applies it itself on the green-border path (``start_jobs.FIT_GREEN``): the photo on a pure-green canvas
(at most one megapixel, so the pipeline never resizes it), the LoRA's instance prompt, the family's steps, margins
wider than ``max_margin`` grown in passes, the blend-band composite. Every model file is a tiny synthetic file; the
driver is a fake that builds each pass's canvas with the real driver code and paints the green. No GPU.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from i_am_the_director_now.imagegen import detect, driver, recipe, start_compose, start_jobs
from i_am_the_director_now.media import anchors
from i_am_the_director_now.media.fitting import fit_box
from i_am_the_director_now.models import picks
from i_am_the_director_now.models.manifest import BUNDLE_SPECS, FLUX2_KLEIN_OUTPAINT, IMAGE_SPECS, ModelLock

from .test_start_images import SIZE, Store, _photo, _settings

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

REPO = Path(__file__).resolve().parents[2]
KLEIN = "flux2-klein-4b"
GREEN = (0, 255, 0)


def installed(tmp_path: Path, *, outpaint: bool = True, readme: str | None = None,
              file: str = "flux-outpaint-lora") -> detect.ImageModels:  # fmt: skip
    """The user's machine in small: the system's klein (with the outpaint LoRA in its lora\\ folder) and his own
    klein LoRA t2gloss in the overrides."""
    models = tmp_path / "models"
    fakes.image_slot(models / "downloaded", lora=False)
    if outpaint:
        fakes.outpaint_lora(models / "downloaded" / "image" / KLEIN / "lora", file=file, readme=readme)
    fakes.klein_lora(models / "overrides" / "image" / KLEIN / "lora")
    return detect.scan_installed(models)


def lora(found: detect.ImageModels, lora_id: str) -> detect.ImageLora:
    return next(x for x in found.loras if x.id == lora_id)


# --- the LoRA: its bundle, its role, never switched ------------------------------------------------------------------


def test_the_outpaint_lora_is_a_pinned_system_bundle_of_klein_fetched_on_request() -> None:
    spec = BUNDLE_SPECS["flux2-klein-4b-outpaint"]
    assert spec is FLUX2_KLEIN_OUTPAINT and spec in IMAGE_SPECS and spec.on_request and spec.optional
    assert spec.directory == "image/flux2-klein-4b/lora/outpaint" and spec.files == ("flux-outpaint-lora.safetensors",)
    locked = ModelLock.load(REPO / "models.lock.json").bundles["flux2-klein-4b-outpaint"]
    assert locked.revision == spec.revision == "b11770ac6a3cf9325dcf81742c12b1c4e257880f"
    (f,) = locked.files
    assert (f.path, f.bytes, f.sha256, f.verification) == (
        "flux-outpaint-lora.safetensors", 76039072, "9623927f2471613e0c9d7810da3c39f0b277a448193b223ea3cee67d5750974a",
        "verified")  # fmt: skip


@pytest.mark.parametrize("file, readme", [
    ("flux-outpaint-lora", None),  # the system download: its file name
    ("green-border", "---\nlicense: apache-2.0\ntags:\n- lora\n- outpainting\n- green-screen\n---\n# x\n"),  # its card
])  # fmt: skip
def test_the_outpaint_role_comes_from_the_file_name_or_the_card(tmp_path, file, readme) -> None:
    found = installed(tmp_path, file=file, readme=readme)
    x = lora(found, "outpaint")
    assert (x.role, x.family, x.source, x.model) == (detect.OUTPAINT, "flux2-klein", "system", KLEIN)
    assert x.sha256 == fakes.OUTPAINT_LFS_SHA and x.revision == "b11770ac6a3cf9325dcf81742c12b1c4e257880f"
    assert "role outpaint" in x.evidence
    assert lora(found, "t2gloss").role == detect.OTHER_ROLE  # a LoRA of no known role stays one


def test_the_outpaint_lora_is_never_on_for_any_use_whatever_the_switches_say(tmp_path) -> None:
    found = installed(tmp_path)
    x = lora(found, "outpaint")
    every_switch = {**{detect.use_key(x, use): picks.ON for use in detect.USES}, detect.switch_key(x): picks.ON}
    for use in detect.USES:
        assert detect.default_use(x, use) == (False, detect.OUTPAINT_WHY)
        assert found.use_on({}, x, use) is False and found.use_on(every_switch, x, use) is False
    generate = found.choose(("flux2-klein",), every_switch, detect.GENERATE)
    assert "outpaint" not in [y.id for y in generate.applied]
    assert dict(generate.skipped)["outpaint"] == detect.OUTPAINT_WHY
    assert found.outpaint_loras(generate.model) == [x]


def test_no_job_but_fits_outpaint_ever_takes_it(tmp_path) -> None:
    from i_am_the_director_now.imagegen import still

    found = installed(tmp_path)
    switches = {"lora-use:flux2-klein-4b:outpaint:generate": "on", "lora-use:flux2-klein-4b:outpaint:stills": "on",
                "lora-on:flux2-klein-4b:outpaint": "on"}  # fmt: skip
    generate = start_jobs.choose_for(found, start_jobs.GENERATE, switches)[0]
    stills = still.choose_for(found, switches)[0]
    today = start_jobs.choose_for(found, start_jobs.FIT, switches, green=False)[0]
    for chosen in (generate, stills, today):
        assert "outpaint" not in [y.id for y in chosen.applied] and chosen.outpaint is None
    assert [y.id for y in generate.applied] == [y.id for y in stills.applied] == ["t2gloss"]  # the Owner's LoRA as before
    green = start_jobs.choose_for(found, start_jobs.FIT, {}, green=True)[0]
    assert green.model.id == KLEIN and [y.id for y in green.applied] == ["outpaint"]  # t2gloss: Fit's default, off
    assert dict(green.skipped)["t2gloss"].startswith("off for Fit by default")
    assert recipe.lora_record(recipe.job_loras(green)) == [
        {"id": "outpaint", "role": "outpaint", "strength": 1.1, "steps": None, "sha256": fakes.OUTPAINT_LFS_SHA,
         "revision": "b11770ac6a3cf9325dcf81742c12b1c4e257880f", "use": "fit"}]  # fmt: skip


def test_the_owners_fit_switch_still_adds_his_lora_and_a_picked_model_without_one_gives_way(tmp_path) -> None:
    installed(tmp_path)
    fakes.diffusers_folder(tmp_path / "models" / "overrides" / "image", "my-klein", fakes.FLUX_INDEX, fakes.FLUX_CONFIG)
    found = detect.scan_installed(tmp_path / "models")  # with a klein model of the user's that has no outpaint LoRA
    on = start_jobs.choose_for(found, start_jobs.FIT, {"lora-use:flux2-klein-4b:t2gloss:fit": "on",
                                                       detect.IMAGE_MODEL_PICK: KLEIN}, green=True)[0]  # fmt: skip
    assert [y.id for y in on.applied] == ["t2gloss", "outpaint"]
    mine = {detect.IMAGE_MODEL_PICK: "my-klein"}
    picked = start_jobs.choose_for(found, start_jobs.FIT, mine, green=True)
    assert picked[0].model.id == KLEIN and any("has none" in n for n in picked[1])
    assert start_jobs.choose_for(found, start_jobs.FIT, mine, green=False)[0].model.id == "my-klein"


def test_without_the_outpaint_lora_the_green_path_falls_back_to_todays(tmp_path) -> None:
    found = installed(tmp_path, outpaint=False)
    chosen = start_jobs.choose_for(found, start_jobs.FIT, {}, green=True)[0]
    assert chosen.model.id == KLEIN and chosen.outpaint is None


def test_settings_shows_the_outpaint_lora_without_switches_and_refuses_one(tmp_path) -> None:
    from i_am_the_director_now.application import models_in_use as miu

    found = installed(tmp_path)
    per_use = miu.uses_chosen(found, {}, stills=True)
    rows = {c["id"]: c for c in miu.image_lora_components(found, per_use, {})}
    row = rows["lora-on:flux2-klein-4b:outpaint"]
    assert row["uses"] == [] and row["role"] == "outpaint" and row["strength"] == 1.1 and row["switch"] is None
    assert row["state"] == ("in use" if start_jobs.FIT_GREEN else "off") and "never used by Generate" in row["notes"][0]
    ctx = type("Ctx", (), {"planned": None, "bundles": {}, "plain": None, "settings": None})()
    original = detect.installed
    detect.installed = lambda settings: found
    try:
        keys = miu.switch_keys(ctx)
        assert not any(":outpaint" in k for k in keys) and "lora-use:flux2-klein-4b:t2gloss:fit" in keys
    finally:
        detect.installed = original


# --- the canvas and the passes ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("w, h", [(768, 448), (504, 448), (672, 448), (448, 768), (1280, 704)])
def test_the_green_canvas_is_at_most_one_megapixel_in_multiples_of_16_with_the_regions_shape(w, h) -> None:
    cw, ch = start_compose.green_size(w, h)
    assert cw * ch <= start_compose.GREEN_AREA and cw % 16 == 0 and ch % 16 == 0
    assert abs(cw / ch - w / h) / (w / h) < 0.03 and cw * ch > 0.9 * start_compose.GREEN_AREA
    assert start_compose.green_size(768, 448) == (1328, 768)


@pytest.mark.parametrize("src, oneshot, stepped", [
    ((756, 1344), 0.3359, [(132, 636, 0.25), (0, 768, 0.1719)]),  # 9:16: ~34 % per side
    ((960, 1280), 0.2812, [(48, 720, 0.25), (0, 768, 0.0625)]),  # 3:4: ~28 %
    ((1024, 1024), 0.2083, [(0, 768, 0.2083)]),  # 1:1: within 25 %, one pass either way
])  # fmt: skip
def test_margins_above_the_limit_grow_in_centred_passes_of_at_most_that_much(src, oneshot, stepped) -> None:
    fit = fit_box(*src, *SIZE)
    (one,) = start_compose.outpaint_passes(fit)
    assert one.outer == (0, 0, 768, 448) and one.inner == fit.box() and round(one.margin_fraction(), 4) == oneshot
    passes = start_compose.outpaint_passes(fit, 0.25)
    assert [(p.outer[0], p.outer[2], round(p.margin_fraction(), 4)) for p in passes] == stepped
    assert passes[0].inner == fit.box() and all(b.inner == a.outer for a, b in zip(passes, passes[1:]))
    assert all(p.margin_fraction() <= 0.25 for p in passes) and passes[-1].outer == (0, 0, 768, 448)


def test_a_wide_photo_grows_top_and_bottom_and_an_exact_fit_has_no_pass() -> None:
    wide = fit_box(1600, 400, 448, 768)  # a panorama into a portrait scene: margins top and bottom
    passes = start_compose.outpaint_passes(wide, 0.25)
    assert all(p.outer[0] == 0 and p.outer[2] == 448 for p in passes) and passes[-1].outer == (0, 0, 448, 768)
    assert all(p.margin_fraction() <= 0.25 for p in passes) and len(passes) > 1
    with pytest.raises(ValueError):
        start_compose.outpaint_passes(fit_box(768, 448, *SIZE))
    with pytest.raises(ValueError):
        start_compose.outpaint_passes(fit_box(756, 1344, *SIZE), 0.5)


def test_the_green_canvas_is_pure_green_around_the_scaled_picture(tmp_path) -> None:
    src = Image.open(_photo(tmp_path / "p.png", (300, 400))).convert("RGB")
    canvas = start_compose.green_canvas(src, (200, 100), (50, 0, 125, 100))
    arr = np.asarray(canvas)
    assert (arr[:, :50] == GREEN).all() and (arr[:, 125:] == GREEN).all()
    assert arr[:, 50:125].tobytes() == src.resize((75, 100), Image.Resampling.LANCZOS).tobytes()
    with pytest.raises(ValueError):
        start_compose.green_canvas(src, (200, 100), (150, 0, 250, 100))


def test_the_driver_builds_a_views_canvas_just_before_it_renders(tmp_path) -> None:
    src = _photo(tmp_path / "p.png", (300, 400))
    view = {"kind": "fit", "images": [], "canvas": {"source": str(src), "size": [64, 32], "box": [16, 0, 40, 32],
                                                    "fill": list(GREEN), "save": str(tmp_path / "canvas-1.png")}}  # fmt: skip
    ready = driver.prepare_view(view)
    assert ready["images"] == [str(tmp_path / "canvas-1.png")] and view["images"] == []
    with Image.open(ready["images"][0]) as made:
        assert made.size == (64, 32) and made.getpixel((0, 0)) == GREEN and made.getpixel((63, 31)) == GREEN
    plain = {"kind": "x", "images": ["a.png"]}
    assert driver.prepare_view(plain) is plain


# --- the job ---------------------------------------------------------------------------------------------------------


def paints_green(proc) -> None:
    """The driver as the LoRA would end each pass: the canvas built by the real driver code, its green painted over (a
    colour that changes along the rows), the rest redrawn a little brighter; the passes in order."""
    proc.emit("phase", phase="loading", host_avail_gib=40.0)
    proc.emit("loaded", part="loras", fused_lora_weights=3, loras=[x["id"] for x in proc.job["loras"]])
    proc.emit("phase", phase="rendering", load_s=2.5)
    proc.canvases = []
    for index, view in enumerate(proc.job["views"]):
        ready = driver.prepare_view(view)
        proc.emit("view", index=index, total=len(proc.job["views"]), view_kind=view["kind"])
        for step in range(1, int(view["steps"]) + 1):
            proc.emit("step", view_kind=view["kind"], step=step, total=int(view["steps"]))
        with Image.open(ready["images"][0]) as opened:
            arr = np.asarray(opened.convert("RGB"), dtype=np.int16).copy()
        proc.canvases.append(arr.astype(np.uint8))
        green = np.all(arr == GREEN, axis=2)
        rows = np.arange(arr.shape[0])[:, None].repeat(arr.shape[1], 1)
        arr[green] = np.stack([rows[green] % 200, np.full(green.sum(), 90), np.full(green.sum(), 40)], axis=1)
        arr[~green] = np.clip(arr[~green] + 7, 0, 255)
        assert arr.shape[:2] == (view["height"], view["width"])
        Image.fromarray(arr.astype(np.uint8)).save(view["output"], format="PNG")
        proc.emit("view_done", index=index, view_kind=view["kind"], seconds=1.25, width=view["width"],
                  height=view["height"], vram_reserved_gib=20.0)  # fmt: skip
    proc.emit("done", load_s=2.5, total_s=4.0)
    proc.exit(0)


def _green_runner(tmp_path, found, *, max_margin=None, prefs=None, seen=None, green=True):
    return start_jobs.StartImageRunner(
        _settings(tmp_path), fakes.Host(), root=tmp_path / "media" / "start-images", actors=None,
        spawn=fakes.spawner(paints_green, seen=seen), scan=lambda s: found, poll_s=0.01, store=Store(prefs),
        cutout_model=lambda s: fakes.NO_CUTOUT_MODEL, fit_green=green, fit_green_max_margin=max_margin,
        fit_green_tone=None)  # fmt: skip  (F3: no tone match)


def _done(runner, timeout=10.0) -> dict:
    deadline = time.monotonic() + timeout
    while runner.running and time.monotonic() < deadline:
        threading.Event().wait(0.01)
    assert not runner.running
    return runner.view()


@pytest.mark.parametrize("src, max_margin, passes", [((756, 1344), None, 1), ((756, 1344), 0.25, 2),
                                                     ((1024, 1024), 0.25, 1)])  # fmt: skip
def test_fits_outpaint_on_the_green_path_fuses_only_the_outpaint_lora_and_blends_the_photo_back(tmp_path, src,
                                                                                            max_margin, passes) -> None:
    seen = []
    found = installed(tmp_path)
    runner = _green_runner(tmp_path, found, max_margin=max_margin, seen=seen)
    photo = _photo(tmp_path / "tall.png", src)
    runner.start(start_jobs.FIT, size=SIZE, fit_mode=start_jobs.OUTPAINT, image=photo)
    view = _done(runner)
    assert view["last"]["state"] == "done", view["last"]["message"]
    proc = seen[0]
    job = proc.job
    assert job["family"] == "flux2-klein" and job["model"]["id"] == KLEIN and job["use"] == "fit"
    assert [(x["id"], x["role"], x["strength"]) for x in job["loras"]] == [("outpaint", "outpaint", 1.1)]
    assert {x["id"] for x in job["loras_skipped"]} == {"t2gloss"} and "inpaint" not in job and job["prompts"] is None
    fit = fit_box(*src, *SIZE)
    plan = start_compose.outpaint_passes(fit, max_margin)
    assert len(job["views"]) == len(plan) == passes
    for index, (v, p) in enumerate(zip(job["views"], plan)):
        assert v["prompt"] == "Fill the green spaces according to the image" and v["steps"] == 4
        assert v["guidance"] == 1.0 and v["true_cfg"] is None and v["negative"] is None and v["seed"] == view["last"]["seed"]
        assert (v["width"], v["height"]) == p.canvas and v["canvas"]["box"] == list(p.canvas_box())
        assert v["canvas"]["fill"] == list(GREEN) and v["images"] == []
        source = str(Path(runner.root) / view["last"]["job_id"] / "source.png") if index == 0 else job["views"][index - 1]["output"]
        assert v["canvas"]["source"] == source  # pass k + 1 extends pass k's output
    assert job["views"][-1]["output"].endswith("model-fit.png")
    path, record = runner.take(view["result"]["job_id"], SIZE)
    assert record["fit_path"] == "green" and record["fit_mode"] == "outpaint" and record["prompt_files"] is None
    assert [x["id"] for x in record["loras"]] == ["outpaint"] and record["use"] == "fit"
    assert [p["outer"] for p in record["outpaint"]["passes"]] == [list(p.outer) for p in plan]
    assert record["outpaint"]["max_margin"] == max_margin and record["outpaint"]["fill"] == list(GREEN)
    canvas = plan[-1].canvas
    band = start_compose.band_px(fit, canvas, start_jobs.FIT_GREEN_BLEND_PX)
    assert band == 37 and record["blend"] == {"canvas_px": 64, "scene_px": band, "ramp": "cosine"}
    assert record["edit_size"] == list(canvas) and record["model_output_size"] == list(canvas)
    original = np.asarray(start_compose.original_pixels(anchors.decode_upload(photo), fit), dtype=np.float64)
    weights = start_compose.band_weights(fit, band)
    with Image.open(path) as made, Image.open(Path(job["views"][-1]["output"])) as raw:
        out = np.asarray(made.convert("RGB"), dtype=np.float64)
        scene = np.asarray(raw.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS), dtype=np.float64)
    box = out[fit.y:fit.y + fit.h, fit.x:fit.x + fit.w]
    assert (box[weights == 0] == original[weights == 0]).all()  # the photo's own pixels outside the band, exactly
    expected = np.clip(np.rint((1 - weights[..., None]) * original + weights[..., None] * scene[fit.y:fit.y + fit.h,
                                                                                         fit.x:fit.x + fit.w]), 0, 255)
    assert (box[weights > 0] == expected[weights > 0]).all()  # the band: the declared raised cosine
    assert (out[:, :fit.x] == scene[:, :fit.x]).all()  # the margins: the model's output unchanged
    for index in range(passes):
        assert (path.parent / f"canvas-{index + 1}.png").is_file()  # the canvases stay with the result
    first = proc.canvases[0]
    (l, t, r, b) = plan[0].canvas_box()
    assert (first[:, :l] == GREEN).all() and (first[:, r:] == GREEN).all() and not (first[:, l:r] == GREEN).all(axis=2).any()


def test_by_f3bs_rule_fits_outpaint_is_the_green_path_in_one_pass_with_the_global_tone_match(tmp_path) -> None:
    assert (start_jobs.FIT_GREEN, start_jobs.FIT_GREEN_MAX_MARGIN, start_jobs.FIT_GREEN_TONE) == (True, None, "global")
    seen = []
    runner = start_jobs.StartImageRunner(
        _settings(tmp_path), fakes.Host(), root=tmp_path / "media" / "start-images", actors=None,
        spawn=fakes.spawner(paints_green, seen=seen), scan=lambda s: installed(tmp_path), poll_s=0.01,
        store=Store(None), cutout_model=lambda s: fakes.NO_CUTOUT_MODEL)  # fmt: skip
    outpaint = {m["id"]: m for m in runner.view()["fit_modes"]}[start_jobs.OUTPAINT]
    assert outpaint["model"]["id"] == KLEIN and outpaint["green"] is True and outpaint["caveat"] == start_jobs.GREEN_CAVEAT
    # post-S13 F4 (the Owner's decision): no experimental mark on the green path, a short note instead
    assert outpaint["label"] == "Outpaint" and outpaint["caveat"] == "If the sides look wrong, try Blurred sides."
    runner.start(start_jobs.FIT, size=SIZE, fit_mode=start_jobs.OUTPAINT, image=_photo(tmp_path / "tall.png"))
    view = _done(runner)
    _, record = runner.take(view["result"]["job_id"], SIZE)
    assert record["fit_path"] == "green" and record["tone"]["mode"] == "global" and len(seen[0].job["views"]) == 1
    assert [x["id"] for x in seen[0].job["loras"]] == ["outpaint"]


def test_without_the_outpaint_lora_fits_outpaint_is_todays_path_with_its_own_caveat(tmp_path) -> None:
    seen = []
    runner = start_jobs.StartImageRunner(
        _settings(tmp_path), fakes.Host(), root=tmp_path / "media" / "start-images", actors=None,
        spawn=fakes.spawner(fakes.paints_start, seen=seen), scan=lambda s: installed(tmp_path, outpaint=False),
        poll_s=0.01, store=Store(None), cutout_model=lambda s: fakes.NO_CUTOUT_MODEL)  # fmt: skip
    outpaint = {m["id"]: m for m in runner.view()["fit_modes"]}[start_jobs.OUTPAINT]
    assert outpaint["model"]["id"] == KLEIN and outpaint["green"] is False and outpaint["caveat"] == start_jobs.FIT_CAVEAT
    assert outpaint["label"] == "Outpaint (experimental)" and "Blurred sides is the reliable option" in outpaint["caveat"]
    runner.start(start_jobs.FIT, size=SIZE, fit_mode=start_jobs.OUTPAINT, image=_photo(tmp_path / "tall.png"))
    _done(runner)
    job = seen[0].job
    assert job["model"]["id"] == KLEIN and "outpaint" not in [x["id"] for x in job["loras"]]
    assert job["views"][0]["prompt"].startswith("image 1 is a photograph")


def test_a_request_without_a_fit_mode_still_gets_blurred_sides_and_takes_no_model(tmp_path) -> None:
    seen = []
    found = installed(tmp_path)
    runner = _green_runner(tmp_path, found, seen=seen)
    runner.start(start_jobs.FIT, size=SIZE, image=_photo(tmp_path / "tall.png"))  # no fit mode: blurred sides
    view = runner.view()
    assert not seen and view["last"]["fit_mode"] == start_jobs.BLURRED == start_jobs.DEFAULT_FIT_MODE
    assert json.dumps(view["result"]).count("outpaint") == 0


# --- post-S13 F4: outpaint is Fit's default on the green path (the Owner's decision of 2026-11-25) -------------------


@pytest.mark.parametrize("stored, green, mode", [
    (None, True, "outpaint"),  # nothing chosen, the green path: outpaint
    (None, False, "blurred"),  # nothing chosen, the earlier path (or none): blurred sides
    ("blurred", True, "blurred"),  # the Owner's choice wins
    ("outpaint", False, "outpaint"),
    ("outpaint", True, "outpaint"),
    ("blurred", False, "blurred"),
    ("smear", True, "outpaint"),  # a value no build knows: the default
    ("smear", False, "blurred"),
])  # fmt: skip
def test_the_fit_mode_in_use_is_the_owners_choice_else_outpaint_only_on_the_green_path(stored, green, mode) -> None:
    assert start_jobs.default_fit_mode(green) == ("outpaint" if green else "blurred")
    assert start_jobs.effective_fit_mode(stored, green) == mode


def test_outpaint_is_fits_default_when_the_green_path_is_installed_and_a_stored_choice_wins(tmp_path) -> None:
    from .test_start_images import SavingStore

    store = SavingStore()
    runner = _green_runner(tmp_path, installed(tmp_path), green=None)
    runner._store = store
    view = runner.view()
    assert runner.fit_mode() == view["fit_mode"] == start_jobs.OUTPAINT and store.prefs == {}  # the default, not stored
    runner.set_fit_mode(start_jobs.BLURRED)  # the Owner picks blurred sides: kept
    assert runner.view()["fit_mode"] == start_jobs.BLURRED and store.prefs == {start_jobs.FIT_MODE_PREFERENCE_KEY: "blurred"}
    runner.set_fit_mode(start_jobs.OUTPAINT)
    assert runner.view()["fit_mode"] == start_jobs.OUTPAINT and store.prefs == {start_jobs.FIT_MODE_PREFERENCE_KEY: "outpaint"}


@pytest.mark.parametrize("why", ["no outpaint lora", "green path off"])
def test_without_the_green_path_blurred_sides_stay_fits_default(tmp_path, why) -> None:
    if why == "no outpaint lora":
        runner = _green_runner(tmp_path, installed(tmp_path, outpaint=False), green=None)
    else:
        runner = _green_runner(tmp_path, installed(tmp_path), green=False)
    view = runner.view()
    outpaint = {m["id"]: m for m in view["fit_modes"]}[start_jobs.OUTPAINT]
    assert outpaint["available"] and outpaint["green"] is False and outpaint["label"] == "Outpaint (experimental)"
    assert view["fit_mode"] == runner.fit_mode() == start_jobs.BLURRED
    stored = _green_runner(tmp_path / "b", installed(tmp_path / "b", outpaint=False), green=None,
                           prefs={start_jobs.FIT_MODE_PREFERENCE_KEY: "outpaint"})  # fmt: skip
    assert stored.view()["fit_mode"] == start_jobs.OUTPAINT  # an explicit choice still wins on the earlier path


def test_without_any_image_model_fits_default_is_blurred_sides(tmp_path) -> None:
    runner = _green_runner(tmp_path, detect.scan_installed(tmp_path / "nothing"), green=None)
    view = runner.view()
    assert [(m["id"], m["available"], m["green"] if "green" in m else None) for m in view["fit_modes"]] == [
        ("blurred", True, None), ("outpaint", False, False)]  # fmt: skip
    assert view["fit_mode"] == start_jobs.BLURRED


def test_the_api_refuses_a_switch_for_the_outpaint_lora(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from .test_models_in_use_api import BASE, ModelsRig, _component

    rig = ModelsRig(tmp_path)
    models = rig.site.settings.models_overrides_dir
    fakes.klein_lora(models / "image" / KLEIN / "lora")
    fakes.outpaint_lora(models / "image" / KLEIN / "lora")
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        row = _component(c.get("/api/settings/models").json()["models"], "image", "lora-on:flux2-klein-4b:outpaint")
        assert row["uses"] == [] and row["role"] == "outpaint"
        r = c.put("/api/settings/model-pick", json={"key": "lora-use:flux2-klein-4b:outpaint:fit", "choice": "off"})
        assert r.status_code == 409 and "has no switch" in r.text
        assert c.put("/api/settings/model-pick", json={"key": "lora-use:flux2-klein-4b:t2gloss:fit",
                                                       "choice": "on"}).status_code == 200  # fmt: skip
        assert rig.runtime.model_picks() == {"lora-use:flux2-klein-4b:t2gloss:fit": "on"}


# --- F3b: the model's output matched to the photo before it is restored ---------------------------------------------


def _toned(tmp_path, src=(756, 1344)):
    fit = fit_box(*src, *SIZE)
    original = start_compose.original_pixels(anchors.decode_upload(_photo(tmp_path / "p.png", src)), fit)
    orig = np.asarray(original, dtype=np.float64)
    return fit, original, orig


def test_the_global_match_undoes_a_per_channel_gain_and_offset_and_corrects_the_margins_alike(tmp_path) -> None:
    fit, original, orig = _toned(tmp_path)
    scene = np.full((448, 768, 3), 100.0)
    scene[fit.y:fit.y + fit.h, fit.x:fit.x + fit.w] = orig
    shifted = np.clip(np.rint(scene * [0.9, 0.95, 0.8] + [20, 5, 30]), 0, 255).astype(np.uint8)
    matched, info = start_compose.tone_match(Image.fromarray(shifted), original, fit, start_compose.GLOBAL)
    out = np.asarray(matched, dtype=np.float64)
    assert info["box_mean_abs_after"] < 1.0 < info["box_mean_abs_before"]
    assert np.abs(out[:, :fit.x] - 100).max() <= 2  # the margins take the same correction (back to 100)
    for (a, b), (ga, gb) in zip(info["gain_offset"], ((0.9, 20), (0.95, 5), (0.8, 30))):
        assert abs(a - 1 / ga) < 0.02 and abs(b + gb / ga) < 2.0


def test_the_low_frequency_match_removes_a_smooth_offset_and_extends_the_edges_correction_outward(tmp_path) -> None:
    fit, original, orig = _toned(tmp_path)
    ramp = np.linspace(-20, 20, 448)[:, None, None]  # a vertical tone shift (sky vs ground)
    scene = np.full((448, 768, 3), 120.0) + ramp
    scene[fit.y:fit.y + fit.h, fit.x:fit.x + fit.w] = np.clip(orig + ramp, 0, 255)
    model = np.clip(np.rint(scene), 0, 255).astype(np.uint8)
    matched, info = start_compose.tone_match(Image.fromarray(model), original, fit, start_compose.LOWFREQ)
    out = np.asarray(matched, dtype=np.float64)
    assert info["box_mean_abs_after"] < info["box_mean_abs_before"] / 2 and info["sigma_px"] == 24
    rows = out[:, : fit.x].mean(axis=1)[:, 0]  # the left margin: the ramp removed at each height, as at the edge
    assert abs(rows[50] - rows[400]) < abs(ramp[50, 0, 0] - ramp[400, 0, 0]) / 2
    assert (out[:, 0] == out[:, fit.x - 1]).all() or np.abs(out[:, 0] - out[:, fit.x - 1]).max() <= 1


def test_no_tone_match_is_f3s_composite_byte_for_byte_and_an_unknown_mode_is_refused(tmp_path) -> None:
    fit, original, _ = _toned(tmp_path)
    made = Image.fromarray(np.random.default_rng(3).integers(0, 256, (768, 1328, 3), dtype=np.uint8))
    band = start_compose.band_px(fit, made.size, 64)
    plain, info = start_compose.green_composite(made, original, fit, 64)
    assert "tone" not in info and info["band"] == band == 37
    assert plain.tobytes() == start_compose.composite(made, original, fit, band=band)[0].tobytes()
    with pytest.raises(ValueError):
        start_compose.tone_match(made.resize(SIZE), original, fit, "median")
    with pytest.raises(ValueError):
        start_jobs.StartImageRunner(_settings(tmp_path), fakes.Host(), root=tmp_path / "r", fit_green_tone="median")


@pytest.mark.parametrize("tone", [start_compose.GLOBAL, start_compose.LOWFREQ])
def test_the_green_job_matches_the_output_before_it_restores_the_photo_and_records_it(tmp_path, tone) -> None:
    seen = []
    found = installed(tmp_path)
    runner = start_jobs.StartImageRunner(
        _settings(tmp_path), fakes.Host(), root=tmp_path / "media" / "start-images", actors=None,
        spawn=fakes.spawner(paints_green, seen=seen), scan=lambda s: found, poll_s=0.01, store=Store(None),
        cutout_model=lambda s: fakes.NO_CUTOUT_MODEL, fit_green=True, fit_green_tone=tone)  # fmt: skip
    photo = _photo(tmp_path / "tall.png", (756, 1344))
    runner.start(start_jobs.FIT, size=SIZE, fit_mode=start_jobs.OUTPAINT, image=photo)
    view = _done(runner)
    path, record = runner.take(view["result"]["job_id"], SIZE)
    fit = fit_box(756, 1344, *SIZE)
    original = start_compose.original_pixels(anchors.decode_upload(photo), fit)
    with Image.open(Path(seen[0].job["views"][-1]["output"])) as raw:
        expected, info = start_compose.green_composite(raw.convert("RGB"), original, fit, 64, tone)
    with Image.open(path) as made:
        assert made.convert("RGB").tobytes() == expected.tobytes()
    assert record["tone"] == info["tone"] and record["tone"]["mode"] == tone and record["blend"]["scene_px"] == 37
