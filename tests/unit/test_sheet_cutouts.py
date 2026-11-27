"""Reference sheets from cut-out photos (post-S13 C2f): the setting, the cut-out step in the sheet job (the person on
the studio grey, the same photos and geometry), its record and display, and the fallbacks to the original photos."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.imagegen import cutouts, driver, jobs, sources

from .test_sheet_sources import _wait, cast_site, fakes  # noqa: F401  (cast_site is a fixture)

MODEL = fakes.CUTOUT_MODEL
MISSING = SimpleNamespace(path=None, reason="the background-removal model (BiRefNet) is not installed; run x",
                          sha256=None, id=None)  # fmt: skip
def _script(cut=None, gate: threading.Event | None = None):
    """The fake driver for both commands: ``cutout`` (``cut``), then ``render`` noting its pictures' pixels."""

    def script(proc) -> None:
        if proc.args[-3] == "cutout":
            if gate is not None:
                gate.wait(10)
                if proc.killed:
                    return
            (cut or fakes.cuts_out)(proc)
            return
        proc.pictures = {}
        for view in proc.job["views"]:
            for path in view["identity"]:
                with Image.open(path) as image:
                    proc.pictures[Path(path).name] = np.asarray(image.convert("RGB"))
        fakes.renders_all(proc)

    return script


def _runner(tmp, sheets, store, seen, *, model=MODEL, script=None, installed=True):
    slot = fakes.image_slot(tmp / "models", flux=False)
    settings = type("S", (), {"venv_dir": tmp / "venv", "logs_dir": tmp / "logs", "models_overrides_dir": slot.parent})()
    host = fakes.Host()
    runner = jobs.SheetRunner(settings, sheets, host, spawn=fakes.spawner(script or _script(), seen=seen), poll_s=0.01,
                              store=store, cutout_model=lambda s: model, cutout_installed=lambda s: installed)  # fmt: skip
    return runner, host


def _as_sent(sheets, actor, photo_id, canvas, tmp) -> np.ndarray:
    """The picture of the ORIGINAL photo as ``sources.prepare`` makes it (what ``original`` sends)."""
    photo = next(p for p in sheets.sources(actor) if p.photo_id == photo_id)
    dest = tmp / "expected" / f"{photo_id}-{canvas}.png"
    sources.prepare(photo, canvas, dest)
    with Image.open(dest) as image:
        return np.asarray(image.convert("RGB"))


def test_the_setting_defaults_to_the_cut_out_photos_is_stored_and_checked(cast_site) -> None:
    cast, sheets, actor, store, tmp, _ = cast_site
    runner, _host = _runner(tmp, sheets, store, [])
    view = runner.view()["sources"]
    assert view["mode"] == cutouts.CUTOUT == view["default"] and view["available"] and view["note"] is None  # C2f
    assert [m["id"] for m in view["modes"]] == ["original", "cutout"]
    assert runner.set_sources_mode("original")["mode"] == "original"
    assert store.load_preferences()[cutouts.PREFERENCE_KEY] == "original"  # a stored choice wins over the default
    again, _ = _runner(tmp, sheets, store, [], installed=False)  # the next launch reads it back
    assert again.sources_mode() == "original"
    store.save_preferences({cutouts.PREFERENCE_KEY: "cutout"})
    missing = again.view()["sources"]
    assert not missing["available"] and "asks to download it first" in missing["note"]  # W16: no silent fall-back
    assert again.models_needed() == ("birefnet",)  # the sheet's question (the image model is installed here)
    assert runner.models_needed() == ()
    with pytest.raises(jobs.SheetRejected, match="one of original, cutout"):
        runner.set_sources_mode("grey")
    store.save_preferences({cutouts.PREFERENCE_KEY: "nonsense"})
    assert runner.sources_mode() == cutouts.DEFAULT_MODE
    memory_only = jobs.SheetRunner(runner.settings, sheets, fakes.Host(), cutout_installed=lambda s: False)
    assert memory_only.sources_mode() == "cutout"
    assert memory_only.set_sources_mode("original")["mode"] == "original" and memory_only.sources_mode() == "original"


def test_original_sends_the_photos_as_they_are_and_records_it(cast_site) -> None:
    cast, sheets, actor, store, tmp, (small, big, body) = cast_site
    seen = []
    runner, host = _runner(tmp, sheets, store, seen)
    runner.set_sources_mode("original")
    runner.start(actor)
    _wait(runner)
    last = runner.view()["last"][actor]
    assert last["state"] == "done" and "original photos were used" not in last["message"]
    assert [p.args[-3] for p in seen] == ["render"] and host.calls == ["pause", "stop", "restart", "resume"]
    assert seen[0].job["sources_setting"] == "original"
    record = sheets.rows.view(actor, "front")["record"]
    assert (record["sources_setting"], record["sources_mode"], record["sources_reason"]) == ("original", "original", None)
    assert sheets.actor_view(actor)["views"][1]["sources_mode"] == "original"
    face = seen[0].pictures[f"src-{big}-close.png"]
    assert np.array_equal(face, _as_sent(sheets, actor, big, "close", tmp))
    assert np.all(face == (90, 100, 110), axis=2).any()  # the photo's own background (photo_with_face)


def test_cutout_cuts_each_chosen_photo_once_and_sends_the_same_pictures_on_grey(cast_site) -> None:
    cast, sheets, actor, store, tmp, (small, big, body) = cast_site
    plain = []
    runner, _ = _runner(tmp, sheets, store, plain)
    runner.set_sources_mode("original")
    runner.start(actor)
    _wait(runner)
    original = sheets.rows.view(actor, "front")["record"]["sources"]
    seen = []
    runner, host = _runner(tmp, sheets, store, seen)
    runner.set_sources_mode("cutout")
    runner.start(actor)
    _wait(runner)
    last = runner.view()["last"][actor]
    assert last["state"] == "done" and "original photos were used" not in last["message"], last["message"]
    assert [p.args[-3] for p in seen] == ["cutout", "render"] and host.calls == ["pause", "stop", "restart", "resume"]
    request = seen[0].job
    assert request["mode"] == "cutout" and request["model"] == str(MODEL.path) and request["model_sha256"] == MODEL.sha256
    assert [i["photo_id"] for i in request["items"]] == [big, body]  # the chosen photos, each once
    assert all(i["color"] == list(sources.BACKGROUND) for i in request["items"])
    by_id = {p.photo_id: p for p in sheets.sources(actor)}
    for item in request["items"]:  # the step gets each subject box at the photo's own resolution
        photo = by_id[item["photo_id"]]
        assert seen[0].args[-2].endswith(cutouts.REQUEST_FILE)
        assert Path(item["dest"]).parent.name == cutouts.CUT_DIR
        with Image.open(photo.photo) as opened:
            left, top, right, bottom = cutouts.region(photo, opened.size)
        assert (photo.box.w, photo.box.h) == (right - left, bottom - top)
    render = seen[1]
    assert set(render.pictures) == set(plain[0].pictures)
    for name, cut in render.pictures.items():
        before = plain[0].pictures[name]
        assert cut.shape == before.shape  # the same canvas ...
        differs = np.any(cut != before, axis=2)
        assert differs.any(), name  # ... with the background around the person replaced ...
        grey = np.all(cut == np.array(sources.BACKGROUND), axis=2)
        assert grey[differs].mean() > 0.95, name  # ... by the studio grey (resampling blends the band's edges)
    face = render.pictures[f"src-{big}-close.png"]
    before = plain[0].pictures[f"src-{big}-close.png"]
    assert np.all(face == (90, 100, 110), axis=2).sum() < np.all(before == (90, 100, 110), axis=2).sum()
    record = sheets.rows.view(actor, "front")["record"]
    assert (record["sources_setting"], record["sources_mode"], record["sources_reason"]) == ("cutout", "cutout", None)
    assert record["cutout_model"] == MODEL.id and record["cutout_s"] is not None
    assert [(s["photo_id"], s["scale"], s["face_px"]) for s in record["sources"]] == \
        [(s["photo_id"], s["scale"], s["face_px"]) for s in original]  # the same photos, scaled the same way  # fmt: skip
    assert sheets.actor_view(actor)["views"][1]["sources_mode"] == "cutout"
    assert last["sources"] == {"asked": "cutout", "used": "cutout", "reason": None}
    assert last["cut_done"] == 2 and last["cut_total"] == 2


def test_without_the_model_no_sheet_is_made_from_the_original_photos(cast_site) -> None:
    """W16 (the Owner: "if they say no, no training will happen", the same rule for sheets): the cut-out setting without
    BiRefNet never falls back to the original photos; the start asks for the model, and a job that runs without it
    fails plainly with nothing rendered and no view stored."""
    cast, sheets, actor, store, tmp, (small, big, body) = cast_site
    seen = []
    runner, host = _runner(tmp, sheets, store, seen, model=MISSING)
    runner.set_sources_mode("cutout")
    runner.start(actor, ["face"])
    _wait(runner)
    last = runner.view()["last"][actor]
    assert seen == []  # nothing rendered
    assert last["state"] == "failed" and jobs.NO_CUTOUT in last["message"] and MISSING.reason in last["message"]
    assert sheets.rows.view(actor, "face") is None


def test_a_failed_cut_out_step_falls_back_to_the_original_photos(cast_site) -> None:
    cast, sheets, actor, store, tmp, (small, big, body) = cast_site

    def broken(proc) -> None:
        item = proc.job["items"][0]
        Image.new("RGB", (8, 8), (1, 2, 3)).save(item["dest"])  # half written, then the process dies
        proc.exit(1)

    seen = []
    runner, host = _runner(tmp, sheets, store, seen, script=_script(cut=broken))
    runner.set_sources_mode("cutout")
    runner.start(actor, ["face"])
    _wait(runner)
    last = runner.view()["last"][actor]
    assert [p.args[-3] for p in seen] == ["cutout", "render"] and last["state"] == "done"
    assert "The original photos were used: the cut-out step failed: the cut-out step stopped (exit" in last["message"]
    assert np.array_equal(seen[1].pictures[f"src-{big}-close.png"], _as_sent(sheets, actor, big, "close", tmp))
    record = sheets.rows.view(actor, "face")["record"]
    assert record["sources_mode"] == "original" and record["sources_reason"].startswith("the cut-out step failed")

    def wrong_size(proc) -> None:  # a cut-out that does not fit its box is not used either
        for item in proc.job["items"]:
            Image.new("RGB", (8, 8), (1, 2, 3)).save(item["dest"])
        proc.exit(0)

    seen = []
    runner, host = _runner(tmp, sheets, store, seen, script=_script(cut=wrong_size))
    runner.start(actor, ["face"])
    _wait(runner)
    assert "not the box's" in runner.view()["last"][actor]["message"]
    assert np.array_equal(seen[1].pictures[f"src-{big}-close.png"], _as_sent(sheets, actor, big, "close", tmp))


def test_cancelling_during_the_cut_out_step_ends_the_job_and_resumes_rendering(cast_site) -> None:
    cast, sheets, actor, store, tmp, _ = cast_site
    gate = threading.Event()
    seen = []
    runner, host = _runner(tmp, sheets, store, seen, script=_script(gate=gate))
    runner.set_sources_mode("cutout")
    runner.start(actor)
    deadline = threading.Event()
    for _ in range(1000):
        running = runner.view()["running"]
        if running is not None and running["state"] == "cutting" and seen:
            break
        deadline.wait(0.01)
    running = runner.view()["running"]
    assert running["state"] == "cutting" and running["label"] == "Cutting out the photos"
    assert running["rendering_paused"] and running["cut_total"] == 2 and running["cut_done"] == 0
    runner.cancel()
    _wait(runner)
    assert runner.view()["last"][actor]["state"] == "cancelled" and seen[0].killed
    assert [p.args[-3] for p in seen] == ["cutout"] and host.calls == ["pause", "stop", "restart", "resume"]


def test_cut_photo_keeps_the_photo_size_and_the_box_place(tmp_path) -> None:
    path = tmp_path / "p.png"
    Image.new("RGB", (100, 80), (10, 20, 30)).save(path)
    photo = sources.SourcePhoto("photo_0000000000000001", 0, geo.FACE, path, geo.Box(60, -10, 60, 50), None)
    assert cutouts.region(photo, (100, 80)) == (60, 0, 100, 40)  # clamped to the photo
    items = cutouts.write_inputs(tmp_path / "cut", [photo])
    with Image.open(items[0]["src"]) as box:
        assert box.size == (40, 40)
    Image.new("RGB", (40, 40), (200, 0, 0)).save(items[0]["dest"])
    out = cutouts.cut_photo(photo, Path(items[0]["dest"]))
    assert out.size == (100, 80)
    assert out.getpixel((70, 10)) == (200, 0, 0) and out.getpixel((10, 10)) == sources.BACKGROUND
    assert out.getpixel((70, 60)) == sources.BACKGROUND  # below the box
    Image.new("RGB", (39, 40)).save(items[0]["dest"])
    with pytest.raises(ValueError, match="not the box's 40x40"):
        cutouts.cut_photo(photo, Path(items[0]["dest"]))
    outside = sources.SourcePhoto("photo_0000000000000002", 0, geo.FACE, path, geo.Box(120, 0, 10, 10), None)
    with pytest.raises(ValueError, match="outside the photo"):
        cutouts.region(outside, (100, 80))
    assert cutouts.normalized_mode("cutout") == "cutout" and cutouts.normalized_mode(None) == cutouts.DEFAULT_MODE


def test_the_driver_runs_the_cut_out_command(tmp_path, monkeypatch) -> None:
    called = []
    monkeypatch.setattr(cutouts, "run", lambda request, events: called.append((request, events.path)))
    request, events = tmp_path / "cutouts.json", tmp_path / "events.jsonl"
    assert driver.main(["driver", "cutout", str(request), str(events)]) == 0
    assert called == [(request, events)]
    assert driver.main(["driver", "cutout", str(request)]) == 2
