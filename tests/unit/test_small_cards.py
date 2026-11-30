"""The image model on smaller graphics cards (post-S13 W51, ADR 0026): loaded whole where it fits, offloaded where only
that fits (W54: its layers brought to the GPU one at a time, slower, the same picture), refused where even that does not
fit; the host RAM an offloaded load holds; residency and the GPU hand-off; Generate and Fit; the plain texts.

No GPU and no image model: the driver's CUDA calls are faked, the image-model child is the scripted fake of
``test_end_hold``, the runtime the fakes of ``test_scene_runtime``."""

from __future__ import annotations

import io
import json
import math
import threading
import time
from pathlib import Path

import pytest

from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.imagegen import start_jobs

from .test_end_hold import Device, DeviceRenderer, HoldRig, KleinRig, _ok, _until_render
from .test_image_overlay import real_matplotlib  # noqa: F401 - the fixture
from .test_keyframes import KeyframeRig, _scene
from .test_scene_runtime import GPU, SEED, TIMEOUT
from .test_start_images import SIZE, _photo, _runner, _wait, paints

OFF = stills.OFFLOAD
WHOLE_NEED = stills.KLEIN_LOAD_PEAK_GIB + stills.HEADROOM_GIB  # 22.2 GiB free
OFFLOAD_NEED = stills.KLEIN_OFFLOAD_PEAK_GIB + stills.HEADROOM_GIB  # 11.9 GiB free


# --- the rule ------------------------------------------------------------------------------------------------------


def test_the_offload_figures_are_the_measured_ones() -> None:
    """W54 (RTX 5090, nothing else on it, the official files, a 1344x784 edit; Fit and Generate traced under a 12 GiB
    cap): layer by layer torch reserved at most 3.01 GiB, plus the child's CUDA context (W51 run m1: the card's use rose
    by 10.36 GiB where torch reserved 9.74); available host RAM fell by at most 17.12 GiB (W51; W54 16.98)."""
    assert stills.KLEIN_OFFLOAD_PEAK_GIB == math.ceil((3.01 + (10.36 - 9.74)) * 10) / 10 == 3.7
    assert stills.KLEIN_OFFLOAD_HOST_GIB == math.ceil((17.117 + 0.7) * 10) / 10 == 17.9
    assert stills.KLEIN_LOAD_PEAK_GIB == 20.7 and stills.HEADROOM_GIB == 1.5  # the whole load's, unchanged
    assert stills.offload_host_need_gib([]) == stills.HOST_FLOOR_GIB + stills.KLEIN_OFFLOAD_HOST_GIB == 23.9


@pytest.mark.parametrize("free, total, mode", [
    (30.26, 31.82, stills.WHOLE),  # the 32 GB card beside the idle worker (measured): whole, as before
    (15.0, 31.84, None),  # whole only without the worker: no fit, the W18 rule stops the worker ...
    (30.0, 31.84, stills.WHOLE),  # ... then whole alone, as before
    (22.0, 24.0, None),  # a 24 GiB card busy: large enough for it whole, so never offloaded (W18, then whole)
    (14.45, 16.0, OFF),  # a 16 GiB card beside the worker: offloaded (measured 14.45 GiB free)
    (4.5, 16.0, None),  # ... too little free now (other programs use the card): no fit
    (10.45, 12.0, OFF),  # a 12 GiB card (measured): offloaded (W54, layer by layer; W51's whole parts needed 11.9)
    (6.45, 8.0, OFF),  # an 8 GiB card: offloaded too
    (3.0, 4.0, None),  # a 4 GiB card: too small even offloaded
])  # fmt: skip
def test_klein_loads_whole_where_it_fits_else_offloaded_on_a_small_card(free, total, mode) -> None:
    assert stills.device_mode(free, total) == mode
    assert stills.small_card(total) is (total < WHOLE_NEED)
    assert stills.card_too_small(total) is (total < OFFLOAD_NEED)


def test_generate_and_fit_hold_the_gpu_so_they_load_whole_else_offloaded() -> None:
    assert stills.device_mode(30.0, 31.84, exclusive=True) == stills.WHOLE
    assert stills.device_mode(20.0, 31.84, exclusive=True) == OFF  # a busy large card too: never refused here
    assert stills.device_mode(14.45, 16.0, exclusive=True) == OFF
    assert stills.device_mode(6.45, 8.0, exclusive=True) == OFF  # tried; running out says so in plain words


# --- the driver's fit check ----------------------------------------------------------------------------------------


GIB = 2**30


def _serve(tmp_path, monkeypatch, cap: float | None, host: float | None) -> tuple[dict, list]:  # noqa: ANN001
    import torch

    from i_am_the_director_now.imagegen import driver

    built: list = []

    class Runner:
        fused = 0

        def __init__(self, job, events, *, offload: bool = False) -> None:  # noqa: ANN001
            built.append(OFF if offload else stills.WHOLE)

    monkeypatch.setattr(driver, "Flux2Klein", Runner)
    monkeypatch.setattr(driver, "memory", lambda: {} if host is None else {"host_avail_gib": host})
    monkeypatch.setattr(driver, "_render_views", lambda runner, job, events: {"end_still": 1.0})
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(29.94 * GIB), int(31.84 * GIB)))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    fit = {"headroom_gib": 1.5, "load_peak_gib": 20.7, **({} if cap is None else {"vram_cap_gib": cap})}
    path = tmp_path / "job.json"
    path.write_text(json.dumps({"family": "flux2-klein", "loras": [], "views": [], "fit": fit}), encoding="utf-8")
    out = io.StringIO()
    driver.serve(iter([str(path)]), out)
    return json.loads(out.getvalue().splitlines()[0][len(driver.RESULT_MARK):]), built


def test_the_child_loads_offloaded_only_when_the_host_ram_floor_survives_klein_s_weights(tmp_path, monkeypatch) -> None:
    """RAM-limited: an offloaded load holds klein's weights in host RAM, so the fit check needs the floor plus the
    measured fall available (beside the resident worker and the director the cap-16 run had 18.86 GiB: no fit, the
    computer's memory named; with the worker stopped 48 GiB: offloaded)."""
    short, built = _serve(tmp_path, monkeypatch, 16.0, 18.86)
    assert short["no_fit"] is True and short["mode"] == OFF and built == []
    assert short["host_short"] == {"avail_gib": 18.86, "need_gib": 23.9}
    roomy, built = _serve(tmp_path, monkeypatch, 16.0, 48.8)
    assert roomy["ok"] and roomy["mode"] == OFF and "host_short" not in roomy and built == [OFF]
    whole, built = _serve(tmp_path, monkeypatch, None, 18.86)  # whole: its RAM need is the app's check, as before
    assert whole["ok"] and "mode" not in whole and built == [stills.WHOLE]
    # W51b, both short (a 6 GiB card, 4.1 GiB free; RAM as beside the worker): the card's memory decides, no host_short,
    # so the app refuses without stopping the worker
    both, built = _serve(tmp_path, monkeypatch, 6.0, 18.86)
    assert both["no_fit"] is True and "host_short" not in both and "mode" not in both and built == []


# --- the app's image-model client ----------------------------------------------------------------------------------


def _offloaded(total: float = 16.0, free: float = 14.45) -> dict:
    return {**_ok(14.22), "free_gib_before": free, "total_gib": total, "mode": OFF,
            "idle": {"allocated_gib": 0.03, "reserved_gib": 0.03, "free_gib": 14.22}}  # fmt: skip


def test_an_offloaded_klein_is_resident_with_its_weights_in_host_ram(tmp_path) -> None:
    rig = KleinRig(tmp_path)
    rig.results.put(_offloaded())
    made = rig.maker.make(rig.job(1), keep_resident=True)
    assert made.residency == stills.RESIDENT and made.figures["mode"] == OFF
    assert rig.maker.resident() and rig.maker.offloaded() and rig.maker.view()["offloaded"] is True
    assert rig.children[0].jobs[0]["fit"] == {"headroom_gib": 1.5, "load_peak_gib": 20.7}  # the request as before
    rig.results.put({**_ok(14.22), "load_s": 0.0})  # a Redo on the resident child: no new process
    assert rig.maker.make(rig.job(2), keep_resident=True).figures["was_resident"] and rig.maker.offloaded()
    assert len(rig.children) == 1
    rig.maker.release("the test")
    assert not rig.maker.resident() and not rig.maker.offloaded() and rig.maker.view()["offloaded"] is False
    rig.results.put(_ok(13.3))  # whole on a large card: not offloaded
    rig.maker.make(rig.job(3), keep_resident=True)
    assert rig.maker.resident() and not rig.maker.offloaded()


def test_a_short_host_ram_is_refused_in_plain_words_for_the_w18_rule(tmp_path) -> None:
    rig = KleinRig(tmp_path)
    rig.results.put({"ok": False, "no_fit": True, "free_gib_before": 14.45, "total_gib": 16.0, "mode": OFF,
                     "host_short": {"avail_gib": 18.86, "need_gib": 24.6}})  # fmt: skip
    with pytest.raises(stills.StillUnavailable) as short:
        rig.maker.make(rig.job(), keep_resident=True)
    assert short.value.code == stills.MEMORY and not rig.children[0].alive
    assert short.value.worker_stop_helps is True  # W51b: the worker's stop frees its RAM
    assert str(short.value) == ("the computer has 19 GB of memory available, and loading the image model needs 25 GB; "
                                "close other programs, then try again")  # fmt: skip


@pytest.mark.parametrize("result, code, helps", [
    ({"ok": False, "no_fit": True, "free_gib_before": 4.5, "total_gib": 16.0}, "memory", False),
    ({"ok": False, "no_fit": True, "free_gib_before": 4.5, "total_gib": 12.0}, "memory", False),
    ({"ok": False, "no_fit": True, "free_gib_before": 3.0, "total_gib": 4.0}, "card_too_small", True),
    ({"ok": False, "no_fit": True, "free_gib_before": 15.0, "total_gib": 31.84}, "memory", True),  # a large card: W18
])  # fmt: skip
def test_only_a_refusal_a_worker_stop_can_fix_asks_for_it(tmp_path, result, code, helps) -> None:
    """W51b: on a small card the card's memory short now is final for this try (the idle worker holds about 0 VRAM);
    on a large card the W18 stop still makes room for klein whole, as before."""
    rig = KleinRig(tmp_path)
    rig.results.put(result)
    with pytest.raises(stills.StillUnavailable) as refused:
        rig.maker.make(rig.job(), keep_resident=True)
    assert refused.value.code == code and (code != stills.MEMORY or refused.value.worker_stop_helps is helps)


def test_the_card_s_size_says_whether_pictures_take_longer(tmp_path) -> None:
    rig = KleinRig(tmp_path)
    rig.card = 16.0
    assert rig.maker.small_card() is True
    rig = KleinRig(tmp_path)
    rig.card = 31.84
    assert rig.maker.small_card() is False
    rig = KleinRig(tmp_path)  # unreadable: nothing said, until a child reads the card itself
    assert rig.maker.small_card() is False
    rig.results.put(_offloaded(total=12.0, free=10.45) | {"ok": False, "no_fit": True})
    with pytest.raises(stills.StillUnavailable):
        rig.maker.make(rig.job(), keep_resident=True)
    assert rig.maker.small_card() is True


# --- the keyframe edit beside the video worker (the W18 rule) ------------------------------------------------------


OFFLOADED = _offloaded()
SHORT_RAM = {"ok": False, "no_fit": True, "free_gib_before": 14.45, "total_gib": 16.0, "mode": OFF,
             "host_short": {"avail_gib": 18.86, "need_gib": 24.6}}  # fmt: skip
CROWDED_SMALL = {"ok": False, "no_fit": True, "free_gib_before": 4.5, "total_gib": 16.0}
BUSY_12 = {"ok": False, "no_fit": True, "free_gib_before": 4.5, "total_gib": 12.0}
TOO_SMALL = {"ok": False, "no_fit": True, "free_gib_before": 3.0, "total_gib": 4.0}
WHOLE_BESIDE = {"ok": True, "load_s": 19.0, "seconds": 1.7, "free_gib_before": 30.26, "total_gib": 31.82,
                "idle": {"allocated_gib": 14.95, "reserved_gib": 14.96, "free_gib": 15.11}}  # fmt: skip
CROWDED = {"ok": False, "no_fit": True, "free_gib_before": 15.0, "total_gib": 31.84}


@pytest.mark.parametrize("card, results, stops, state, code", [
    (31.84, [WHOLE_BESIDE], 0, "done", None),  # whole beside the worker (unchanged)
    (31.84, [CROWDED, WHOLE_BESIDE], 1, "done", None),  # whole alone after the W18 stop (unchanged)
    (16.0, [OFFLOADED], 0, "done", None),  # offloaded beside the worker: it keeps serving
    (16.0, [SHORT_RAM, OFFLOADED], 1, "done", None),  # offloaded, the host RAM short beside it: the worker goes first
    # W51b: on a small card the card's memory short now is refused without stopping the worker (it holds about 0 VRAM
    # idle, so its stop cannot make room); the page says to close other programs that use the graphics card
    (16.0, [CROWDED_SMALL], 0, "failed", stills.MEMORY),  # VRAM short (with or without the host RAM short too)
    (12.0, [BUSY_12], 0, "failed", stills.MEMORY),  # the card holds it, other programs' use now does not
    (4.0, [TOO_SMALL], 0, "failed", stills.CARD_TOO_SMALL),  # too small even offloaded: the worker keeps serving
])  # fmt: skip
def test_an_edit_runs_whole_or_offloaded_beside_the_worker_or_after_it_stops(tmp_path, card, results, stops, state,
                                                                            code) -> None:  # fmt: skip
    (tmp_path / "klein").mkdir()
    klein = KleinRig(tmp_path / "klein")
    klein.card = card
    rig = KeyframeRig(tmp_path / "rig", stills_=klein.maker)
    rig.start()
    try:
        rt = rig.runtime
        _scene(rig)
        stopped: list[bool] = []
        rig.renderer.serving = lambda: "ltx@x"  # a worker runs
        rig.renderer.stop = lambda: stopped.append(True)
        for result in results:
            klein.results.put(result)
        job = rt.start_keyframe_edit("last", "she stands up")
        done = rt.wait_keyframe_job(job["id"], TIMEOUT)
        assert done["state"] == state and len(stopped) == stops and done["error_code"] == code, done
        assert sum(len(c.jobs) for c in klein.children) == len(results)
        assert done["slow"] is (card < WHOLE_NEED)  # the page says a small card takes longer
        if state == "done":
            assert klein.maker.offloaded() is (results[-1].get("mode") == OFF)
        elif code == stills.MEMORY:
            assert done["error"] == stills.vram_busy_text(results[-1]["free_gib_before"], card)
            assert done["error"].endswith("close other programs that use the graphics card, then try again")
    finally:
        rt.close()
    assert rt.faults == []


SHORT_A_LOT = {**SHORT_RAM, "host_short": {"avail_gib": 10.0, "need_gib": 24.6}}  # 14.6 GiB short: more than the parts


@pytest.mark.parametrize("results, retention, releases, stops", [
    ([SHORT_RAM, OFFLOADED], "full", 1, 0),  # W57: 5.74 GiB short, the parts give back 8.49: released, not stopped
    ([SHORT_RAM, SHORT_RAM, OFFLOADED], "full", 1, 1),  # still short after the release: the worker stops as before
    ([SHORT_A_LOT, OFFLOADED], "full", 0, 1),  # more than the parts give back: stopped at once
    ([SHORT_RAM, OFFLOADED], "lean", 0, 1),  # a lean worker has nothing more to give
])  # fmt: skip
def test_a_full_worker_releases_its_parts_for_the_image_model_instead_of_stopping(tmp_path, results, retention,
                                                                                   releases, stops) -> None:  # fmt: skip
    """W57 (ADR 0028): host RAM short for the image model by no more than the worker's optional parts: the worker
    releases them and keeps serving (the next segment needs no cold reload); the edit's draft records what happened."""
    (tmp_path / "klein").mkdir()
    klein = KleinRig(tmp_path / "klein")
    klein.card = 16.0
    rig = KeyframeRig(tmp_path / "rig", stills_=klein.maker)
    rig.start()
    try:
        rt = rig.runtime
        _scene(rig)
        calls: list[str] = []
        kept = {"retention": retention}

        def use_retention(wanted: str) -> dict | None:
            calls.append(f"use_retention {wanted}")
            if wanted == "lean" and kept["retention"] == "full":
                kept["retention"] = "lean"
                return {"freed_gib": 8.49, "retained_gib": 18.11, "ms": 1000.0}
            return None

        rig.renderer.serving = lambda: "ltx@x"  # a worker runs (it rendered: no generation to tell otherwise)
        rig.renderer.retention = lambda: kept["retention"]
        rig.renderer.use_retention = use_retention
        rig.renderer.stop = lambda: calls.append("stop")
        for result in results:
            klein.results.put(result)
        job = rt.start_keyframe_edit("last", "she stands up")
        done = rt.wait_keyframe_job(job["id"], TIMEOUT)
        assert done["state"] == "done", done
        assert calls.count("use_retention lean") == releases and calls.count("stop") == stops, calls
        worker = done["result"]["made"]["video_worker"]
        if releases:
            assert worker["released"]["short_gib"] == 5.74 and worker["released"]["freed_gib"] == 8.49
        assert worker.get("stopped", False) is bool(stops)
    finally:
        rt.close()
    assert rt.faults == []


# --- residency at the GPU hand-off ---------------------------------------------------------------------------------


class OffloadDevice(Device):
    """The fake card with klein offloaded: its child holds only its CUDA context on the GPU."""

    def get_nowait(self) -> dict:
        self.log.append(("still", self.renderer.running))
        return {**_ok(round(self.TOTAL - self.DESKTOP - self.klein_gib, 2)), "mode": OFF}


def _held_opening_offloaded(tmp_path: Path, worker_running: bool):  # noqa: ANN202
    log: list = []
    (tmp_path / "klein").mkdir()
    klein = KleinRig(tmp_path / "klein")
    renderer = DeviceRenderer(log)
    if worker_running:
        renderer.running = GPU
    device = OffloadDevice(renderer, 0.7, log)
    device.maker = klein.maker
    klein.results = device
    release = klein.maker.release
    klein.maker.release = lambda reason: (klein.maker.resident() and log.append(("klein-released", reason)),
                                          release(reason))[1]  # fmt: skip
    rig = HoldRig(tmp_path / "rig")
    rig.renderer = renderer
    rig.stills = klein.maker
    rt = rig.start()
    rt.device_free_gib = device.free_gib
    try:
        job = rt.start_keyframe_edit("start", "she stands up", opening=True, size=SIZE, image=rig.image)
        made = rt.wait_keyframe_job(job["id"], TIMEOUT)
        assert made["state"] == "done", made
        opening = rig.published(rt.submit_seed(rig.image, SEED, size=SIZE, keyframe=made["result"]["id"]))
        resident = klein.maker.resident()
    finally:
        rt.close()
    return log, opening.recipe, resident


def test_an_offloaded_klein_goes_before_a_worker_starts_its_ram_is_the_worker_s(tmp_path) -> None:
    """The device has room for the worker and its render beside the offloaded klein (0.7 GiB on the card), but its
    weights are in host RAM, which the worker's start needs: it is released first."""
    log, recipe_rec, resident = _held_opening_offloaded(tmp_path, worker_running=False)
    assert _until_render(log) == ["still", "klein-released", "render-worker-start", "render"]
    room = recipe_rec["gpu_room"]
    assert room["klein"] == "released" and room["klein_offloaded"] is True and room["worker_running"] is False
    assert room["free_gib"] >= room["need_gib"] and not resident
    assert "video model's start" in next(e[1] for e in log if e[0] == "klein-released")


def test_an_offloaded_klein_stays_beside_a_running_worker_when_the_render_has_room(tmp_path) -> None:
    log, recipe_rec, resident = _held_opening_offloaded(tmp_path, worker_running=True)
    assert _until_render(log) == ["still", "render"]
    room = recipe_rec["gpu_room"]
    assert room["klein"] == "kept" and room["klein_offloaded"] is True and room["worker_running"] is True and resident


def test_a_whole_klein_s_room_record_is_as_before(tmp_path) -> None:
    from .test_end_hold import _held_opening

    _, recipe_rec, _ = _held_opening(tmp_path, SIZE, klein_gib=12.0)
    assert set(recipe_rec["gpu_room"]) == {"what", "free_gib", "need_gib", "worker_running", "klein"}


# --- Generate and Fit ----------------------------------------------------------------------------------------------


def _offloaded_render(total: float):  # noqa: ANN202
    gate = threading.Event()

    def script(proc) -> None:  # noqa: ANN001
        proc.emit("phase", phase="loading", vram_total_gib=total, vram_cap_gib=total - 2.0, mode=OFF,
                  free_gib_before=total - 1.55, host_avail_gib=40.0)  # fmt: skip
        proc.emit("phase", phase="rendering", load_s=19.4)
        gate.wait(10)
        if proc.killed:
            return
        paints_rest(proc)

    return script, gate


def _rendering(runner) -> dict:  # noqa: ANN001
    """The running job's view once it renders (the job's own state, read until a deadline, as ``_wait`` does)."""
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        running = runner.view()["running"]
        if running and running["state"] == "rendering":
            return running
        threading.Event().wait(0.01)
    raise AssertionError("the job never rendered")


def paints_rest(proc) -> None:  # noqa: ANN001
    """:func:`paints` after the loading and rendering phases were sent."""
    sent = []
    real = proc.emit
    proc.emit = lambda kind, **data: sent.append(kind) if kind == "phase" else real(kind, **data)
    paints(proc)


@pytest.mark.parametrize("total, label", [(16.0, start_jobs.SLOW_LABELS["small"]),
                                          (31.84, start_jobs.SLOW_LABELS["busy"])])  # fmt: skip
def test_an_offloaded_picture_says_it_takes_longer_while_it_is_made(tmp_path, total, label) -> None:
    script, gate = _offloaded_render(total)
    runner, _ = _runner(tmp_path, script=script)
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    try:
        assert _rendering(runner)["label"] == label
    finally:
        gate.set()
    _wait(runner)
    assert runner.view()["last"]["state"] == "done" and runner.view()["last"]["label"] == "Done"


def test_a_whole_picture_keeps_its_label(tmp_path) -> None:
    gate = threading.Event()

    def script(proc) -> None:  # noqa: ANN001
        proc.emit("phase", phase="loading", vram_total_gib=31.84, vram_cap_gib=29.84, host_avail_gib=40.0)
        proc.emit("phase", phase="rendering", load_s=2.5)
        gate.wait(10)
        paints_rest(proc)

    runner, _ = _runner(tmp_path, script=script)
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    try:
        assert _rendering(runner)["label"] == "Making the picture"
    finally:
        gate.set()
    _wait(runner)


def _host_short(proc) -> None:  # noqa: ANN001
    proc.emit("host_short", avail_gib=18.86, need_gib=24.6, host_avail_gib=18.86)
    proc.exit(1)


@pytest.mark.parametrize("mode", [start_jobs.GENERATE, start_jobs.FIT])
def test_an_offloaded_render_short_of_host_ram_says_so_in_plain_words(tmp_path, mode) -> None:
    runner, host = _runner(tmp_path, script=_host_short)
    if mode == start_jobs.FIT:
        runner.start(start_jobs.FIT, size=SIZE, fit_mode=start_jobs.OUTPAINT, image=_photo(tmp_path / "tall.png"))
    else:
        runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    last = runner.view()["last"]
    assert last["state"] == "failed" and last["message"] == (
        "The computer has 19 GB of memory available, and loading the image model needs 25 GB; close other programs, "
        "then try again.")  # fmt: skip
    assert host.calls[-1] == "resume"


def test_the_measurement_cap_reaches_generate_and_fit_only_when_set(tmp_path, monkeypatch) -> None:
    seen: list = []
    monkeypatch.delenv(stills.vram_cap.VRAM_CAP_ENV, raising=False)
    runner, _ = _runner(tmp_path / "a", seen=seen)
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    assert "vram_cap_gib" not in seen[-1].job  # the job as before
    monkeypatch.setenv(stills.vram_cap.VRAM_CAP_ENV, "16")
    runner, _ = _runner(tmp_path / "b", seen=seen)
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    assert seen[-1].job["vram_cap_gib"] == 16.0


def _render(tmp_path, monkeypatch, free: float, total: float, host: float | None, cap: float | None = None):  # noqa: ANN001, ANN202
    from i_am_the_director_now.imagegen import driver
    from i_am_the_director_now.training.driver import Events

    built: list = []

    class Runner:
        def __init__(self, job, events, *, offload: bool = False) -> None:  # noqa: ANN001
            built.append(OFF if offload else stills.WHOLE)

    caps: list = []
    monkeypatch.setattr(driver, "Flux2Klein", Runner)
    monkeypatch.setattr(driver, "memory", lambda: {} if host is None else {"host_avail_gib": host})
    monkeypatch.setattr(driver, "cap_vram", lambda *a: (caps.append(a), {"vram_total_gib": total,
                                                                          "vram_cap_gib": total - 2.0})[1])
    monkeypatch.setattr(driver, "card_free", lambda c: (caps.append(("free", c)), (free, total))[1])
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"family": "flux2-klein", "views": [], "headroom_gib": 2.0,
                               **({} if cap is None else {"vram_cap_gib": cap})}), encoding="utf-8")  # fmt: skip
    events = tmp_path / "events.jsonl"
    if events.exists():
        events.unlink()
    error = None
    try:
        driver.render(job, Events(events))
    except Exception as exc:  # noqa: BLE001 - recorded
        error = exc
    kinds = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    return built, kinds, caps, error


def test_the_driver_s_render_loads_whole_when_it_fits_else_offloaded(tmp_path, monkeypatch) -> None:
    built, kinds, caps, error = _render(tmp_path, monkeypatch, 29.8, 31.84, 45.0)
    assert built == [stills.WHOLE] and error is None and caps[0] == (2.0,)  # the allocator cap as before
    assert "mode" not in kinds[0] and kinds[0]["phase"] == "loading"
    built, kinds, caps, error = _render(tmp_path, monkeypatch, 14.45, 16.0, 45.0, cap=16.0)
    assert built == [OFF] and error is None and caps[0] == (2.0, 16.0)  # the measurement cap reaches render
    assert kinds[0]["phase"] == "loading" and kinds[0]["mode"] == OFF
    built, kinds, _, error = _render(tmp_path, monkeypatch, 14.45, 16.0, 18.86, cap=16.0)  # the host RAM is short
    assert built == [] and type(error).__name__ == "HostShort"
    assert kinds[0]["event"] == "host_short" and kinds[0]["avail_gib"] == 18.86 and kinds[0]["need_gib"] == 23.9


def test_an_offloaded_klein_runs_layer_by_layer(monkeypatch) -> None:
    """W54: offloaded, diffusers' sequential CPU offload brings each layer's weights to the GPU while it runs. W51's
    model CPU offload placed whole parts in its own order, so the text encoder stayed on the GPU while the VAE encoded
    Fit's canvas and the whole transformer through the denoising, and Fit ran out of a 12 GiB card. Whole: as before."""
    import sys
    import types

    from i_am_the_director_now.imagegen import driver

    calls: list = []

    class Pipe:
        transformer = None

        def enable_sequential_cpu_offload(self, **kw) -> None:  # noqa: ANN003
            calls.append(("sequential", kw))

        def enable_model_cpu_offload(self, **kw) -> None:  # noqa: ANN003
            calls.append(("model", kw))

        def set_progress_bar_config(self, **kw) -> None:  # noqa: ANN003
            pass

    class Pipeline:
        @staticmethod
        def from_pretrained(folder, **kw) -> Pipe:  # noqa: ANN001, ANN003
            calls.append(("placed", kw.get("device_map"), kw["transformer"], kw["text_encoder"]))
            return Pipe()

    fake = types.ModuleType("diffusers")
    fake.Flux2KleinPipeline = Pipeline
    fake.Flux2Transformer2DModel = object
    monkeypatch.setitem(sys.modules, "diffusers", fake)
    monkeypatch.setattr(driver, "klein_transformer", lambda folder, events, device: f"transformer@{device}")
    monkeypatch.setattr(driver, "klein_text_encoder", lambda folder, events, device: f"text_encoder@{device}")
    monkeypatch.setattr(driver, "elsewhere", lambda model, extra, dtype, device: {})
    monkeypatch.setattr(driver, "part", lambda model, name: Path("klein") / name)
    monkeypatch.setattr(driver, "memory", lambda: {})
    events = type("E", (), {"emit": lambda self, *a, **k: None})()
    job = {"model": {"layout": "diffusers"}, "loras": []}
    driver.Flux2Klein(job, events, offload=True)
    assert calls == [("placed", None, "transformer@cpu", "text_encoder@cpu"), ("sequential", {"device": "cuda"})]
    calls.clear()
    driver.Flux2Klein(job, events)
    assert calls == [("placed", "cuda", "transformer@cuda", "text_encoder@cuda")]


def test_the_offloaded_lora_sum_is_made_where_it_is_asked_and_is_the_same(tmp_path, real_matplotlib) -> None:
    """The offloaded klein keeps its weights on the CPU and sums each LoRA update on the GPU (``compute``), so its fused
    weights are the whole load's; on a machine without a GPU the same sum on the CPU is the default's bit for bit."""
    import torch

    from i_am_the_director_now.imagegen import driver

    from .test_image_overlay import _Klein, _tiny_lora

    events = type("E", (), {"emit": lambda self, *a, **k: None})()
    path = tmp_path / "l.safetensors"
    _tiny_lora(path, {"double_blocks.0.img_attn.qkv": (24, 8)})
    lora = {"id": "t2gloss", "path": str(path), "strength": 1.0, "alpha": None}
    a, b = _Klein(), _Klein()
    b.load_state_dict(a.state_dict())
    assert driver.fuse_loras(a, [lora], events) == driver.fuse_loras(b, [lora], events, compute="cpu") == 3
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


# --- the plain texts -----------------------------------------------------------------------------------------------


def test_the_slow_texts_name_the_fact_in_plain_words() -> None:
    texts = [*start_jobs.SLOW_LABELS.values(), stills.card_too_small_text(4.0), stills.vram_busy_text(4.5, 12.0),
             stills.host_busy_text(18.86, 24.6)]  # fmt: skip
    for text in texts:
        lowered = text.lower()
        for word in ("klein", "flux", "gib", "vram", "offload", "cpu", "ram", "headroom", "3.7", "5.2", "cuda"):
            assert word not in lowered.replace("program", ""), (word, text)
    assert start_jobs.SLOW_LABELS["small"] == "Making the picture (this card is small, so it takes longer)"
    assert stills.card_too_small_text(4.0).endswith("needs about 6 GB; upload a picture instead")
