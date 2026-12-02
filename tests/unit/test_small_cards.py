"""The image model on smaller graphics cards (post-S13 W51, ADR 0026): loaded offloaded where it does not fit whole (W54:
its layers brought to the GPU one at a time, slower, the same picture); the host RAM an offloaded load holds; residency
and the GPU hand-off; the edit through the runtime; Generate and Fit; the plain texts. W58 (ADR 0029): the lean offloaded
load (the text encoder read from its files) and its choice. The card's memory, its rules and the GPU owner's checks (ADR
0031): ``test_card_memory``.

No GPU and no image model: the driver's CUDA calls are faked, its reading of the computer's memory is injected, the
image-model child is the scripted fake of ``test_end_hold``, the runtime the fakes of ``test_scene_runtime``."""

from __future__ import annotations

import io
import json
import math
import threading
import time
from pathlib import Path

import pytest

from i_am_the_director_now import device_memory, host_memory
from i_am_the_director_now.host_memory import FULL, LEAN, Memory
from i_am_the_director_now.imagegen import still as stills
from i_am_the_director_now.imagegen import start_jobs

from .test_end_hold import Device, DeviceRenderer, HoldRig, KleinRig, _ok, _until_render
from .test_image_overlay import real_matplotlib  # noqa: F401 - the fixture
from .test_keyframes import KeyframeRig, _scene
from .test_scene_runtime import GPU, SEED, TIMEOUT
from .test_start_images import SIZE, _photo, _runner, _wait, paints

OFF = stills.OFFLOAD


# --- the rule ------------------------------------------------------------------------------------------------------


def test_the_offload_figures_are_the_measured_ones() -> None:
    """The host RAM an offloaded load needs (the card's figures: test_card_memory
    ``test_the_constants_are_the_measured_ones``): available RAM fell by at most 17.12 GiB (W51; W54 16.98); lean by
    9.87 (W58, the largest clean fall over a load and four edits)."""
    assert stills.KLEIN_OFFLOAD_HOST_GIB == math.ceil((17.117 + 0.7) * 10) / 10 == 17.9
    assert stills.offload_host_need_gib([]) == stills.HOST_FLOOR_GIB + stills.KLEIN_OFFLOAD_HOST_GIB == 23.9
    assert stills.KLEIN_LEAN_HOST_GIB == host_memory.IMAGE_OFFLOAD_LEAN_GIB == math.ceil((9.87 + 0.7) * 10) / 10 == 10.6
    assert stills.offload_host_need_gib([], LEAN) == stills.HOST_FLOOR_GIB + stills.KLEIN_LEAN_HOST_GIB == 16.6
    assert stills.host_need_gib(OFF, []) == 16.6 and stills.host_need_gib(stills.WHOLE, []) == 9.0
    assert (host_memory.IMAGE_OFFLOAD_COMMIT_GIB, host_memory.IMAGE_OFFLOAD_LEAN_COMMIT_GIB) == (27.2, 17.2)


@pytest.mark.parametrize("total, avail, retention", [
    (61.6, 48.0, FULL),  # a large PC with the worker stopped: as before
    (61.6, 23.9, FULL),  # the full need exactly
    (61.6, 23.8, LEAN),  # available RAM low (the reference PC beside the resident worker has 17-18.5)
    (52.1, 40.0, FULL), (52.0, 40.0, LEAN),  # the total-RAM rule is the video worker's (ADR 0028)
    (31.7, 25.0, LEAN),  # a 32 GB PC: lean, also when the full need would fit
    (31.7, 5.0, LEAN),  # the choice; its need is what the child then refuses with
])  # fmt: skip
def test_klein_keeps_its_text_encoder_only_on_a_computer_with_room(total, avail, retention) -> None:
    assert stills.offload_retention(Memory(total, avail, 20.0, 100.0), []) == retention


def test_the_loras_count_in_the_choice_and_unreadable_memory_keeps_the_full_way(tmp_path) -> None:
    assert stills.offload_retention(None, []) == FULL
    lora = tmp_path / "l.safetensors"
    with lora.open("wb") as f:
        f.truncate(2**29)  # 0.5 GiB: 1.0 GiB more while it is fused
    loras = [{"path": str(lora)}]
    assert stills.offload_host_need_gib(loras) == 24.9 and stills.offload_host_need_gib(loras, LEAN) == 17.6
    now = Memory(61.6, 24.5, 20.0, 100.0)
    assert stills.offload_retention(now, []) == FULL and stills.offload_retention(now, loras) == LEAN


# --- the driver's fit check ----------------------------------------------------------------------------------------


GIB = 2**30


def _memory(host: float | None, total: float = 61.6):  # noqa: ANN202
    """The driver's reading of the computer's memory: ``host`` GiB available of ``total`` (None: unreadable)."""
    return lambda: None if host is None else Memory(total, host, 20.0, 100.6)


def _serve(tmp_path, monkeypatch, cap: float | None, host: float | None, total: float = 61.6,
           exclusive: bool = True) -> tuple[dict, list]:  # noqa: ANN001
    import torch

    from i_am_the_director_now.imagegen import driver

    built: list = []

    class Runner:
        fused = 0

        def __init__(self, job, events, *, offload: bool = False, lean: bool = False) -> None:  # noqa: ANN001
            built.append((OFF if offload else stills.WHOLE) + ("-lean" if lean else ""))

    monkeypatch.setattr(driver, "Flux2Klein", Runner)
    monkeypatch.setattr(driver, "memory", lambda: {})
    monkeypatch.setattr(host_memory, "read", _memory(host, total))
    monkeypatch.setattr(driver, "_render_views", lambda runner, job, events: {"end_still": 1.0})
    monkeypatch.setattr(device_memory, "read", lambda: device_memory.Card(29.94, 31.84))
    monkeypatch.setattr(driver, "limit_vram", lambda card: 20.0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    fit = {**({"exclusive": True} if exclusive else {}), **({} if cap is None else {"vram_cap_gib": cap})}
    path = tmp_path / "job.json"
    path.write_text(json.dumps({"family": "flux2-klein", "loras": [], "views": [], "fit": fit}), encoding="utf-8")
    out = io.StringIO()
    driver.serve(iter([str(path)]), out)
    return json.loads(out.getvalue().splitlines()[0][len(driver.RESULT_MARK):]), built


def test_the_child_loads_offloaded_only_when_the_host_ram_floor_survives_klein_s_weights(tmp_path, monkeypatch) -> None:
    """RAM-limited: an offloaded load holds klein's weights in host RAM, so the fit check needs the floor plus the
    measured fall available. 18.86 GiB: W58, lean (the full need, 23.9, is not there); 48 GiB: full; below the lean need no fit, the computer's
    memory named. A small computer loads it lean even where the full need would fit; unreadable memory: full, unchecked
    (as before). The job file is the same each time: the choice is the child's. Always with the card to itself (ADR
    0031); beside the worker it loads whole, whose RAM need is the app's check."""
    lean, built = _serve(tmp_path, monkeypatch, 16.0, 18.86)
    assert lean["ok"] and (lean["mode"], lean["retention"]) == (OFF, LEAN) and built == [f"{OFF}-lean"]
    short, built = _serve(tmp_path, monkeypatch, 16.0, 16.5)
    assert short["no_fit"] is True and (short["mode"], short["retention"]) == (OFF, LEAN) and built == []
    assert short["host_short"] == {"avail_gib": 16.5, "need_gib": 16.6}
    roomy, built = _serve(tmp_path, monkeypatch, 16.0, 48.8)
    assert roomy["ok"] and (roomy["mode"], roomy["retention"]) == (OFF, FULL) and built == [OFF]
    assert "host_short" not in roomy
    small, built = _serve(tmp_path, monkeypatch, 16.0, 26.0, total=31.7)
    assert small["ok"] and small["retention"] == LEAN and built == [f"{OFF}-lean"]
    unread, built = _serve(tmp_path, monkeypatch, 16.0, None)
    assert unread["ok"] and unread["retention"] == FULL and built == [OFF]
    whole, built = _serve(tmp_path, monkeypatch, None, 18.86, exclusive=False)  # beside the worker: whole, as before
    assert whole["ok"] and "mode" not in whole and "retention" not in whole and built == [stills.WHOLE]
    # both short (a 6 GiB card, 4.1 GiB free): the card's memory decides, no host_short
    both, built = _serve(tmp_path, monkeypatch, 6.0, 10.0)
    assert both["no_fit"] is True and "host_short" not in both and "mode" not in both and built == []


# --- the app's image-model client ----------------------------------------------------------------------------------


def _offloaded(total: float = 16.0, free: float = 14.45, retention: str = FULL) -> dict:
    return {**_ok(14.22), "free_gib_before": free, "total_gib": total, "mode": OFF, "retention": retention,
            "idle": {"allocated_gib": 0.03, "reserved_gib": 0.03, "free_gib": 14.22}}  # fmt: skip


def test_an_offloaded_klein_is_resident_with_its_weights_in_host_ram(tmp_path) -> None:
    rig = KleinRig(tmp_path)
    rig.results.put(_offloaded())
    made = rig.maker.make(rig.job(1), keep_resident=True, exclusive=True)
    assert made.residency == stills.RESIDENT and made.figures["mode"] == OFF
    assert rig.maker.resident() and rig.maker.offloaded() and rig.maker.view()["offloaded"] is True
    assert rig.children[0].jobs[0]["fit"] == {"exclusive": True}  # (the rule's figures are the child's own code)
    rig.results.put({**_ok(14.22), "load_s": 0.0})  # a Redo on the resident child: no new process
    assert rig.maker.make(rig.job(2), keep_resident=True).figures["was_resident"] and rig.maker.offloaded()
    assert len(rig.children) == 1
    rig.maker.release("the test")
    assert not rig.maker.resident() and not rig.maker.offloaded() and rig.maker.view()["offloaded"] is False
    rig.results.put(_ok(13.3))  # whole on a large card: not offloaded
    rig.maker.make(rig.job(3), keep_resident=True)
    assert rig.maker.resident() and not rig.maker.offloaded()


@pytest.mark.parametrize("retention", [FULL, LEAN])
def test_the_way_klein_was_loaded_offloaded_is_recorded_until_it_is_released(tmp_path, retention, caplog) -> None:
    """W58: the choice is the child's (its answer at the load); every still it makes then records it, the view and the
    log say it; the job file asks nothing (only whether klein has the card to itself)."""
    rig = KleinRig(tmp_path)
    rig.results.put(_offloaded(retention=retention))
    with caplog.at_level("INFO", logger="i_am_the_director_now.imagegen.still"):
        first = rig.maker.make(rig.job(1), keep_resident=True, exclusive=True)
    assert (first.figures["mode"], first.figures["retention"]) == (OFF, retention)
    assert rig.maker.view()["retention"] == retention and rig.maker.last["retention"] == retention
    assert f"klein loaded offloaded, {retention}" in caplog.text
    rig.results.put({**_ok(14.22), "load_s": 0.0})  # resident: its answer names no load
    again = rig.maker.make(rig.job(2), keep_resident=True, exclusive=True)
    assert (again.figures["mode"], again.figures["retention"]) == (OFF, retention)
    for job in rig.children[0].jobs:
        assert set(job) == {"family", "model", "loras", "views", "use", "loras_skipped", "fit", "recipe"}
        assert job["fit"] == {"exclusive": True}
    rig.maker.release("the test")
    assert rig.maker.view()["retention"] is None
    rig.results.put(_ok(13.3))  # whole: its figures as before
    assert not {"mode", "retention"} & set(rig.maker.make(rig.job(3), keep_resident=True).figures)


@pytest.mark.parametrize("card, need, short", [(12.0, 16.6, 8.1), (31.84, 9.0, 0.5), (None, 9.0, 0.5)])
def test_too_little_ram_to_start_the_child_states_what_this_card_s_load_needs(tmp_path, card, need, short) -> None:
    """W58: below the app's own check (9 GiB, no child starts) the refusal and its shortfall on a card that always loads
    klein in parts are the lean load's; another card's are the whole load's."""
    rig = KleinRig(tmp_path, avail=8.5)
    rig.card = card
    with pytest.raises(stills.StillUnavailable) as refused:
        rig.maker.make(rig.job(), keep_resident=True)
    assert refused.value.code == stills.MEMORY and refused.value.host_short_gib == pytest.approx(short)
    assert not rig.children
    assert str(refused.value) == stills.host_busy_text(8.5, need) and refused.value.figures["host_need_gib"] == need


def test_a_short_host_ram_of_an_offloaded_load_is_refused_in_plain_words(tmp_path) -> None:
    """Only a klein with the card to itself loads offloaded (ADR 0031), so no worker runs that could give RAM back."""
    rig = KleinRig(tmp_path)
    rig.results.put({"ok": False, "no_fit": True, "free_gib_before": 14.45, "total_gib": 16.0, "mode": OFF,
                     "host_short": {"avail_gib": 10.86, "need_gib": 16.6}})  # fmt: skip
    with pytest.raises(stills.StillUnavailable) as short:
        rig.maker.make(rig.job(), keep_resident=True, exclusive=True)
    assert short.value.code == stills.MEMORY and not rig.children[0].alive and short.value.host_short_gib is None
    assert str(short.value) == ("the computer has 11 GB of memory available, and loading the image model needs 17 GB; "
                                "close other programs, then try again")  # fmt: skip


def test_the_card_s_size_says_whether_pictures_take_longer(tmp_path) -> None:
    """``loads_in_parts`` (pictures always take longer) and ``small_card`` (one model at a time, ADR 0031) are two
    rules. Unreadable: nothing is claimed, but one model at a time; then the child's own reading counts."""
    for card, in_parts, small in ((16.0, True, True), (24.0, False, True), (31.84, False, False), (None, False, True)):
        rig = KleinRig(tmp_path)
        rig.card = card
        assert (rig.maker.loads_in_parts(), rig.maker.small_card()) == (in_parts, small), card
    rig.results.put(_offloaded(total=12.0, free=10.45) | {"ok": False, "no_fit": True})
    with pytest.raises(stills.StillUnavailable):
        rig.maker.make(rig.job(), keep_resident=True, exclusive=True)
    assert rig.maker.loads_in_parts() is True


def test_a_card_read_late_is_read_again_and_then_kept(tmp_path) -> None:
    reads: list = [None, 31.84, None]
    rig = KleinRig(tmp_path)
    rig.maker._card_total = lambda: reads.pop(0)
    assert [rig.maker.small_card(), rig.maker.small_card(), rig.maker.small_card()] == [True, False, False]
    assert reads == [None]


# --- the keyframe edit beside the video worker or in its place (ADR 0031) -------------------------------------------


OFFLOADED = _offloaded()
WHOLE_BESIDE = {"ok": True, "load_s": 19.0, "seconds": 1.7, "free_gib_before": 30.26, "total_gib": 31.82,
                "idle": {"allocated_gib": 14.95, "reserved_gib": 14.96, "free_gib": 15.11}}  # fmt: skip
CROWDED = {"ok": False, "no_fit": True, "free_gib_before": 15.0, "total_gib": 31.84}


@pytest.mark.parametrize("card, results, stops, modes", [
    (31.84, [WHOLE_BESIDE], 0, [False]),  # whole beside the worker (unchanged)
    (31.84, [CROWDED, WHOLE_BESIDE], 1, [False, True]),  # the card busy: whole alone after the stop (unchanged)
    (31.84, [CROWDED, OFFLOADED], 1, [False, True]),  # ... else offloaded alone (ADR 0026 refused a larger card there)
    (24.0, [WHOLE_BESIDE], 1, [True]),  # a small card: the worker goes first, whatever fits (ADR 0031)
    (16.0, [OFFLOADED], 1, [True]),  # (ADR 0026 loaded it offloaded beside the worker)
    (12.0, [OFFLOADED], 1, [True]),
])  # fmt: skip
def test_an_edit_runs_beside_the_worker_or_in_its_place(tmp_path, card, results, stops, modes) -> None:
    """Through the runtime's edit: what the image child is told (``exclusive`` only with no worker running), what the
    page shows, and that the video model was unloaded for it."""
    (tmp_path / "klein").mkdir()
    klein = KleinRig(tmp_path / "klein")
    klein.card = card
    rig = KeyframeRig(tmp_path / "rig", stills_=klein.maker)
    rig.start()
    try:
        rt = rig.runtime
        _scene(rig)
        stopped: list[bool] = []
        rig.renderer.serving = lambda: None if stopped else "ltx@x"  # a worker runs until its stop
        rig.renderer.stop = lambda: stopped.append(True)
        for result in results:
            klein.results.put(result)
        job = rt.start_keyframe_edit("last", "she stands up")
        done = rt.wait_keyframe_job(job["id"], TIMEOUT)
        assert done["state"] == "done" and len(stopped) == stops, done
        assert [c.jobs[0]["fit"].get("exclusive", False) for c in klein.children] == modes
        assert done["slow"] is (card < 22.5) and done["swapped"] is bool(stops)
        assert klein.maker.offloaded() is (results[-1].get("mode") == OFF)
        again = rt.start_keyframe_edit("last", "she waves")  # changes in a row: klein is loaded, one swap
        klein.results.put({**results[-1], "load_s": 0.0})
        assert rt.wait_keyframe_job(again["id"], TIMEOUT)["swapped"] is False and len(stopped) == stops
        assert len(klein.children) == len(results)
    finally:
        rt.close()
    assert rt.faults == []


def test_an_edit_that_could_not_load_after_a_stop_keeps_the_worker(tmp_path) -> None:
    """No pointless stop (ADR 0031) through the runtime's edit, with its code and words; a card too small even for klein
    offloaded is refused the same way."""
    for i, (card, free, code, words) in enumerate([
            (12.0, 2.5, stills.MEMORY, "even with the video model unloaded, the graphics card would have about 5.0 GB"),
            (4.0, 3.0, stills.CARD_TOO_SMALL, "this graphics card has 4.0 GB of memory")]):
        root = tmp_path / str(i)
        root.mkdir()
        klein = KleinRig(root)
        klein.card = card
        rig = KeyframeRig(root / "rig", stills_=klein.maker)
        rig.start()
        try:
            rt = rig.runtime
            _scene(rig)
            rt.device_free_gib = lambda free=free: free
            rig.renderer.serving = lambda: "ltx@x"
            stopped: list[bool] = []
            rig.renderer.stop = lambda stopped=stopped: stopped.append(True)  # (the app's close stops it too, later)
            job = rt.start_keyframe_edit("last", "she stands up")
            done = rt.wait_keyframe_job(job["id"], TIMEOUT)
            assert done["state"] == "failed" and done["error_code"] == code and done["error"].startswith(words), done
            assert done["swapped"] is False and klein.children == [] and stopped == []
        finally:
            rt.close()
        assert rt.faults == []


@pytest.mark.parametrize("available, retention, releases, stops", [
    ([6.0, 14.49], "full", 1, 0),  # W57: 3.0 GiB short, the parts give back 8.49: released, not stopped
    ([6.0, 6.0, 45.0], "full", 1, 1),  # still short after the release: the worker stops
    ([6.0, 45.0], "lean", 0, 1),  # a lean worker has nothing more to give
])  # fmt: skip
def test_a_full_worker_releases_its_parts_for_the_image_model_instead_of_stopping(tmp_path, available, retention,
                                                                                   releases, stops) -> None:  # fmt: skip
    """W57 (ADR 0028), on a card that is not small (ADR 0031: a small one stops the worker first): host RAM short for
    klein whole beside the worker by no more than the worker's optional parts: the worker releases them and keeps
    serving (the next segment needs no cold reload); the edit's draft records what happened."""
    (tmp_path / "klein").mkdir()
    klein = KleinRig(tmp_path / "klein")
    klein.maker._host_available = lambda: available.pop(0) if len(available) > 1 else available[0]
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

        rig.renderer.serving = lambda: None if "stop" in calls else "ltx@x"  # (it rendered: no generation to tell otherwise)
        rig.renderer.retention = lambda: kept["retention"]
        rig.renderer.use_retention = use_retention
        rig.renderer.stop = lambda: calls.append("stop")
        klein.results.put(WHOLE_BESIDE)
        job = rt.start_keyframe_edit("last", "she stands up")
        done = rt.wait_keyframe_job(job["id"], TIMEOUT)
        assert done["state"] == "done", done
        assert calls.count("use_retention lean") == releases and calls.count("stop") == stops, calls
        assert "video_worker" not in done["result"]["made"]  # the record keeps it; no answer has it
        worker = rt._keyframes.draft(done["result"]["id"])["made"]["video_worker"]  # noqa: SLF001
        if releases:
            assert worker["released"]["short_gib"] == 3.0 and worker["released"]["freed_gib"] == 8.49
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


def _held_opening_offloaded(tmp_path: Path, worker_running: bool, avail: float | None = 46.0):  # noqa: ANN202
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
    rt.host_memory = lambda: Memory(61.6, 46.0 if avail is None else avail, 20.0, 100.6)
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


def test_a_whole_klein_s_room_record_is_as_before(tmp_path) -> None:
    from .test_end_hold import _held_opening

    _, recipe_rec, _ = _held_opening(tmp_path, SIZE, klein_gib=12.0)
    assert set(recipe_rec["gpu_room"]) == {"what", "free_gib", "need_gib", "worker_running", "klein"}


# --- Generate and Fit ----------------------------------------------------------------------------------------------


def _offloaded_render(total: float):  # noqa: ANN202
    gate = threading.Event()

    def script(proc) -> None:  # noqa: ANN001
        proc.emit("phase", phase="loading", vram_total_gib=total, vram_cap_gib=total - 2.0, mode=OFF,
                  retention=LEAN, free_gib_before=total - 1.55, host_avail_gib=20.0)  # fmt: skip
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
    assert runner._result.record["retention"] == LEAN  # W58: how it was loaded, recorded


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
    assert "retention" not in runner._result.record


def _host_short(proc) -> None:  # noqa: ANN001
    proc.emit("host_short", avail_gib=10.86, need_gib=16.6, host_avail_gib=10.86)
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
        "The computer has 11 GB of memory available, and loading the image model needs 17 GB; close other programs, "
        "then try again.")  # fmt: skip
    assert host.calls[-1] == "resume"


def test_a_card_too_busy_even_offloaded_says_so_in_plain_words_and_resumes_rendering(tmp_path) -> None:
    def short(proc) -> None:  # noqa: ANN001
        proc.emit("card_short", free_gib=5.3, vram_total_gib=24.0)
        proc.exit(1)

    runner, host = _runner(tmp_path, script=short)
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    last = runner.view()["last"]
    assert last["state"] == "failed" and last["message"] == (
        "The graphics card has 5.3 GB free, and changing a picture with the image model needs about 6 GB free; close "
        "other programs that use the graphics card, then try again.")  # fmt: skip
    assert host.calls[-1] == "resume"


def test_an_offloaded_picture_on_an_unreadable_card_claims_nothing_about_the_card(tmp_path) -> None:
    gate = threading.Event()

    def script(proc) -> None:  # noqa: ANN001
        proc.emit("phase", phase="loading", vram_total_gib=None, vram_cap_gib=3.28, mode=OFF, retention=LEAN,
                  free_gib_before=None, card_unreadable=True, host_avail_gib=20.0)  # fmt: skip
        proc.emit("phase", phase="rendering", load_s=19.4)
        gate.wait(10)
        if not proc.killed:
            paints_rest(proc)

    runner, _ = _runner(tmp_path, script=script)
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    try:
        assert _rendering(runner)["label"] == (
            "Making the picture (the graphics card's free memory could not be read, so it takes longer)")
    finally:
        gate.set()
    _wait(runner)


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


def _render(tmp_path, monkeypatch, free: float, total: float, host: float | None, cap: float | None = None,
            ram: float = 61.6):  # noqa: ANN001, ANN202
    from i_am_the_director_now.imagegen import driver
    from i_am_the_director_now.training.driver import Events

    built: list = []

    class Runner:
        def __init__(self, job, events, *, offload: bool = False, lean: bool = False) -> None:  # noqa: ANN001
            built.append((OFF if offload else stills.WHOLE) + ("-lean" if lean else ""))

    caps: list = []
    asked: list = []
    monkeypatch.setattr(driver, "Flux2Klein", Runner)
    monkeypatch.setattr(driver, "memory", lambda: {})
    monkeypatch.setattr(host_memory, "read", _memory(host, ram))
    monkeypatch.setattr(driver.vram_cap, "read_card", lambda c: (asked.append(c), device_memory.Card(free, total))[1])
    monkeypatch.setattr(driver, "limit_vram", lambda card: (caps.append((asked[0], card.free_gib)), total - 2.0)[1])
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"family": "flux2-klein", "views": [],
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
    """The card's boundaries: test_card_memory. Here what the job and its events say, and the host RAM."""
    built, kinds, caps, error = _render(tmp_path, monkeypatch, 29.8, 31.84, 45.0)
    assert built == [stills.WHOLE] and error is None and caps == [(None, 29.8)]
    assert "mode" not in kinds[0] and kinds[0]["phase"] == "loading" and kinds[0]["vram_total_gib"] == 31.84
    built, kinds, caps, error = _render(tmp_path, monkeypatch, 14.45, 16.0, 45.0, cap=16.0)
    assert built == [OFF] and error is None and caps == [(16.0, 14.45)]  # the measurement cap reaches render
    assert kinds[0]["phase"] == "loading" and (kinds[0]["mode"], kinds[0]["retention"]) == (OFF, FULL)
    assert kinds[0]["card_cap_gib"] == 16.0 and kinds[0]["free_gib_before"] == 14.45
    # W58: with the worker stopped a 32 GB PC makes its pictures lean (the full need, 23.9 GiB, is never there)
    built, kinds, _, error = _render(tmp_path, monkeypatch, 14.45, 16.0, 18.86, cap=16.0, ram=31.7)
    assert built == [f"{OFF}-lean"] and error is None and kinds[0]["retention"] == LEAN
    built, kinds, _, error = _render(tmp_path, monkeypatch, 14.45, 16.0, 16.5, cap=16.0)  # below the lean need
    assert built == [] and type(error).__name__ == "HostShort"
    assert kinds[0]["event"] == "host_short" and kinds[0]["avail_gib"] == 16.5 and kinds[0]["need_gib"] == 16.6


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
    monkeypatch.setattr(driver, "check_model_code", lambda model: None)  # no files here (test_image_model_code)
    monkeypatch.setattr(driver, "part", lambda model, name: Path("klein") / name)
    monkeypatch.setattr(driver, "memory", lambda: {})
    events = type("E", (), {"emit": lambda self, *a, **k: None})()
    job = {"model": {"layout": "diffusers"}, "loras": []}
    driver.Flux2Klein(job, events, offload=True)
    assert calls == [("placed", None, "transformer@cpu", "text_encoder@cpu"), ("sequential", {"device": "cuda"})]
    calls.clear()
    driver.Flux2Klein(job, events)
    assert calls == [("placed", "cuda", "transformer@cuda", "text_encoder@cuda")]
    # W58 lean: the pipeline is built without its text encoder, its parts get their hooks, and the streamed one joins it
    # after (the sequential offload would read every weight of it into host RAM).
    calls.clear()
    monkeypatch.setattr(driver, "klein_streamed_text_encoder",
                        lambda folder, device: f"{Path(folder).name} streamed to {device}")  # fmt: skip
    Pipe.register_modules = lambda self, **kw: calls.append(("registered", kw))
    Pipe.encode_prompt = lambda self, words: (calls.append(("encoded", words)), (f"embeds of {words}", "ids"))[1]
    lean = driver.Flux2Klein(job, events, offload=True, lean=True)
    assert calls == [("placed", None, "transformer@cpu", None), ("sequential", {"device": "cuda"}),
                     ("registered", {"text_encoder": "text_encoder streamed to cuda:0"})]  # fmt: skip
    # The same words again need no text encoder; other words are encoded anew (also the first ones again).
    calls.clear()
    assert [lean._prompt(words) for words in ("a", "a", "b", "a")] == [
        {"prompt_embeds": f"embeds of {words}"} for words in ("a", "a", "b", "a")]  # fmt: skip
    assert calls == [("encoded", "a"), ("encoded", "b"), ("encoded", "a")]
    assert driver.Flux2Klein(job, events, offload=True)._prompt("a") == {"prompt": "a"}


def _tied_model():  # noqa: ANN202
    """A small language-model shape: an embedding, a layer and an output head tied to the embedding."""
    import torch

    class Tied(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(50, 8)
            self.layer = torch.nn.Linear(8, 8)
            self.norm = torch.nn.LayerNorm(8)
            self.head = torch.nn.Linear(8, 50, bias=False)
            self.register_buffer("scale", torch.full((8,), 0.5, dtype=torch.bfloat16), persistent=False)
            self.tie_weights()

        def tie_weights(self) -> None:
            self.head.weight = self.embed.weight

        def forward(self, ids):  # noqa: ANN001, ANN202
            return self.head(self.norm(self.layer(self.embed(ids))) * self.scale)

    return Tied


@pytest.mark.parametrize("chunk", [1, 100, 2**26])  # a row at a time, some rows, every tensor whole
def test_a_streamed_model_reads_each_weight_when_it_runs_and_gives_the_same_output(tmp_path, monkeypatch, real_matplotlib,
                                                                                  chunk) -> None:  # fmt: skip
    """W58: accelerate's offload hooks over :class:`FileWeights`: nothing is held between uses (every weight is empty
    before and after), a tied weight is read from the one the file has, large tensors a part at a time (never more than
    the chunk, or one row, in host RAM at once), and the output is the loaded model's bit for bit, at each use."""
    import torch
    from accelerate import init_empty_weights
    from accelerate.hooks import attach_align_device_hook
    from safetensors.torch import save_file

    from i_am_the_director_now.imagegen import driver
    from i_am_the_director_now.inference.ltx_adapter import PositionalSafeOpen

    torch.manual_seed(5)
    tied = _tied_model()
    ref = tied()
    for p in ref.parameters():  # the weights only, as the loaders do (a non-persistent buffer keeps its own type)
        p.data = p.data.to(torch.bfloat16)
    state = {k: v.contiguous().clone() for k, v in ref.state_dict().items() if k != "head.weight"}
    names = sorted(state)
    files = [tmp_path / "one.safetensors", tmp_path / "two.safetensors"]
    save_file({k: state[k] for k in names[:2]}, str(files[0]))
    save_file({k: state[k] for k in names[2:]}, str(files[1]))
    monkeypatch.setattr(driver, "STREAM_CHUNK_BYTES", chunk)
    read: list[int] = []
    real = PositionalSafeOpen.get_tensor
    monkeypatch.setattr(PositionalSafeOpen, "get_tensor",
                        lambda self, key, rows=None: (t := real(self, key, rows), read.append(t.nbytes))[0])  # fmt: skip
    with init_empty_weights():
        model = tied()
    model.tie_weights()
    weights = driver.file_weights(model, files, dtype=torch.bfloat16, device="cpu", part="tiny")
    assert len(weights) == len(list(weights)) == 6 and torch.equal(weights["head.weight"], ref.embed.weight)
    attach_align_device_hook(model, execution_device="cpu", offload=True, weights_map=weights)
    assert all(p.is_meta for p in model.parameters()) and not model.scale.is_meta
    ids = torch.tensor([[3, 49, 0, 17]])
    for _ in range(2):
        read.clear()
        with torch.inference_mode():
            assert torch.equal(model(ids), ref(ids))
        assert all(p.is_meta for p in model.parameters())
        assert sum(read) == sum(v.nbytes for v in state.values()) + state["embed.weight"].nbytes  # the head's read too
        assert max(read) <= max(chunk, 16)  # one row of the 8-wide tensors is 16 bytes


def test_a_streamed_model_refuses_files_that_do_not_match_it(tmp_path, real_matplotlib) -> None:
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import save_file

    from i_am_the_director_now.imagegen import driver

    tied = _tied_model()
    with init_empty_weights():
        model = tied()
    model.tie_weights()
    state = {k: v.contiguous().clone() for k, v in tied().state_dict().items() if k != "head.weight"}
    path = tmp_path / "m.safetensors"
    save_file({**state, "stranger.weight": torch.zeros(1)}, str(path))
    with pytest.raises(ValueError, match="tiny: the file has a tensor the model does not: stranger.weight"):
        driver.file_weights(model, [path], dtype=torch.bfloat16, device="cpu", part="tiny")
    save_file({k: v for k, v in state.items() if k != "layer.bias"}, str(path))
    with pytest.raises(ValueError, match="tiny: the files lack the weight layer.bias"):
        driver.file_weights(model, [path], dtype=torch.bfloat16, device="cpu", part="tiny")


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
    texts = [*start_jobs.SLOW_LABELS.values(), stills.card_too_small_text(4.0), stills.vram_busy_text(4.5),
             stills.host_busy_text(10.86, 16.6), stills.stop_no_help_text(5.0, 5.4, card=True),
             stills.stop_no_help_text(12.0, 16.6, card=False), stills.CARD_UNREADABLE_TEXT]  # fmt: skip
    for text in texts:
        lowered = text.lower()
        for word in ("klein", "flux", "gib", "vram", "offload", "cpu", "ram", "headroom", "3.9", "5.4", "cuda"):
            assert word not in lowered.replace("program", ""), (word, text)
    assert start_jobs.SLOW_LABELS["small"] == "Making the picture (this card is small, so it takes longer)"
    assert stills.card_too_small_text(4.0).endswith("needs about 6 GB; upload a picture instead")
