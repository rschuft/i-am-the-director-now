"""Post-S13 C2a: training loads again, hands the GPU over by the Owner's rule, and shows its result.

* The load failure (L1c's ``diffusers`` in ``.venv`` met ``colour``'s matplotlib mock inside optimum-quanto): the
  trainer's process hides the app-only packages; the environment is probed again when the app's packages change; a
  failed step reports the traceback's exception line, not the library noise printed after it.
* The hand-off: host RAM and VRAM measured before and after the stop and checked against the trainer's needs (the
  job's and the driver's checks); early GPU work in flight ends before the stop; while a training runs no worker
  start, bundle switch or klein load happens, and since W18 none after it either: no worker is started again, so
  the outstanding early work waits for the worker the next render starts.
* The result: the samples, the loss and the with/without pair saved with the LoRA, served to the Cast, and removed
  with the LoRA.

No GPU, no trainer: the driver processes are ``training_fakes.FakeChild``; the runtime rigs are W1's early-work rigs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.training import driver, environment, export, handoff, jobs, recipe

from .test_training import JobRig, TrainRig, _clone, _client, _ready_actor, _wait_job
from .test_scene_runtime import GPU, SEED, TIMEOUT
from .test_early_gpu_work import EarlySite
from .training_fakes import FakeChild, train_ok

_MISSING = object()


# --- the load failure -------------------------------------------------------------------------------------------


def test_the_trainer_never_sees_the_app_only_packages() -> None:
    saved = {name: sys.modules.get(name, _MISSING) for name in driver.APP_ONLY_PACKAGES}
    try:
        for name in driver.APP_ONLY_PACKAGES:
            sys.modules.pop(name, None)
        assert driver.isolate_app_packages() == ["diffusers"]
        # optimum-quanto's own test (is_diffusers_available) now says no, and an import fails plainly.
        assert importlib.util.find_spec("diffusers") is None
        with pytest.raises(ImportError):
            import diffusers  # noqa: F401
        assert driver.isolate_app_packages() == []  # idempotent
    finally:
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_a_failed_step_reports_the_exception_not_the_noise_after_it() -> None:
    lines = ["Traceback (most recent call last):", '  File "driver.py", line 190, in load_quantized_transformer',
             "    from optimum import quanto", "ValueError: matplotlib.__spec__ is not set", " - ... skipped remainder",
             "nanobind: this is likely caused by a reference counting issue in the binding code.",
             "See https://nanobind.readthedocs.io/en/latest/refleaks.html"]  # fmt: skip (the R0b log's last lines)
    assert jobs.exception_line(lines) == "ValueError: matplotlib.__spec__ is not set"
    chained = ["Traceback (most recent call last):", "  x", "KeyError: 'a'", "", "During handling ...", "",
               "Traceback (most recent call last):", "  y", "RuntimeError: CUDA error: out of memory"]  # fmt: skip
    assert jobs.exception_line(chained) == "RuntimeError: CUDA error: out of memory"
    assert jobs.exception_line(["no traceback here"]) is None


def test_the_failed_step_message_names_the_import_error(tmp_path) -> None:
    def crash(child: FakeChild) -> None:
        if child.command == "preprocess":
            train_ok(child)
            return
        child._lines = ["Traceback (most recent call last):", "  File x", "ValueError: matplotlib.__spec__ is not set",
                        "See https://nanobind.readthedocs.io/en/latest/refleaks.html"]  # fmt: skip
        child.exit(1)

    rig = JobRig(tmp_path, script=crash)
    try:
        rig.runner.start(rig.actor())
        job = rig.wait()
        assert job["state"] == "failed"
        assert job["message"].startswith("Training failed while loading the model: the train step stopped (exit 1")
        assert "ValueError: matplotlib.__spec__ is not set" in job["message"] and "nanobind" not in job["message"]
    finally:
        rig.close()


def _build(settings, calls: list, probe=(0, "")):
    def run(args, env):
        calls.append(list(args))
        if "venv" in args:
            environment.venv_python(settings.training_venv_dir).parent.mkdir(parents=True, exist_ok=True)
            environment.venv_python(settings.training_venv_dir).write_bytes(b"")
            return 0, ""
        if args[-1] == "probe":
            code, out = probe
            return (0, environment.PROBE_MARK + json.dumps({"ltx-trainer": "1.6.2"}) + "\n") if code == 0 else probe
        return 0, ""

    return run


def test_the_environment_is_probed_again_when_only_the_apps_packages_change(tmp_path) -> None:
    settings = _clone(tmp_path)
    site = environment.site_packages(settings.venv_dir)
    site.mkdir(parents=True, exist_ok=True)
    (site / "torch-2.13.0.dist-info").mkdir()
    calls: list = []
    environment.ensure_environment(settings, run=_build(settings, calls), build=True)
    built = len(calls)
    assert environment.is_current(settings)
    (site / "diffusers-0.43.0.dist-info").mkdir()  # the app gained a package (L1c)
    assert not environment.is_current(settings)
    env = environment.ensure_environment(settings, run=_build(settings, calls))
    assert [c[-1] for c in calls[built:]] == ["probe"]  # nothing rebuilt: only the probe ran again
    assert env.stamp[environment.APP_PACKAGES_KEY] == environment.app_packages_digest(site)
    assert environment.is_current(settings)
    (site / "newer-1.0.dist-info").mkdir()
    noise = ("Traceback (most recent call last):\n  File x\nValueError: matplotlib.__spec__ is not set\n"
             "See https://nanobind.readthedocs.io/en/latest/refleaks.html\n")  # fmt: skip
    with pytest.raises(environment.TrainingEnvironmentError) as caught:
        environment.ensure_environment(settings, run=_build(settings, calls, probe=(1, noise)))
    assert "no longer works with the app's packages" in str(caught.value)
    assert "ValueError: matplotlib.__spec__ is not set" in str(caught.value) and "nanobind" not in str(caught.value)
    assert environment.venv_python(settings.training_venv_dir).is_file()  # the environment itself is kept


# --- the hand-off -------------------------------------------------------------------------------------------------


def test_the_handoff_measures_frees_and_checks_with_numbers() -> None:
    before = {"host_avail_gib": 15.2, "vram_used_gib": 9.4, "vram_total_gib": 31.8, "vram_free_gib": 22.4}
    after = {"host_avail_gib": 44.9, "vram_used_gib": 0.9, "vram_total_gib": 31.8, "vram_free_gib": 30.9}
    assert handoff.freed(before, after) == {"host_gib": 29.7, "vram_gib": 8.5}
    assert handoff.shortfall(after, 28.0, 9.0) is None
    assert "the GPU has 22.4 GiB free of 31.8 GiB" in handoff.shortfall(before, 28.0, 9.0)
    assert "4.0 GiB of RAM is available" in handoff.shortfall({**after, "host_avail_gib": 4.0}, 28.0, 9.0)
    assert handoff.shortfall({"host_avail_gib": None, "vram_free_gib": None}, 28.0, 9.0) is None  # unmeasured
    measured = handoff.measure(host=lambda: 40.0, gpu=lambda: (1.25, 31.84))
    assert measured == {"host_avail_gib": 40.0, "vram_used_gib": 1.25, "vram_total_gib": 31.84, "vram_free_gib": 30.59}
    assert handoff.measure(host=lambda: None, gpu=lambda: None)["vram_free_gib"] is None
    smi = type("Done", (), {"stdout": "1234, 32607\n"})()
    assert handoff.gpu_memory_gib(run=lambda *a, **k: smi) == (1.21, 31.84)
    assert handoff.gpu_memory_gib(run=lambda *a, **k: type("Done", (), {"stdout": ""})()) is None


def test_the_driver_checks_the_handoff_before_loading(tmp_path) -> None:
    events = driver.Events(tmp_path / "e.jsonl")
    row = driver.check_handoff("preprocess", events, mem_get_info=lambda: (int(30.5 * 2**30), int(31.84 * 2**30)),
                               host=lambda: 41.0)  # fmt: skip
    assert row["ok"] and row["vram_free_gib"] == 30.5 and row["need_vram_gib"] == recipe.HANDOFF_VRAM_FREE_GIB
    with pytest.raises(driver.HandoffRefused, match="the GPU has 12.0 GiB free"):
        driver.check_handoff("train", events, mem_get_info=lambda: (12 * 2**30, int(31.84 * 2**30)), host=lambda: 41.0)
    lines = [json.loads(x) for x in (tmp_path / "e.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(x["event"], x["phase"], x["ok"]) for x in lines] == [("handoff", "preprocess", True),
                                                                   ("handoff", "train", False)]  # fmt: skip


def test_the_job_records_the_handoff_and_the_drivers_checks(tmp_path) -> None:
    rig = JobRig(tmp_path)
    readings = iter([{"host_avail_gib": 15.2, "vram_used_gib": 9.4, "vram_total_gib": 31.8, "vram_free_gib": 22.4},
                     {"host_avail_gib": 44.9, "vram_used_gib": 0.9, "vram_total_gib": 31.8, "vram_free_gib": 30.9}])
    rig.measure = lambda: next(readings)
    rig.runner = rig.make_runner()
    rig.host.stop_renderer = lambda: rig.host.calls.append("stop") or {"klein_released": True, "worker_state": "stopped"}
    try:
        rig.runner.start(rig.actor())
        job = rig.wait()
        assert job["state"] == "done", job
        hand = job["stats"]["handoff"]
        assert hand["freed"] == {"host_gib": 29.7, "vram_gib": 8.5}
        assert hand["released"] == {"klein_released": True, "worker_state": "stopped"}
        assert hand["need"] == {"vram_free_gib": 28.0, "host_avail_gib": 9.0}
        assert [(d["phase"], d["ok"]) for d in hand["driver"]] == [("preprocess", True), ("train", True)]
    finally:
        rig.close()


def test_a_gpu_that_stays_full_after_the_stop_refuses_the_training_and_restarts_rendering(tmp_path) -> None:
    rig = JobRig(tmp_path)
    rig.measure = lambda: {"host_avail_gib": 40.0, "vram_used_gib": 14.0, "vram_total_gib": 31.8, "vram_free_gib": 17.8}
    rig.runner = rig.make_runner()
    try:
        rig.runner.start(rig.actor())
        job = rig.wait()
        assert job["state"] == "failed" and rig.children == []  # the trainer never started
        assert "not enough memory for the trainer: the GPU has 17.8 GiB free of 31.8 GiB" in job["message"]
        assert rig.host.calls == ["pause", "stop", "reload", "resume"]
    finally:
        rig.close()


def test_the_drivers_own_refusal_is_the_jobs_message(tmp_path) -> None:
    def refused(child: FakeChild) -> None:
        child.emit("handoff", phase="preprocess", vram_free_gib=12.0, vram_total_gib=31.8, host_avail_gib=40.0,
                   need_vram_gib=28.0, need_host_gib=9.0, ok=False,
                   reason="the GPU has 12.0 GiB free of 31.8 GiB; training needs 28 GiB")  # fmt: skip
        child.exit(1)

    rig = JobRig(tmp_path, script=refused)
    try:
        rig.runner.start(rig.actor())
        job = rig.wait()
        assert job["state"] == "failed"
        assert job["message"] == ("Training failed while encoding the photos: not enough memory for the trainer: the GPU "
                                  "has 12.0 GiB free of 31.8 GiB; training needs 28 GiB")  # fmt: skip
    finally:
        rig.close()


@pytest.fixture
def early_site(tmp_path):  # noqa: ANN001, ANN201
    s = EarlySite(tmp_path)
    yield s
    if s.runtime is not None:
        s.runtime.close()


def _stoppable(site: EarlySite) -> None:
    renderer = site.renderer

    def stop() -> None:
        site.log.append(("stop", renderer.running))
        renderer.running = None

    def start(*, switch: bool = False) -> None:
        site.log.append(("start", switch))
        renderer.running = GPU

    renderer.stop, renderer.start = stop, start


def test_nothing_loads_on_the_gpu_while_a_training_holds_it(early_site: EarlySite) -> None:
    rt = early_site.start()
    _stoppable(early_site)
    early_site.published(rt.submit_seed(early_site.image, SEED))
    rt.prepare_next_scene(True, hold=True, size=(576, 320))  # klein preloaded for the next scene
    rt.wait_until(lambda _snap: bool(early_site.stills.preloads), TIMEOUT)
    rt.wait_prepared(TIMEOUT)
    rt.pause_renders("Ada's LoRA trains")
    released = rt.stop_renderer()
    assert released["klein_released"] is True and released["early_work_idle"] is True
    assert not early_site.stills.resident and early_site.renderer.running is None
    mark = len(early_site.log)
    # While it trains: the user opens the panel, chooses Ingredients and Hold.
    rt.set_identity_hold(True, "ingredients")
    rt.prepare_next_scene(True, hold=True, size=(768, 448))
    assert early_site.log[mark:] == []  # no switch, no klein, no worker start
    assert rt._prepare_blockers() == ("paused", "paused")
    # The training ends: the models are selected again and rendering resumes. W18: no worker starts, so the outstanding
    # early work has no worker to switch and klein waits for the worker the next render starts.
    rt.reload_models()
    rt.resume_renders()
    rt.wait_prepared(TIMEOUT)
    assert early_site.log[mark:] == [] and early_site.renderer.running is None
    assert rt._prepare_blockers()[1] == "no ready worker"


def test_early_work_in_flight_ends_before_the_worker_is_stopped(early_site: EarlySite) -> None:
    rt = early_site.start()
    _stoppable(early_site)
    early_site.published(rt.submit_seed(early_site.image, SEED))
    early_site.renderer.gate = (threading.Event(), threading.Event())
    rt.set_identity_hold(True, "ingredients")  # an early switch starts and is held mid-way
    assert early_site.renderer.gate[0].wait(TIMEOUT)
    rt.pause_renders("Ada's LoRA trains")
    done = threading.Event()
    box: dict = {}

    def hand_off() -> None:
        box["released"] = rt.stop_renderer()
        done.set()

    threading.Thread(target=hand_off, daemon=True).start()
    assert not done.wait(0.3)  # the stop waits for the switch in flight (it would otherwise start a worker after it)
    early_site.renderer.gate[1].set()
    assert done.wait(TIMEOUT)
    kinds = [entry[0] for entry in early_site.log]
    assert kinds.index("switch") < kinds.index("stop") and box["released"]["early_work_idle"] is True
    assert early_site.renderer.running is None


# --- the result ---------------------------------------------------------------------------------------------------


def test_the_result_is_saved_with_the_lora_and_removed_with_it(tmp_path) -> None:
    rig = JobRig(tmp_path)
    try:
        aid = rig.actor()
        trigger = rig.cast.rows.actor(aid)["trigger"]
        rig.runner.start(aid)
        job = rig.wait()
        assert job["state"] == "done", job
        lora = "ada-0001"
        folder = rig.settings.training_dir / export.RESULTS / lora
        assert sorted(p.name for p in folder.iterdir()) == ["result.json", "step-00000.mp4", "step-00006.mp4"]
        result = export.read_result(rig.settings.training_dir, lora)
        assert result["lora_id"] == lora and result["steps"] == 6 and len(result["loss"]) == 6
        assert [s["step"] for s in result["samples"]] == [0, 6]
        assert result["comparison"] == {"prompt": recipe.sample_prompt(trigger), "seed": 42, "width": 576,
                                        "height": 320, "frames": 25, "without": "step-00000.mp4", "without_step": 0,
                                        "with": "step-00006.mp4", "with_step": 6}  # fmt: skip
        assert result["added_s"] == 15.5  # the prompt caching 12.5 s + two samples of 1.5 s
        assert job["stats"]["samples_added_s"] == 15.5 and job["stats"]["validation_setup_s"] == 12.5
        view = rig.runner.result_view(aid, lora)

        def tagged(name: str) -> str:  # post-S13 MC1: a sample's URL carries its content tag (the LoRA id may recur)
            return f"/training/results/{lora}/{name}?v={hashlib.sha256((folder / name).read_bytes()).hexdigest()[:16]}"

        assert view["comparison"]["without_url"] == tagged("step-00000.mp4")
        assert [s["url"] for s in view["samples"]] == [tagged(f"step-0000{n}.mp4") for n in (0, 6)]
        assert rig.runner.result_view(aid, None) is None and rig.runner.result_view(aid, "ben-v1") is None
        assert export.result_file(rig.settings.training_dir, lora, "step-00006.mp4") == folder / "step-00006.mp4"
        for name in ("result.json", "../result.json", "step-00003.mp4", "step-00006.mp4.tmp"):
            assert export.result_file(rig.settings.training_dir, lora, name) is None
        # Train again: the new LoRA has its own result; the retired one keeps its own.
        rig.runner.start(aid)
        assert rig.wait()["lora_id"] == "ada-0002"
        assert export.read_result(rig.settings.training_dir, "ada-0002") is not None and folder.is_dir()
        # Removed with the LoRA: a withdrawn export, and the actor's LoRAs purged at the next start.
        export.withdraw(rig.settings.trained_lora_dir, rig.settings.training_dir, "ada-0002")
        assert not (rig.settings.training_dir / export.RESULTS / "ada-0002").exists()
        export.schedule_removal(rig.settings.training_dir, aid)
        export.purge_scheduled(rig.settings.training_dir, rig.settings.trained_lora_dir)
        assert not folder.exists()
    finally:
        rig.close()


def test_the_cast_shows_the_result_and_serves_only_its_samples(tmp_path) -> None:
    rig = TrainRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = _ready_actor(c)["actor_id"]
        assert c.post(f"/api/cast/actors/{aid}/train").status_code == 202
        view = _wait_job(c)
        actor = next(a for a in view["actors"] if a["actor_id"] == aid)
        result = actor["training_result"]
        assert result["lora_id"] == "ada-0001" and result["steps"] == 6 and len(result["loss"]) == 6
        assert result["comparison"]["with_step"] == 6 and result["model"] == "LTX-2.5 dev"
        clip = c.get(result["comparison"]["with_url"])
        assert clip.status_code == 200 and clip.headers["content-type"] == "video/mp4" and clip.content[4:8] == b"ftyp"
        # Post-S13 MC1: immutable only under the tag of exactly these bytes; untagged: revalidated; another tag: 404.
        sha = hashlib.sha256(clip.content).hexdigest()
        assert result["comparison"]["with_url"].endswith(f"?v={sha[:16]}")
        assert clip.headers["cache-control"] == "private, max-age=31536000, immutable" and clip.headers["etag"] == f'"{sha}"'
        plain = result["comparison"]["with_url"].split("?")[0]
        untagged = c.get(plain)
        assert untagged.status_code == 200 and untagged.headers["cache-control"] == "no-cache"
        assert c.get(plain, headers={"If-None-Match": f'"{sha}"'}).status_code == 304
        assert c.get(f"{plain}?v={'0' * 16}").status_code == 404 and c.get(f"{plain}?v=nothex").status_code == 404
        for bad in (f"/training/results/ada-0001/result.json", f"/training/results/ada-0001/step-00003.mp4",
                    "/training/results/ben-v1/step-00000.mp4", f"/training/results/{aid}-9/step-00000.mp4"):
            assert c.get(bad).status_code == 404, bad
