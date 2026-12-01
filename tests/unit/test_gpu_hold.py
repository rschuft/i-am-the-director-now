"""An exclusive GPU job (a training, Generate, Fit) holds the GPU lane itself, from its grant until it gives the GPU
back (ADR 0023). The order of each race is set with events; the safe outcome is what is asserted: no model is loaded
while a job's child may be there, and no child starts beside a loaded model."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from i_am_the_director_now.application.runtime_gpu import GpuWork

from .gpu_hold_site import KINDS, TIMEOUT, Site, make_site, until  # noqa: F401 - a fixture
from .test_memory_budget import Host, _owner
from .test_start_images import _runner
from .test_training import JobRig

# --- the gaps (written before the fix) -----------------------------------------------------------------------------


@KINDS
def test_a_scene_start_that_was_checked_first_never_loads_the_worker_beside_a_job(make_site, kind) -> None:  # noqa: F811
    """The scene start passes its check and prepares its picture; then the job takes the GPU; then the scene goes on."""
    site: Site = make_site()
    rt, media = site.rt, site.scene.media
    preparing, go, real = threading.Event(), threading.Event(), media.normalize_upload

    def normalize(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        preparing.set()
        assert go.wait(TIMEOUT)
        return real(*args, **kw)

    media.normalize_upload = normalize
    out: list = []

    def start() -> None:
        try:
            out.append(rt.submit_seed(site.scene.image, "she smiles", direct=True))
        except Exception as exc:  # noqa: BLE001 - which of the two goes first is not the point here
            out.append(exc)

    scene = threading.Thread(target=start, daemon=True)
    scene.start()
    assert preparing.wait(TIMEOUT)
    try:
        site.begin(kind)
        until(lambda: site.spawned.is_set() or not site.runner(kind).running, "the job did not move")
    except ValueError:
        pass  # refused at once: a scene is being started
    go.set()
    scene.join(TIMEOUT)
    if isinstance(out[0], int):
        rt.wait_until(lambda snap: snap.active is None and not snap.director_busy, TIMEOUT)
    assert site.unsafe == []


@KINDS
def test_a_preload_past_its_check_never_loads_klein_beside_a_job(make_site, kind) -> None:  # noqa: F811
    """The preload passes its check and scans for its model; then the job takes the GPU; then the preload goes on."""
    site: Site = make_site()
    site.worker.bundle = "a ready worker"
    site.klein.scan_gate = threading.Event()
    site.rt.prepare_keyframe_edit((768, 448))
    assert site.klein.scanning.wait(TIMEOUT)
    site.begin(kind)
    assert site.moved.wait(TIMEOUT)  # its child started, or it waits for the GPU
    site.klein.scan_gate.set()
    until(lambda: site.rt.prepared, "the preload did not end")  # its own record, made when it has ended
    assert site.spawned.wait(TIMEOUT)
    assert site.unsafe == [] and not site.klein.loaded
    site.runner(kind).cancel()
    assert site.ended(kind)["state"] == "cancelled"


def test_whether_a_runner_runs_is_told_while_its_lock_is_held(make_site) -> None:  # noqa: F811
    site: Site = make_site()
    for runner in (site.train.runner, site.images):
        told: list[bool] = []
        asker = threading.Thread(target=lambda: told.append(runner.running), daemon=True)  # noqa: B023
        with runner._lock:  # noqa: SLF001
            asker.start()
            asker.join(5.0)
            assert told == [False]


def test_train_and_generate_pressed_together_never_block_each_other(tmp_path) -> None:
    """Each runner asks the one rule under its own lock, and the rule reads whether the other runs."""
    (tmp_path / "train").mkdir()
    rig = JobRig(tmp_path / "train")
    images, _ = _runner(tmp_path / "images")
    host = Host(None)
    host.training, host.start_images = rig.runner, images
    host.snapshot = lambda: SimpleNamespace(active=None, pending_revision=None, director_busy=False, queued_revisions=())
    owner = _owner(host)
    both, answers = threading.Barrier(2), []

    def press(runner, work) -> None:  # noqa: ANN001
        with runner._lock:  # noqa: SLF001 - as start() holds it while it asks
            both.wait(TIMEOUT)
            answers.append(owner.refusal(work))

    threads = [threading.Thread(target=press, args=args, daemon=True)
               for args in ((rig.runner, GpuWork.TRAINING), (images, GpuWork.START_IMAGE))]  # fmt: skip
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5.0)  # bounded: blocked threads are daemons
    assert answers == [None, None]
    rig.close()
