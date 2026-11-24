"""Real worker child + protocol end to end with the test-only fake pipeline (no torch, no weights).

Each test starts the actual ``python -I -m i_am_the_director_now.inference.worker`` through
the client and ``childproc`` (windowless, below-normal priority, kill-on-close job) and
checks that every launched process is gone afterwards.
"""

import ctypes
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from i_am_the_director_now.childproc import BELOW_NORMAL_PRIORITY_CLASS, ManagedChild
from i_am_the_director_now.inference import protocol, recipe
from i_am_the_director_now.inference.client import (
    WORKER_MODULE,
    GpuWorkerClient,
    WorkerConfig,
    WorkerCrashed,
    WorkerJobError,
    WorkerTimeout,
    WorkerUnavailable,
    worker_environment,
)
from i_am_the_director_now.inference.fake_pipeline import FAKE_ENV, FAKE_OUTPUT_NAME, FAKE_STARTUP_ENV
from i_am_the_director_now.inference.protocol import ErrorMessage, Ready, RenderRequest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects and process APIs")

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
FAKE_BUNDLE = "fake-ltx@000000000000"
NO_WINDOW = 0x08000000


def _alive(pid: int) -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
        capture_output=True, text=True, creationflags=NO_WINDOW, check=True,
    ).stdout  # fmt: skip
    return f'"{pid}"' in out


def _gone(pids, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    idle = threading.Event()
    while any(_alive(p) for p in pids):
        if time.monotonic() > deadline:
            return False
        idle.wait(0.1)  # polling an external process table until a deadline
    return True


def _priority_class(pid: int) -> int:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    k32.GetPriorityClass.argtypes = (ctypes.c_void_p,)
    k32.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    assert handle, ctypes.get_last_error()
    try:
        return k32.GetPriorityClass(handle)
    finally:
        k32.CloseHandle(handle)


class Harness:
    def __init__(self, root: Path, **cfg) -> None:
        self.root = root
        self.media = root / "media"
        self.media.mkdir()
        shutil.copy(IMAGES / "portrait.jpg", self.media / "opening.jpg")
        shutil.copy(IMAGES / "person_beside_table.jpg", self.media / "anchor_0001.jpg")
        env = (("IATDN_GPU_WORKER_FAKE", "1"),) + tuple(cfg.pop("env", ()))
        self.client = GpuWorkerClient(
            WorkerConfig(
                allow_roots=(self.media,), cwd=root, ready_timeout_s=cfg.pop("ready_timeout_s", 60.0),
                log_file=root / "gpu-worker.log", extra_env=env, **cfg,
            ),
            bundle_probe=lambda: FAKE_BUNDLE,
        )  # fmt: skip
        self.pids: set[int] = set()
        self._jobs = 0

    def track(self) -> None:
        status = self.client.status()
        for pid in (status.pid, status.worker_pid):
            if pid:
                self.pids.add(pid)

    def request(self, mode: str = "continuation", prompt: str = "The person sets the table.") -> RenderRequest:
        self._jobs += 1
        job = f"job_{self._jobs:04d}"
        out = self.media / "staging" / job
        out.mkdir(parents=True)
        common = dict(job_id=job, revision=self._jobs, model_bundle_id=FAKE_BUNDLE, prompt=prompt, seed=self._jobs,
                      output_dir=os.path.realpath(out))  # fmt: skip
        if mode == "seeded_opening":
            return RenderRequest.seeded_opening(
                image_path=os.path.realpath(self.media / "opening.jpg"), **common
            )
        return RenderRequest.continuation(anchor_path=os.path.realpath(self.media / "anchor_0001.jpg"), **common)

    def render(self, request: RenderRequest, timeout_s: float = 30.0, **kw):
        try:
            return self.client.render(request, timeout_s=timeout_s, **kw)
        finally:
            self.track()


@pytest.fixture
def harness(tmp_path):
    h = Harness(tmp_path)
    try:
        yield h
    finally:
        h.track()
        h.client.stop()
        assert _gone(h.pids), f"leftover worker processes: {[p for p in h.pids if _alive(p)]}"


def test_round_trip_same_resident_worker_for_opening_and_continuation(harness) -> None:
    progress: list[tuple] = []
    opening = harness.render(harness.request("seeded_opening"),
                             on_progress=lambda p: progress.append((p.phase, p.step, p.steps)))  # fmt: skip
    status = harness.client.status()
    assert status.ready and status.generation == 1 and status.fake
    cont = harness.render(harness.request("continuation"))
    # Each phase once, and inside diffusion every denoising step of the distilled schedule (post-S13 D-ui).
    steps = [("diffusion", n, 11) for n in range(1, 12)]
    assert progress == [("accepted", None, None), ("conditioning", None, None), ("diffusion", None, None), *steps,
                        ("decode", None, None), ("encode", None, None)]  # fmt: skip
    assert opening.worker_pid == cont.worker_pid == status.worker_pid
    assert [r.jobs_completed for r in (opening, cont)] == [1, 2]
    assert {r.load_count for r in (opening, cont)} == {1}
    assert (opening.mode, cont.mode) == ("seeded_opening", "continuation")
    for done in (opening, cont):
        assert done.media_format == protocol.MEDIA_FORMAT_FAKE and Path(done.media_path).name == FAKE_OUTPUT_NAME
        assert Path(done.media_path).is_file()
        assert (done.width, done.height, done.stage1_width, done.stage1_height) == (768, 448, 384, 224)
        assert (done.fps, done.frames) == (24, 288) and set(done.timings) == set(protocol.TIMING_KEYS)  # 12 s published
    final = harness.client.status()
    assert final.generation == 1 and final.restarts == 0 and final.jobs_completed == 2
    assert final.last_timings is not None and final.last_job_id == "job_0002"
    # Stray library output went to the stderr log, never into the protocol stream.
    tail = "\n".join(harness.client.log_tail())
    assert "stray print() to stdout" in tail and "stray write to fd 1" in tail
    # Windowless children run below normal priority (inherited by the venv launcher's child).
    assert _priority_class(final.pid) == BELOW_NORMAL_PRIORITY_CLASS
    assert _priority_class(final.worker_pid) == BELOW_NORMAL_PRIORITY_CLASS


def test_recoverable_oom_keeps_the_worker(harness) -> None:
    first = harness.render(harness.request())
    with pytest.raises(WorkerJobError) as err:
        harness.render(harness.request(prompt="[fake:oom] a big scene"))
    assert err.value.code == "OOM" and not err.value.fatal
    after = harness.render(harness.request())
    assert after.worker_pid == first.worker_pid and harness.client.status().generation == 1


def test_bad_request_is_rejected_and_worker_survives(harness, tmp_path) -> None:
    first = harness.render(harness.request())
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.copy(IMAGES / "portrait.jpg", outside / "x.jpg")
    request = harness.request()
    escaping = RenderRequest.continuation(
        anchor_path=os.path.realpath(outside / "x.jpg"), job_id="job_out", revision=9,
        model_bundle_id=FAKE_BUNDLE, prompt="p", seed=1, output_dir=request.output_dir,
    )  # fmt: skip
    missing = RenderRequest.continuation(
        anchor_path=os.path.realpath(harness.media / "nope.png"), job_id="job_missing", revision=9,
        model_bundle_id=FAKE_BUNDLE, prompt="p", seed=1, output_dir=request.output_dir,
    )  # fmt: skip
    for bad in (escaping, missing):
        with pytest.raises(WorkerJobError) as err:
            harness.render(bad)
        assert err.value.code == "BAD_REQUEST" and not err.value.fatal
    assert harness.render(harness.request()).worker_pid == first.worker_pid


def test_a_motion_prefix_crosses_the_pipe_and_its_frames_are_dropped(harness, tmp_path) -> None:
    tail = harness.media / "published" / "e0001-r000001-opening" / "action.mp4"
    tail.parent.mkdir(parents=True)
    tail.write_bytes(b"the previous action")
    base = harness.request()
    prefix = protocol.MotionPrefix(os.path.realpath(tail), 263, 24, 1.0)
    with_prefix = dataclasses.replace(base, frames=recipe.CONTINUATION_RENDER_FRAMES, prefix=prefix)
    done = harness.render(with_prefix)
    assert done.frames == recipe.SEGMENT_FRAMES and abs(done.duration_s - 12.0) < 1e-5
    sent = json.loads(Path(done.media_path).read_text(encoding="utf-8"))["request"]
    assert sent["prefix"] == prefix.to_json() and sent["conditioning"] == [base.conditioning[0].to_json()]
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"not managed media")
    for path in (os.path.realpath(outside), os.path.realpath(tail.with_name("gone.mp4"))):
        bad = dataclasses.replace(harness.request(), frames=recipe.CONTINUATION_RENDER_FRAMES,
                                  prefix=protocol.MotionPrefix(path, 263, 24, 1.0))  # fmt: skip
        with pytest.raises(WorkerJobError) as err:
            harness.render(bad)
        assert err.value.code == "BAD_REQUEST" and "motion prefix" in str(err.value)
    assert harness.render(harness.request()).frames == recipe.SEGMENT_FRAMES


def test_reference_images_cross_the_pipe_and_are_ignored(harness) -> None:
    """Post-S13 I4: the optional ``references`` key is accepted and ignored (no reference adapter); the worker
    log never holds a label."""
    uploads = harness.media / "uploads"
    uploads.mkdir()
    shutil.copy(IMAGES / "portrait.jpg", uploads / "upload_0000000000000001.jpg")
    items = (protocol.ReferenceInput(os.path.realpath(uploads / "upload_0000000000000001.jpg"), "subject",
                                     "Zebulon Quarry", 1),)  # fmt: skip
    plain = harness.render(harness.request())
    request = dataclasses.replace(harness.request(), references=items)
    done = harness.render(request)
    sent = json.loads(Path(done.media_path).read_text(encoding="utf-8"))["request"]
    assert sent["references"] == [items[0].to_json()]  # it arrived as sent
    assert (done.width, done.height, done.fps, done.frames, done.media_format) == (
        plain.width, plain.height, plain.fps, plain.frames, plain.media_format)  # fmt: skip
    assert done.worker_pid == plain.worker_pid  # the same resident worker; nothing changed for the render
    # A missing reference image is not checked either: the key is ignored entirely in this build.
    gone = (protocol.ReferenceInput(os.path.realpath(uploads / "upload_00000000000000ff.png"), "subject", "Gone", 1),)
    assert harness.render(dataclasses.replace(harness.request(), references=gone)).frames == done.frames
    assert "Zebulon" not in "\n".join(harness.client.log_tail())


def test_a_tone_hold_crosses_the_pipe_and_its_report_comes_back(harness) -> None:
    """Post-S13 T1: ``tone_hold`` reaches the worker as sent and ``complete`` carries the engine's report;
    without the key, ``complete`` has no ``tone`` (the message it always was)."""
    from i_am_the_director_now.media.tone import ToneStats

    plain = harness.render(harness.request())
    assert plain.tone is None
    anchor = ToneStats(50.0, 1.0, 2.0, 20.0, 3.0, 4.0, 20.0, 50.0, 80.0)
    done = harness.render(dataclasses.replace(harness.request(), tone_hold=protocol.ToneHold(anchor)))
    sent = json.loads(Path(done.media_path).read_text(encoding="utf-8"))["request"]
    assert sent["tone_hold"] == {"anchor": anchor.to_json()}
    assert done.tone == {"fake": True, "anchor": anchor.to_json()} and done.worker_pid == plain.worker_pid


def test_a_reference_guide_crosses_the_pipe_and_its_image_is_checked(harness, tmp_path) -> None:
    reference = harness.media / "published" / "e0001-r000001-anchor" / "anchor.png"
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_bytes(b"\x89PNG\r\n\x1a\nthe scene's reference frame")
    base = harness.request()
    guide = protocol.Conditioning(os.path.realpath(reference), recipe.REFERENCE_GUIDE_FRAME_IDX, "guide",
                                  recipe.REFERENCE_GUIDE_STRENGTH)  # fmt: skip
    done = harness.render(dataclasses.replace(base, conditioning=(base.conditioning[0], guide)))
    assert done.frames == recipe.SEGMENT_FRAMES  # the guide is never an output frame
    sent = json.loads(Path(done.media_path).read_text(encoding="utf-8"))["request"]
    assert sent["conditioning"] == [base.conditioning[0].to_json(), guide.to_json()]
    missing = dataclasses.replace(guide, path=os.path.realpath(reference.with_name("gone.png")))
    with pytest.raises(WorkerJobError) as err:
        harness.render(dataclasses.replace(base, conditioning=(base.conditioning[0], missing)))
    assert err.value.code == "BAD_REQUEST" and "conditioning image" in str(err.value)


def test_crash_mid_job_restarts_with_new_generation(harness) -> None:
    first = harness.render(harness.request())
    old = harness.client.status()
    with pytest.raises(WorkerCrashed, match=r"exit 17 \(0x00000011\)"):
        harness.render(harness.request(prompt="[fake:crash] boom"))
    crashed = harness.client.status()
    assert crashed.state == "crashed" and not crashed.ready and crashed.last_exit_code == 17
    assert _gone([old.pid, old.worker_pid])
    second = harness.render(harness.request())
    new = harness.client.status()
    assert new.generation == old.generation + 1 == 2 and new.restarts == 1
    assert second.worker_pid != first.worker_pid and second.jobs_completed == 1


def test_a_crash_records_the_workers_traceback_and_the_log_keeps_every_generation(harness) -> None:
    harness.render(harness.request())
    with pytest.raises(WorkerCrashed) as err:
        harness.render(harness.request(prompt="[fake:uncaught] boom"))
    message = str(err.value)
    assert "exit 1 (0x00000001)" in message and "without a Python traceback" not in message
    report = message.split("worker stderr:\n", 1)[1]
    assert report.startswith("Traceback (most recent call last)"), message  # the report, not the log tail before it
    assert "FakeUncaught: fake failure the worker cannot catch" in report
    assert harness.client.status().last_error.startswith("GPU worker failed during job_0002 (worker exited, exit 1")
    harness.render(harness.request())  # generation 2 appends to the same log
    log = (harness.root / "gpu-worker.log").read_text(encoding="utf-8")
    assert log.count(" started (") == 2 and "FakeUncaught: fake failure" in log
    assert log.index("FakeUncaught: fake failure") < log.rindex(" started (")


def test_fatal_device_error_ends_the_generation(harness) -> None:
    first = harness.render(harness.request())
    with pytest.raises(WorkerJobError) as err:
        harness.render(harness.request(prompt="[fake:fatal] context lost"))
    assert err.value.code == "CUDA_FATAL" and err.value.fatal
    status = harness.client.status()
    assert status.state == "crashed" and status.last_exit_code == 4
    second = harness.render(harness.request())
    assert second.worker_pid != first.worker_pid and harness.client.status().generation == 2


def test_job_timeout_terminates_and_restarts(harness) -> None:
    harness.render(harness.request())
    old = harness.client.status()
    with pytest.raises(WorkerTimeout):
        harness.render(harness.request(prompt="[fake:hang] forever"), timeout_s=2.0)
    assert _gone([old.pid, old.worker_pid])
    again = harness.render(harness.request())
    assert again.worker_pid != old.worker_pid and harness.client.status().generation == 2


@pytest.mark.parametrize(("startup", "match"), [("hang", "not ready within"), ("fail", "CUDA_UNAVAILABLE")])
def test_startup_failures_leave_nothing_behind(tmp_path, startup, match) -> None:
    h = Harness(tmp_path, env=((FAKE_STARTUP_ENV, startup),), ready_timeout_s=5.0)
    spawned: list[ManagedChild] = []
    real_spawn = h.client._spawn
    h.client._spawn = lambda *a, **k: spawned.append(real_spawn(*a, **k)) or spawned[-1]
    errors: list[BaseException] = []

    def start() -> None:
        try:
            h.client.start()
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    starter = threading.Thread(target=start)
    starter.start()
    if startup == "hang":  # status stays responsive while a worker is loading
        deadline = time.monotonic() + 4.0
        idle = threading.Event()
        while not spawned and time.monotonic() < deadline:
            idle.wait(0.05)
        began = time.monotonic()
        status = h.client.status()
        assert time.monotonic() - began < 1.0 and status.state == "starting" and not status.ready
    starter.join(30)
    assert len(errors) == 1 and isinstance(errors[0], WorkerUnavailable) and match in str(errors[0])
    assert len(spawned) == 1 and _gone([spawned[0].pid])
    status = h.client.status()
    assert status.state == "failed" and not status.ready and status.generation == 0


def test_worker_rejects_malformed_lines_and_shuts_down_cleanly(tmp_path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    cfg = WorkerConfig(allow_roots=(media,), cwd=tmp_path, extra_env=((FAKE_ENV, "1"),))
    args = [sys.executable, "-I", "-m", WORKER_MODULE, "--generation", "3", "--bundle-id", FAKE_BUNDLE,
            "--allow-root", os.path.realpath(media)]  # fmt: skip
    child = ManagedChild(args, env=worker_environment(cfg), cwd=tmp_path, protocol_pipes=True)
    try:
        ready = protocol.decode_worker_message(child.stdout.readline())
        assert isinstance(ready, Ready) and ready.generation == 3 and ready.fake and ready.cuda_init_count == 0
        for line in (b"not json\n", b'{"protocol":2,"type":"render","job_id":"job_v2"}\n',
                     b"{" + b"x" * (protocol.MAX_LINE_BYTES + 10) + b"}\n"):  # fmt: skip
            child.stdin.write(line)
            child.stdin.flush()
            reply = protocol.decode_worker_message(child.stdout.readline())
            assert isinstance(reply, ErrorMessage) and reply.code == "BAD_REQUEST" and not reply.fatal
        assert reply.job_id is None
        child.stdin.write(protocol.encode(protocol.ShutdownRequest()))
        child.stdin.flush()
        assert child.wait(15) == 0
    finally:
        child.terminate_tree()
    assert _gone([child.pid, ready.worker_pid])


def test_stop_during_a_slow_start_kills_the_worker_at_once(tmp_path) -> None:
    """An app stopped while its worker is still loading must not wait out the shutdown timeout."""
    h = Harness(tmp_path, env=((FAKE_STARTUP_ENV, "hang"),), ready_timeout_s=120.0, shutdown_timeout_s=60.0)
    spawned: list[ManagedChild] = []
    real_spawn = h.client._spawn
    h.client._spawn = lambda *a, **k: spawned.append(real_spawn(*a, **k)) or spawned[-1]
    errors: list[BaseException] = []
    starter = threading.Thread(target=lambda: _capture(h.client.start, errors))
    starter.start()
    deadline = time.monotonic() + 30.0
    idle = threading.Event()
    while not spawned and time.monotonic() < deadline:
        idle.wait(0.05)  # until the child exists
    assert spawned and h.client.status().state == "starting"
    began = time.monotonic()
    h.client.stop()
    stopped_in = time.monotonic() - began
    starter.join(30)
    assert not starter.is_alive() and stopped_in < 15.0, stopped_in
    assert len(errors) == 1 and isinstance(errors[0], WorkerUnavailable)
    assert h.client.status().state == "stopped"  # not overwritten by the failed start
    assert _gone([spawned[0].pid])


def _capture(fn, errors: list) -> None:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001 - asserted by the caller
        errors.append(exc)


ADAPTER_SHA = "7cf982168d4f77f44b02943fb458f937f90c89335dcf7cf71b2f425e78bab713"


@pytest.mark.parametrize("held", [None, "licon-msr-v2"])
def test_a_reference_adapter_request_needs_that_adapter_and_its_images(tmp_path, held) -> None:
    """Post-S13 I5: ``reference_adapter`` is refused unless the worker holds exactly that adapter; then the
    references are checked like conditioning images."""
    env = () if held is None else (("IATDN_GPU_WORKER_FAKE_ADAPTER", f"{held}@{ADAPTER_SHA}"),)
    h = Harness(tmp_path, env=env)
    try:
        uploads = h.media / "uploads"
        uploads.mkdir()
        shutil.copy(IMAGES / "portrait.jpg", uploads / "upload_0000000000000001.jpg")
        items = (protocol.ReferenceInput(os.path.realpath(uploads / "upload_0000000000000001.jpg"), "subject", "A", 1),)
        adapter = protocol.ReferenceAdapterRef("licon-msr-v2", ADAPTER_SHA)
        request = dataclasses.replace(h.request(), references=items, reference_adapter=adapter)
        if held is None:
            with pytest.raises(WorkerJobError) as err:
                h.render(request)
            assert err.value.code == "BAD_REQUEST" and "loaded none" in str(err.value)
            return
        done = h.render(request)
        sent = json.loads(Path(done.media_path).read_text(encoding="utf-8"))["request"]
        assert sent["reference_adapter"] == adapter.to_json() and done.frames == recipe.SEGMENT_FRAMES
        gone = (protocol.ReferenceInput(os.path.realpath(uploads / "upload_00000000000000ff.png"), "subject", "G", 1),)
        with pytest.raises(WorkerJobError) as err:
            h.render(dataclasses.replace(h.request(), references=gone, reference_adapter=adapter))
        assert err.value.code == "BAD_REQUEST" and "reference image" in str(err.value)
    finally:
        h.track()
        h.client.stop()
        assert _gone(h.pids)


def test_switch_to_stops_the_worker_before_starting_the_scenes_bundle(tmp_path) -> None:
    """Post-S13 I8: a scene's bundle is switched to before its first render: the running worker is shut down (gone)
    before the worker for the other bundle starts; never two workers; not a crash restart; a no-op for the same one."""
    official = "ltx25-distilled@0ff1c1a10000"
    h = Harness(tmp_path)
    h.client = GpuWorkerClient(
        dataclasses.replace(h.client.cfg), bundle_probe=lambda: FAKE_BUNDLE,
        variants={FAKE_BUNDLE: (("IATDN_REFERENCE_ADAPTER", "0"),), official: (("IATDN_REFERENCE_ADAPTER", "ingredients"),)},
    )  # fmt: skip
    try:
        assert h.client.serving() is None
        first = h.render(h.request())
        assert h.client.serving() == FAKE_BUNDLE
        old = {first.worker_pid, h.client.status().pid}
        ready = h.client.switch_to(official)
        assert _gone(old, timeout_s=0.5)  # the old worker tree was gone before switch_to returned the new one
        h.track()
        assert ready.model_bundle_id == official == h.client.serving()
        again = h.client.switch_to(official)  # already serving it: nothing restarts
        assert again.worker_pid == ready.worker_pid
        done = h.render(dataclasses.replace(h.request(), model_bundle_id=official))
        assert done.worker_pid == ready.worker_pid and done.model_bundle_id == official
        assert h.client.switches == 1 and h.client.status().restarts == 0 and h.client.generation == 2
    finally:
        h.track()
        h.client.stop()
        assert _gone(h.pids)


def test_a_bundle_variant_switch_restarts_the_worker_between_jobs(tmp_path) -> None:
    """Post-S13 I5b: a request for another known bundle variant shuts the worker down after its last job and starts
    one for that bundle with the variant's environment; it is not a crash restart."""
    other = "ltx25-distilled@abcdefabcdef"
    h = Harness(tmp_path)
    h.client = GpuWorkerClient(
        dataclasses.replace(h.client.cfg), bundle_probe=lambda: FAKE_BUNDLE,
        variants={FAKE_BUNDLE: (("IATDN_REFERENCE_ADAPTER", "0"),), other: (("IATDN_REFERENCE_ADAPTER", "1"),)},
    )  # fmt: skip
    try:
        first = h.render(h.request())
        switched = h.render(dataclasses.replace(h.request(), model_bundle_id=other))
        again = h.render(dataclasses.replace(h.request(), model_bundle_id=other))
        back = h.render(h.request())
        assert first.worker_pid != switched.worker_pid == again.worker_pid != back.worker_pid
        assert h.client.switches == 2 and h.client.status().restarts == 0
        assert h.client.status().model_bundle_id == FAKE_BUNDLE and h.client.generation == 3
    finally:
        h.track()
        h.client.stop()
        assert _gone(h.pids)


def test_a_length_request_is_answered_by_the_resident_worker_and_a_render_of_that_length_follows(harness) -> None:
    """Post-S13 D6: ``length`` crosses the pipe on the worker that renders next; the fake head answers 1.5 s + 0.3 s
    per word, ``[fake:nolength]`` that no head is installed; a render of the chosen length publishes exactly it."""
    from i_am_the_director_now.inference.fake_pipeline import FAKE_HEAD, fake_seconds
    from i_am_the_director_now.inference.protocol import LengthRequest

    prompt = "The person stands up and walks to the window."
    answer = harness.client.predict_length(LengthRequest("job_0001", FAKE_BUNDLE, prompt, 24), timeout_s=30.0)
    harness.track()
    assert (answer.job_id, answer.seconds, answer.failure, answer.head) == ("job_0001", fake_seconds(prompt), None,
                                                                           FAKE_HEAD)  # fmt: skip
    frames = recipe.snap_length(answer.seconds)
    assert frames == 104  # 4.2 s = 100.8 frames -> the nearest multiple of 8
    request = dataclasses.replace(harness.request(prompt=prompt), frames=recipe.render_frames(prefix=False,
                                                                                               output_frames=frames))
    done = harness.render(request)
    assert (done.frames, round(done.duration_s, 3)) == (104, 4.333)
    none = harness.client.predict_length(LengthRequest("job_0003", FAKE_BUNDLE, "x [fake:nolength]", 24), timeout_s=30.0)
    assert none.seconds is None and "no duration head" in none.failure
    status = harness.client.status()
    assert status.generation == 1 and status.restarts == 0  # one resident worker throughout


# --- post-S13 W1: the worker warms itself right after ready -----------------------------------------------------


def _warm_harness(tmp_path, spec: str) -> "Harness":
    from i_am_the_director_now.inference.fake_pipeline import FAKE_WARM_ENV

    return Harness(tmp_path, env=((FAKE_WARM_ENV, spec),), warm_up=True)


def _wait_warm(h: "Harness", states: tuple[str, ...]) -> dict:
    """The client's view once the worker reported one of ``states`` (its observer is the signal)."""
    seen = threading.Event()
    h.client.observer = lambda: seen.set() if (h.client.warm_up_view() or {}).get("state") in states else None
    if (h.client.warm_up_view() or {}).get("state") not in states:
        assert seen.wait(30.0), h.client.warm_up_view()
    return h.client.warm_up_view()


def test_a_started_worker_warms_itself_and_reports_it(tmp_path) -> None:
    h = _warm_harness(tmp_path, "3x20")
    try:
        h.client.start()
        h.track()
        view = _wait_warm(h, ("done",))
        assert view["generation"] == 1 and view["bundle_id"] == FAKE_BUNDLE and sorted(view["parts"]) == [
            "part1", "part2", "part3"]  # fmt: skip
        assert h.client.status().warm_up["state"] == "done" and not h.client.warming()
        done = h.render(h.request("seeded_opening"))  # the protocol is unchanged after a warm-up
        assert done.jobs_completed == 1
    finally:
        h.client.stop()
        assert _gone(h.pids)
    assert h.client.warm_up_view() is None  # the worker is gone: no warm-up to show


def test_a_render_sent_mid_warm_up_preempts_it_within_the_bound(tmp_path) -> None:
    h = _warm_harness(tmp_path, "1x600000")  # one ten-minute step: only the render's arrival ends it
    try:
        h.client.start()
        h.track()
        assert _wait_warm(h, ("running",))["state"] == "running" and h.client.warming()
        started = time.perf_counter()
        done = h.render(h.request("seeded_opening"), timeout_s=30.0)
        took = time.perf_counter() - started
        view = h.client.warm_up_view()
        assert view["state"] == "preempted" and view["waited_ms"] < recipe.WARM_UP_MAX_WAIT_S * 1000.0, view
        assert done.jobs_completed == 1 and took < recipe.WARM_UP_MAX_WAIT_S + 5.0
        assert h.client.status().generation == 1 and h.client.status().restarts == 0
    finally:
        h.client.stop()
        assert _gone(h.pids)


def test_stop_during_a_warm_up_ends_the_worker_cleanly(tmp_path) -> None:
    h = _warm_harness(tmp_path, "1x600000")
    try:
        h.client.start()
        h.track()
        _wait_warm(h, ("running",))
        started = time.perf_counter()
        h.client.stop()  # shutdown arrives mid-warm-up: the warm-up yields and the worker exits on its own
        assert time.perf_counter() - started < 10.0
        assert h.client.status().last_exit_code == 0
    finally:
        h.client.stop()
        assert _gone(h.pids)
