"""What the page shows of an error: the app's own words, else what failed and what to do next. Never a class name, an
internal code, a path, an exit code or a traceback; those are in the log (and, for a direction, in the History's
Details). Each place that reports an error is asked here with errors that only a defect or the computer makes."""

from __future__ import annotations

import errno
import json
import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.childproc import ProcessStuckError
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.host_memory import HostMemoryError
from i_am_the_director_now.imagegen import start_jobs, still
from i_am_the_director_now.inference.client import (
    WorkerCrashed,
    WorkerJobError,
    WorkerMemoryError,
    WorkerTimeout,
    WorkerUnavailable,
)
from i_am_the_director_now.inference.protocol import ErrorMessage
from i_am_the_director_now.steering.llama_server import LlamaServerError

from . import imagegen_fakes as fakes
from .test_api import BASE, Rig, _seed
from .test_card_memory import Smi, _child
from .test_end_hold import KleinRig
from .test_keyframes import KeyframeRig, _scene
from .test_start_images import SIZE, _runner, _wait
from .test_storyboard import _start_new_scene
from .test_storyboard import SIZE as BOARD_SIZE
from .test_storyboard_pictures import PictureRig, _new_board, prig  # noqa: F401 - a fixture
from .test_training import JobRig, job_rig, train_ok  # noqa: F401 - a fixture
from .test_training_backgrounds import BgRig

TIMEOUT = 20.0
PATH = r"D:\made-up\models\flux\model.safetensors"
PAGING = "The paging file is too small for this operation to complete"
TECHNICAL = re.compile(r"\w+(Error|Exception|Crashed|Timeout|Stopped|Failed)\b|Traceback|0x[0-9A-F]|\bexit \d|WinError|Errno|"
                       r"[A-Z]:\\|logs\\|\b(INTERNAL|OOM|guard|server_error)\b|^\W*$")  # fmt: skip
NEXT = re.compile(r"again|use a |restart|close other programs|choose|upload|free space|yourself", re.IGNORECASE)
# What only a defect or the computer makes: the last two have no words at all.
DEFECTS = [KeyError("frames"), OSError(errno.EINVAL, "Invalid argument", PATH), ValueError(f"bad header in {PATH}"),
           RuntimeError(""), RuntimeError(".")]  # fmt: skip
EACH = pytest.mark.parametrize("error", DEFECTS, ids=lambda e: f"{type(e).__name__}-{str(e)[:8]}")


def _plain(text: str | None, *, follows: bool = True) -> None:
    """``text`` reads as words (``follows``: it also says what to do next)."""
    assert text and not TECHNICAL.search(text), text
    assert not follows or NEXT.search(text), text


def _windows_error(code: int, text: str) -> OSError:
    error = OSError(errno.EINVAL, text, PATH)
    error.winerror = code
    return error


# --- end pictures and previews ------------------------------------------------------------------------------------------


@pytest.fixture
def krig(tmp_path):  # noqa: ANN001, ANN201
    rig = KeyframeRig(tmp_path)
    rig.start()
    _scene(rig)
    yield rig
    rig.runtime.close()


def _raise(error: BaseException):  # noqa: ANN202
    def call(*args, **kw):  # noqa: ANN002, ANN003, ANN202
        raise error

    return call


@EACH
def test_a_failed_end_picture_says_what_to_do(krig, caplog, error) -> None:  # noqa: ANN001
    krig.stills.make = _raise(error)
    job = krig.runtime.wait_keyframe_job(krig.runtime.start_keyframe_edit("last", "she stands")["id"], TIMEOUT)
    assert job["state"] == "failed" and job["error_code"] is None
    _plain(job["error"])
    assert type(error).__name__ in caplog.text and str(error) in caplog.text


@EACH
def test_a_failed_preview_says_what_to_do(krig, caplog, error) -> None:  # noqa: ANN001
    krig.renderer.render = _raise(error)
    rt = krig.runtime
    job = rt.wait_keyframe_job(rt.start_keyframe_preview("she stands", direct=True)["id"], TIMEOUT)
    assert job["state"] == "failed" and not job.get("out_of_memory")
    _plain(job["error"])
    assert f"{type(error).__name__}: {error}" in caplog.text


@pytest.mark.parametrize("error", [
    WorkerCrashed("GPU worker failed during preview-p1 (worker exited, exit 3221225477 (0xC0000005))\nTraceback ..."),
    WorkerTimeout("job preview-p1 exceeded 1800s; worker terminated"), WorkerUnavailable("GPU worker exited: boom"),
    WorkerJobError(ErrorMessage("preview-p1", "INTERNAL", "KeyError: 'x'", False)),
])  # fmt: skip
def test_a_preview_the_worker_failed_says_what_to_do(krig, error) -> None:  # noqa: ANN001
    krig.renderer.render = _raise(error)
    rt = krig.runtime
    job = rt.wait_keyframe_job(rt.start_keyframe_preview("she stands", direct=True)["id"], TIMEOUT)
    _plain(job["error"])
    assert "Make the preview again." in job["error"]


def test_a_preview_out_of_the_card_s_memory_keeps_its_advice(krig) -> None:  # noqa: ANN001
    """By the worker's own code; the page then says what may help (web/src/crashRules.test.ts)."""
    krig.renderer.render = _raise(WorkerJobError(ErrorMessage("preview-p1", "OOM", "CUDA out of memory", False)))
    rt = krig.runtime
    job = rt.wait_keyframe_job(rt.start_keyframe_preview("she stands", direct=True)["id"], TIMEOUT)
    assert job["out_of_memory"] is True and job["error_code"] is None
    _plain(job["error"])


def test_the_app_s_own_words_are_shown_as_they_are(krig) -> None:  # noqa: ANN001
    rt = krig.runtime
    short = HostMemoryError("The computer has 22 GB of memory available; loading the video model needs 39 GB.", "ram", {})
    for error in (short, ProcessStuckError("the video model could not be unloaded; restart the app"),
                  WorkerMemoryError(ErrorMessage("p", "HOST_MEMORY", "VirtualLock failed", True))):  # fmt: skip
        krig.renderer.render = _raise(error)
        job = rt.wait_keyframe_job(rt.start_keyframe_preview("she stands", direct=True)["id"], TIMEOUT)
        assert job["error"] == str(error)
    refused = still.StillUnavailable(still.CARD_TOO_SMALL, still.card_too_small_text(4.0))
    krig.stills.make = _raise(refused)
    job = rt.wait_keyframe_job(rt.start_keyframe_edit("last", "she stands")["id"], TIMEOUT)
    assert (job["error"], job["error_code"]) == (str(refused), still.CARD_TOO_SMALL)


@EACH
def test_a_preview_the_director_failed_says_what_to_do(krig, error) -> None:  # noqa: ANN001
    krig.director.resolve_direction = _raise(error)
    rt = krig.runtime
    job = rt.wait_keyframe_job(rt.start_keyframe_preview("she stands")["id"], TIMEOUT)
    _plain(job["error"])


# --- the image model ran out of memory ---------------------------------------------------------------------------------


TORCH = ("[enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: not enough memory: you tried to allocate "
         "7516192768 bytes.")  # fmt: skip
RAN_OUT = [MemoryError(), _windows_error(1455, PAGING), _windows_error(8, "Not enough memory resources"), RuntimeError(TORCH)]
# None of these says that memory ran out, whatever else its words mention.
NOT_RAN_OUT = [_windows_error(5, "Access is denied"), ValueError(TORCH), RuntimeError("memory format not supported"),
               OSError(errno.ENOENT, PAGING)]  # fmt: skip


def _serve(tmp_path, monkeypatch, error: BaseException) -> dict:  # noqa: ANN001
    """What the image model's process answers when its job raises ``error``."""
    from i_am_the_director_now.imagegen import driver

    real = driver._render_views
    result: dict = {}

    class Patch:
        def setattr(self, target, name, value, **kw) -> None:  # noqa: ANN001, ANN003
            monkeypatch.setattr(target, name, _raise(error) if name == "_render_views" else value, **kw)

    result, *_ = _child(tmp_path, Patch(), card=Smi(("GPU-a", 30.0, 31.84)), fit={"exclusive": True})
    assert real is not None and result["ok"] is False
    return result


@pytest.mark.parametrize("error", RAN_OUT, ids=["MemoryError", "page-file", "not-enough", "torch"])
def test_an_edit_that_ran_out_of_the_computer_s_memory_says_so(tmp_path, monkeypatch, error) -> None:  # noqa: ANN001
    """From the process's error to the words of the app."""
    rig = KleinRig(tmp_path)
    rig.results.put(_serve(tmp_path, monkeypatch, error))
    with pytest.raises(still.StillFailed) as failed:
        rig.maker.make(rig.job(), keep_resident=True)
    text = still.failed_text(failed.value)
    assert text.startswith("the computer ran out of memory (RAM plus the page file)") and "page file (" in text
    _plain(text)
    assert still.failed_text(error) == text  # also when the app itself cannot start the process


def test_an_edit_that_ran_out_of_the_card_s_memory_says_so(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    import torch

    rig = KleinRig(tmp_path)
    rig.results.put(_serve(tmp_path, monkeypatch, torch.cuda.OutOfMemoryError("CUDA out of memory. Tried 2 GiB")))
    with pytest.raises(still.StillFailed) as failed:
        rig.maker.make(rig.job(), keep_resident=True)
    text = still.failed_text(failed.value)
    assert text.startswith("the graphics card ran out of memory")
    _plain(text)


@pytest.mark.parametrize("error", NOT_RAN_OUT, ids=["denied", "other-type", "other-words", "other-code"])
def test_no_cause_is_guessed(tmp_path, monkeypatch, error) -> None:  # noqa: ANN001
    result = _serve(tmp_path, monkeypatch, error)
    assert "ran_out" not in result
    rig = KleinRig(tmp_path)
    rig.results.put(result)
    with pytest.raises(still.StillFailed) as failed:
        rig.maker.make(rig.job(), keep_resident=True)
    assert still.failed_text(failed.value) == still.EDIT_FAILED == still.failed_text(error)


@pytest.mark.parametrize("code, short", [(0xC000012D, True), (-0x3FFFFED3, True), (0xC0000017, True), (0xC0000005, False),
                                         (1, False)])  # fmt: skip
def test_an_exit_code_that_says_so_counts_too(tmp_path, code, short) -> None:  # noqa: ANN001
    rig = KleinRig(tmp_path)
    spawn = rig.maker._spawn  # noqa: SLF001

    def dies(args, **kw):  # noqa: ANN001, ANN003, ANN202
        child = spawn(args, **kw)
        child.stdin = SimpleNamespace(write=lambda data: child._exit(), flush=lambda: None)  # noqa: SLF001
        child.wait = lambda timeout=None: code
        return child

    rig.maker._spawn = dies  # noqa: SLF001
    with pytest.raises(still.StillFailed) as failed:
        rig.maker.make(rig.job(), keep_resident=True)
    text = still.failed_text(failed.value)
    assert text == (still.HOST_RAN_OUT if short else still.EDIT_FAILED)


# --- the storyboard -------------------------------------------------------------------------------------------------------


@EACH
def test_a_beat_s_failed_end_picture_says_what_to_do(prig: PictureRig, error) -> None:  # noqa: F811, ANN001
    rt = prig.runtime
    _, (beat,) = _new_board(prig, "she stands up")
    prig.stills.make = _raise(error)
    rt.make_beat_picture("new", beat, size=BOARD_SIZE)
    picture = rt.wait_beat_picture(beat, TIMEOUT)
    assert picture["state"] == "failed"
    _plain(picture["error"])
    prig.director.describe_end_frame = _raise(error)  # and before the image model
    rt.make_beat_picture("new", beat, size=BOARD_SIZE)
    _plain(rt.wait_beat_picture(beat, TIMEOUT)["error"])


@pytest.mark.parametrize("failure, words", [
    ("guard: json_like", "its answer could not be used"), ("server_error: HTTP 500", "its server did not answer"),
    ("LlamaRequestTimeout: director request exceeded 60s", "it took too long"), ("timeout", "it took too long"),
    (f"DirectorInputError: cannot read image {PATH}", "a picture or the words could not be read"),
    ("KeyError: 'x'", "it could not answer"),
    ("this director has no end-frame request", "this director has no end-frame request"),
])  # fmt: skip
def test_why_the_director_wrote_nothing_is_said_in_plain_words(prig: PictureRig, failure, words) -> None:  # noqa: F811, ANN001
    """A beat's "Ends on" and a movement suggestion."""
    rt = prig.runtime
    _, (beat,) = _new_board(prig, "she stands up")
    prig.director.describe_end_frame = lambda *a, **k: SimpleNamespace(text=None, failure=failure, ms=1.0)
    rt.make_beat_picture("new", beat, size=BOARD_SIZE)
    assert rt.wait_beat_picture(beat, TIMEOUT)["state"] == "made"
    assert rt.storyboard_view("new", size=BOARD_SIZE)["beats"][0]["end"]["failure"] == words
    prig.director.suggest_movement = lambda *a: SimpleNamespace(text=None, failure=failure, ms=1.0)
    assert rt.suggest_movement("new", beat, size=BOARD_SIZE)["failure"] == words
    assert not TECHNICAL.search(words)


def test_a_beat_s_failed_video_says_only_the_app_s_own_words(prig: PictureRig) -> None:  # noqa: F811
    rt = prig.runtime
    _new_board(prig, "she stands up")
    render = prig.renderer.render
    prig.renderer.render = _raise(WorkerJobError(ErrorMessage("j", "OOM", "CUDA out of memory", False)))
    revision, _ = _start_new_scene(rt)
    record = rt.wait_for_revision(revision, TIMEOUT)
    assert record.status is Phase.FAILED and record.error.startswith("WorkerJobError: OOM: ")  # stored as it was
    beat = rt.storyboard_view("scene")["beats"][0]
    assert (beat["state"], beat["note"], beat["out_of_memory"]) == ("failed", "The GPU ran out of memory.", True)
    prig.renderer.render = _raise(KeyError("frames"))
    record = rt.wait_for_revision(rt.start_again(), TIMEOUT)
    assert record.error == "KeyError: 'frames'"
    beat = rt.storyboard_view("scene")["beats"][0]
    assert (beat["state"], beat["note"], beat["out_of_memory"]) == ("failed", None, False)
    prig.renderer.render = render


# --- starting images and training -------------------------------------------------------------------------------------------


@EACH
def test_a_failed_starting_image_says_what_to_do(tmp_path, caplog, monkeypatch, error) -> None:  # noqa: ANN001
    runner, _ = _runner(tmp_path)
    monkeypatch.setattr(runner, "_compose", _raise(error))
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    last = runner.view()["last"]
    assert last["state"] == "failed" and last["message"].startswith("The starting image failed while")
    _plain(last["message"])
    assert f"{type(error).__name__}: {error}" in caplog.text


@pytest.mark.parametrize("how", ["its event", "its exit code"])
def test_a_starting_image_that_ran_out_of_the_computer_s_memory_says_so(tmp_path, how) -> None:  # noqa: ANN001
    def script(proc) -> None:  # noqa: ANN001
        if how == "its event":
            proc.emit("host_out_of_memory")
        proc.exit(1 if how == "its event" else 0xC000012D)

    runner, _ = _runner(tmp_path, script=script)
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    message = runner.view()["last"]["message"]
    assert message.startswith("The computer ran out of memory (RAM plus the page file)")
    _plain(message)


@pytest.mark.parametrize("error, event", [(_windows_error(1455, PAGING), True), (KeyError("x"), False)])
def test_the_image_model_s_process_names_it_for_a_starting_image(tmp_path, monkeypatch, error, event) -> None:  # noqa: ANN001
    class Patch:
        def setattr(self, target, name, value, **kw) -> None:  # noqa: ANN001, ANN003
            monkeypatch.setattr(target, name, _raise(error) if name == "_render_job" else value, **kw)

    kinds, _, _, raised = _child(tmp_path, Patch(), card=Smi(("GPU-a", 30.0, 31.84)), fit={}, render=True)
    assert raised is error and ("host_out_of_memory" in [k["event"] for k in kinds]) is event


@EACH
def test_a_failed_training_says_what_to_do(job_rig: JobRig, caplog, error) -> None:  # noqa: F811, ANN001
    actor = job_rig.actor()
    for step in ("_assets", "_hand_off", "_export"):  # before it has the GPU, then with it, then after its steps
        job_rig.runner = job_rig.make_runner()
        setattr(job_rig.runner, step, _raise(error))
        job_rig.runner.start(actor)
        row = job_rig.wait()
        assert row["state"] == "failed" and row["message"].startswith("Training failed while"), step
        _plain(row["message"])
    assert f"{type(error).__name__}: {error}" in caplog.text


def test_a_failed_training_step_says_what_to_do_and_its_log_why(tmp_path, caplog) -> None:  # noqa: ANN001
    def crash(child) -> None:  # noqa: ANN001
        child.exit(0xC0000005)

    rig = JobRig(tmp_path, script=crash)
    try:
        rig.runner.start(rig.actor())
        _plain(rig.wait()["message"])
        assert "the preprocess step stopped (exit 3221225477" in caplog.text and "training.log" in caplog.text
    finally:
        rig.close()


@pytest.mark.parametrize("says", [True, False])
def test_a_background_step_that_refuses_says_why_in_its_own_words(tmp_path, says) -> None:  # noqa: ANN001
    """It tells the app in words (``training/backgrounds.py``); what a crash prints is for the log."""
    words = "the GPU has 3.2 GiB free; the background step needs 6 GiB"

    def script(child) -> None:  # noqa: ANN001
        if child.command != "backgrounds":
            train_ok(child)
            return
        if says:
            child.emit("refused", reason=words)
        child.exit(1)

    rig = BgRig(tmp_path, script=script)
    try:
        rig.runner.set_background_mode("grey")
        rig.runner.start(rig.actor())
        reason = rig.wait()["dataset"]["backgrounds"]["reason"]
        assert reason == f"the background step failed{f': {words}' if says else ''}"
        _plain(reason, follows=False)
    finally:
        rig.close()


def test_the_background_step_tells_the_app_why_it_refuses(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    import torch

    from i_am_the_director_now import device_memory
    from i_am_the_director_now.training import backgrounds
    from i_am_the_director_now.training.driver import Events

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    request, events = tmp_path / "request.json", tmp_path / "events.jsonl"
    request.write_text(json.dumps({"mode": "grey", "items": [], "model": "m"}), encoding="utf-8")
    for card in (None, device_memory.Card(3.2, 31.8)):
        monkeypatch.setattr(device_memory, "read", lambda card=card: card)
        with pytest.raises(RuntimeError) as refused:
            backgrounds.run_request(request, Events(events))
        last = json.loads(events.read_text(encoding="utf-8").splitlines()[-1])
        assert last["event"] == "refused" and last["reason"] == str(refused.value)


def test_a_cut_out_step_that_refuses_says_why(tmp_path) -> None:  # noqa: ANN001
    """The same step, run for Generate's actors by the image driver (``imagegen/jobs.py``)."""
    from i_am_the_director_now.imagegen import jobs

    def script(proc) -> None:  # noqa: ANN001
        proc.emit("refused", reason="the GPU has 3.2 GiB free; the background step needs 6 GiB")
        proc.exit(1)

    runner, _ = _runner(tmp_path)
    runner._spawn = fakes.spawner(script)  # noqa: SLF001
    live = SimpleNamespace(cancel=SimpleNamespace(is_set=lambda: False), child=None)
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"items": [], "views": []}), encoding="utf-8")
    with pytest.raises(jobs.JobFailed, match="^the GPU has 3.2 GiB free"):
        jobs.run_driver(runner, live, "render", request, tmp_path / "events.jsonl", lambda event: None, "the cut-out step")


# --- directions, the scene and the API --------------------------------------------------------------------------------------


STORED = [
    ("WorkerCrashed: GPU worker failed during e0006-r000017-action (worker exited, exit 15 (0x0000000F))\nTraceback",
     "The video worker stopped unexpectedly.", False),
    ("WorkerTimeout: job e0001-r000004-action exceeded 900s; worker terminated",
     "The video worker took too long and was stopped.", False),
    ("WorkerUnavailable: GPU worker exited during startup", "The video worker could not start.", False),
    ("interrupted: the application stopped before this revision was published; not publishable",
     "The app stopped before it was finished.", False),
    ("WorkerJobError: OOM: CUDA out of memory. Tried to allocate 2.00 GiB", "The GPU ran out of memory.", True),
    ("OOM: CUDA out of memory", "The GPU ran out of memory.", True),
    ("WorkerJobError: INTERNAL: KeyError: 'frames'", None, False),
    ("HostMemoryError: The computer has 22 GB of memory available.", "The computer has 22 GB of memory available.", False),
    ("WorkerMemoryError: The computer ran out of memory.", "The computer ran out of memory.", False),
    ("ProcessStuckError: the image model could not be unloaded", "the image model could not be unloaded", False),
    ("the scene opening failed; upload a starting image again", "the scene opening failed; upload a starting image again",
     False),
    ("director proposals kept going obsolete (prompt changed)", "director proposals kept going obsolete (prompt changed)",
     False),
    (f"OSError: [WinError 1455] {PAGING}: '{PATH}'", None, False), ("KeyError: 'frames'", None, False),
    ("Unexpected: published bundle e0001-r000001 does not match job e0001-r000002-action", None, False),
    ("RuntimeError: ", None, False), ("RuntimeError:", None, False), ("ProcessStuckError: .", None, False),
    (".", None, False), ("", None, False), (None, None, False),
]  # fmt: skip


@pytest.mark.parametrize("error, words, short", STORED, ids=[str(e)[:24] for e, _, _ in STORED])
def test_a_stored_error_of_any_build_reads_by_the_same_rule(error, words, short) -> None:  # noqa: ANN001
    from i_am_the_director_now import page_errors

    assert (page_errors.stored_words(error), page_errors.stored_out_of_memory(error)) == (words, short)
    assert page_errors.stored_page_text(error, "It failed.") == (words or "It failed.")


def test_the_worker_s_own_code_decides_about_its_out_of_memory() -> None:
    from i_am_the_director_now import page_errors

    for code, short in (("OOM", True), ("INTERNAL", False)):
        error = WorkerJobError(ErrorMessage("j", code, "CUDA out of memory", False))
        assert page_errors.out_of_memory(error) is page_errors.stored_out_of_memory(f"WorkerJobError: {error}") is short
        assert page_errors.words(error) == page_errors.stored_words(f"WorkerJobError: {error}")
    assert not page_errors.out_of_memory(still.StillUnavailable("OOM", "the image model's never counts"))


def test_the_page_gets_the_words_and_the_history_the_error(tmp_path) -> None:  # noqa: ANN001
    rig = Rig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        client.get("/")
        rig.wait_published(_seed(client).json()["revision"])
        rig.runtime.renderer.render = _raise(KeyError("frames"))
        failed = client.post("/api/scene", json={"instruction": "she waves"}).json()["revision"]
        rig.runtime.wait_for_revision(failed, TIMEOUT)
        state = client.get("/api/state").json()
        view = next(r for r in state["revisions"] if r["revision"] == failed)
        assert (view["error"], view["error_text"], view["out_of_memory"]) == ("KeyError: 'frames'", None, False)
        assert state["last_error"] is None and state["last_error_text"] is None  # only the Details have it
        refused = client.post("/api/seed", files={"image": ("a.png", b"not a picture", "image/png")})
        assert refused.status_code == 422
        _plain(refused.json()["detail"])


def test_an_image_model_whose_files_cannot_be_read_is_listed_without_their_path(tmp_path, monkeypatch, caplog) -> None:  # noqa: ANN001
    from i_am_the_director_now.imagegen import detect

    models = tmp_path / "models"
    for name, file, content in (("made-up", "model.safetensors", b"x"), ("coded", detect.MANIFEST_NAME, b"base = \xff"),
                                ("typed", detect.MANIFEST_NAME, b"not = [toml")):  # fmt: skip
        (models / name).mkdir(parents=True)
        (models / name / file).write_bytes(content)
    monkeypatch.setattr(detect, "read_safetensors_header", _raise(OSError(errno.EINVAL, "Invalid argument", PATH)))
    reasons = {r.id: r.reason for r in detect.scan(models).rejected}
    assert set(reasons) == {"made-up", "coded", "typed"}
    for reason in reasons.values():
        _plain(reason, follows=False)
        assert "codec" not in reason
    assert "line 1" in reasons["typed"]  # where its text is wrong stays
    assert PATH in caplog.text.replace("\\\\", "\\") and "codec" in caplog.text


@pytest.mark.parametrize("kind", ["override", "lora", "video"])
def test_a_manifest_that_is_not_text_is_refused_without_the_reader_s_error(tmp_path, kind) -> None:  # noqa: ANN001
    from i_am_the_director_now.models import containment, layout, lora, overrides

    path = tmp_path / (layout.VIDEO_MANIFEST if kind == "video" else "manifest.toml")
    path.write_bytes(b"base = \xff")
    read = {"override": lambda: overrides.read_manifest(path, {"base"}), "lora": lambda: lora.read_lora_manifest(path),
            "video": lambda: containment.read_video_manifest(path)}[kind]  # fmt: skip
    with pytest.raises(ValueError, match="could not be read; save it as UTF-8 text") as refused:
        read()
    _plain(str(refused.value), follows=False)
    assert "codec" not in str(refused.value)


def test_a_director_that_does_not_start_says_what_to_do(tmp_path, caplog) -> None:  # noqa: ANN001
    from .test_low_memory import DeferredRig

    rig = DeferredRig(tmp_path, fails=1)
    rt = rig.factory(rig.settings)
    try:
        rt.start_director = _raise(LlamaServerError(f"director server exited during startup:\nerror loading {PATH}"))
        with pytest.raises(ValueError) as refused:  # noqa: PT011 - a refusal, as the page gets it
            rt.start_deferred_director()
        _plain(str(refused.value))
        assert f"error loading {PATH}" in caplog.text
    finally:
        rt.close()
