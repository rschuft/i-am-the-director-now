"""No model loads while a training's own process may still be there (ADR 0031): a phase that ends, however it ends, ends
its process and forgets it only once its exit is confirmed. Everything here is a fake: no process is started."""

from __future__ import annotations

import threading

import pytest

from i_am_the_director_now.childproc import StepProcess, end_confirmed
from i_am_the_director_now.training import jobs

from .gpu_hold_site import (  # noqa: F401 - a fixture
    FIT,
    GENERATE,
    KILL_FAILS,
    KINDS,
    LAUNCHER_ONLY,
    STUCK,
    TIMEOUT,
    TRAINING,
    Child,
    Site,
    make_site,
    until,
)

NOT = "the training could not be ended, so "


def _left(make_site, how: str) -> Site:  # noqa: ANN001, F811
    """A cancelled training whose process could not be ended."""
    site: Site = make_site(how)
    site.begin(TRAINING)
    assert site.spawned.wait(TIMEOUT)
    site.train.runner.cancel()
    assert site.ended(TRAINING)["state"] == "cancelled"
    assert site.rt.renders_paused is None and not site.children[0].gone()
    assert site.worker.bundle is None and not site.klein.loaded  # no model is loaded when one is left
    return site


def _render(site: Site):  # noqa: ANN202
    revision = site.rt.submit_seed(site.scene.image, "she smiles", direct=True)
    return site.rt.wait_for_revision(revision, TIMEOUT)


# --- the gaps (written before the fix) -----------------------------------------------------------------------------


@STUCK
def test_a_training_process_that_cannot_be_ended_keeps_a_render_out(make_site, how) -> None:  # noqa: F811
    site = _left(make_site, how)
    record = _render(site)
    assert site.unsafe == [] and record.status == "failed"
    assert NOT + "the video model was not started; restart the app" in record.error


@STUCK
def test_a_training_process_that_cannot_be_ended_keeps_every_other_worker_start_out(make_site, how) -> None:  # noqa: F811
    site = _left(make_site, how)
    owner = site.rt._gpu  # noqa: SLF001
    owner._crash = {"rerun": None, "ready_at": None}  # noqa: SLF001
    owner._run_restart()  # noqa: SLF001
    for act in (lambda: owner.make_room("b@1", 768, 448, "a keyframe preview"),
                lambda: owner.clear_stills("the video model is switching")):  # fmt: skip
        with pytest.raises(Exception, match=NOT + "the video model was not started"):
            act()
    assert site.unsafe == [] and site.worker.bundle is None


@STUCK
@pytest.mark.parametrize("loaded", [False, True])
def test_a_training_process_that_cannot_be_ended_keeps_every_picture_out(make_site, how, loaded) -> None:  # noqa: F811
    """An edit, a storyboard picture (the same call) and a preload, also with a klein that is already loaded."""
    site = _left(make_site, how)
    owner, pictures = site.rt._gpu, []  # noqa: SLF001
    site.klein.loaded = loaded
    with pytest.raises(Exception, match=NOT + "the image model was not loaded; restart the app"):
        owner.make_picture(lambda alone: pictures.append(alone), "the test")
    owner._prepare_still(768, 448, "an edit was opened")  # noqa: SLF001
    assert pictures == [] and site.unsafe == [] and NOT in owner.prepared[-1]["error"]


@STUCK
@pytest.mark.parametrize("kind", [GENERATE, FIT, TRAINING])
def test_a_training_process_that_cannot_be_ended_keeps_the_next_job_out(make_site, how, kind) -> None:  # noqa: F811
    site = _left(make_site, how)
    site.begin(kind)
    until(lambda: len(site.children) > 1 or not site.runner(kind).running, "the job did not move")
    assert len(site.children) == 1
    last = site.ended(kind)
    assert last["state"] == "failed"
    assert NOT + "this did not start; restart the app" in last["message"] and "Error" not in last["message"]
    assert site.rt.renders_paused is None


@STUCK
def test_an_error_reading_the_events_ends_the_process_and_keeps_its_message(make_site, how, monkeypatch,  # noqa: F811
                                                                            caplog) -> None:  # fmt: skip
    site: Site = make_site(how)

    def broken(*args) -> int:  # noqa: ANN002
        raise ValueError("a broken event")

    monkeypatch.setattr(site.train.runner, "_follow", broken)
    site.begin(TRAINING)
    last = site.ended(TRAINING)
    assert last["state"] == "failed" and last["message"] == (
        "Training failed while encoding the photos. Press Train again; if it fails again, restart the app.")
    assert "ValueError: a broken event" in caplog.text
    assert site.children[0].kills >= 1
    assert _render(site).status == "failed" and site.unsafe == []


@STUCK
def test_a_late_exit_lets_everything_go_on_without_a_restart(make_site, how) -> None:  # noqa: F811
    site = _left(make_site, how)
    kills = site.children[0].kills
    assert _render(site).status == "failed"
    assert site.children[0].kills == kills + 1  # one more bounded attempt
    site.children[0].die()
    assert _render(site).status == "published" and site.unsafe == []
    assert site.children[0].kills == kills + 1  # it had gone: not asked again


# --- every way to a model ----------------------------------------------------------------------------------------------


@STUCK
def test_an_edit_a_storyboard_picture_and_a_preview_say_why_they_were_not_made(make_site, how) -> None:  # noqa: F811
    """Through the page's own ways. A refused preview never predicts a length either (the worker would start for it)."""
    site = _left(make_site, how)
    rt = site.rt
    assert rt.wait_for_revision(rt.submit_seed(site.scene.image), TIMEOUT).status == "published"  # loads no model
    rt.wait_until(lambda _: rt.training_busy_reason() is None, TIMEOUT)
    edit = rt.wait_keyframe_job(rt.start_keyframe_edit("last", "she stands")["id"], TIMEOUT)
    assert edit["error"] == NOT + "the image model was not loaded; restart the app"
    beat = rt.add_beat("scene", text="she sits down")["beats"][0]["id"]
    rt.make_beat_picture("scene", beat, direct=True)
    assert rt.wait_beat_picture(beat, TIMEOUT)["error"] == NOT + "the image model was not loaded; restart the app"
    preview = rt.wait_keyframe_job(rt.start_keyframe_preview("she stands", direct=True)["id"], TIMEOUT)
    assert preview["error"] == NOT + "the video model was not started; restart the app"
    assert site.unsafe == [] and site.noted == [] and rt._gpu.claimed() is None  # noqa: SLF001


# --- each step, however it ends ------------------------------------------------------------------------------------------


class Step(Child):
    """A step that writes what it did and exits by itself; with ``how``, the interpreter behind its launcher stays."""

    def __init__(self, script, args, how: str | None = None, **kw) -> None:  # noqa: ANN001, ANN003
        super().__init__(how)
        self.inner = script(args, **kw)
        self.command = self.inner.command

    def poll(self):  # noqa: ANN201
        return self.inner.poll()

    def wait(self, timeout=None):  # noqa: ANN001, ANN201
        return self.inner.wait(timeout)

    def gone(self) -> bool:
        return self.dead.is_set() or (self.how is None and self.inner.poll() is not None)


def _steps(site: Site, left: str) -> list[Step]:
    """The fake trainer's steps; the process of the first step ``left`` stays behind when that ended (with exit code 0)."""
    real, steps = site.real_spawn[TRAINING], []

    def spawn(args, **kw) -> Step:  # noqa: ANN001, ANN003
        steps.append(Step(real, args, **kw))
        first = not any(step.command == left for step in steps[:-1])
        steps[-1].how = LAUNCHER_ONLY if first and steps[-1].command == left else None
        site.children.append(steps[-1])
        return steps[-1]

    site.train.runner._spawn = spawn  # noqa: SLF001
    return steps


def test_a_step_whose_process_stays_keeps_the_next_step_out(make_site) -> None:  # noqa: F811
    site: Site = make_site()
    steps = _steps(site, "preprocess")
    site.begin(TRAINING)
    last = site.ended(TRAINING)
    assert [step.command for step in steps] == ["preprocess"] and last["state"] == "failed"
    assert last["message"].endswith(f": {jobs.STEP_STUCK}") and site.rt.renders_paused is None
    steps[0].die()
    site.begin(TRAINING)  # it has gone: the whole training runs
    assert site.ended(TRAINING)["state"] == "done" and len(steps) == 3


def test_a_training_whose_last_process_stays_is_done_all_the_same(make_site) -> None:  # noqa: F811
    """Its outcome stays; what loads a model waits for the process."""
    site: Site = make_site()
    steps = _steps(site, "train")
    site.begin(TRAINING)
    last = site.ended(TRAINING)
    assert last["state"] == "done" and [step.command for step in steps] == ["preprocess", "train"]
    assert steps[1].kills >= 1 and _render(site).status == "failed" and site.unsafe == []
    steps[1].die()
    assert _render(site).status == "published"


def test_a_normal_training_ends_each_steps_process_once_and_waits_for_nothing(make_site) -> None:  # noqa: F811
    site: Site = make_site()
    steps = _steps(site, "none")
    site.begin(TRAINING)
    assert site.ended(TRAINING)["state"] == "done"
    assert [(step.command, step.kills) for step in steps] == [("preprocess", 1), ("train", 1)]
    assert site.train.runner.end_process() and [step.kills for step in steps] == [1, 1]


# --- ending it --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("how", [None, KILL_FAILS, LAUNCHER_ONLY])
def test_a_cancel_and_the_jobs_thread_may_end_the_same_process_at_once(make_site, how) -> None:  # noqa: F811
    """Both are in its end together; what is kept is what may still be there."""
    site: Site = make_site(how)
    site.begin(TRAINING)
    assert site.spawned.wait(TIMEOUT)
    child, together = site.children[0], threading.Barrier(2)
    real = child.terminate_tree

    def end(timeout: float = 10.0):  # noqa: ANN202
        if child.kills == 0 or together.n_waiting:
            together.wait(TIMEOUT)
        return real(timeout)

    child.terminate_tree = end
    cancel = threading.Thread(target=site.train.runner.cancel, daemon=True)
    cancel.start()
    cancel.join(TIMEOUT)
    assert not cancel.is_alive() and site.ended(TRAINING)["state"] == "cancelled"
    assert child.kills == 2 and site.train.runner.end_process() is (how is None)


def test_the_view_the_status_and_a_cancel_answer_while_a_process_is_slowly_ended(make_site) -> None:  # noqa: F811
    site = _left(make_site, KILL_FAILS)
    child, ending, go = site.children[0], threading.Event(), threading.Event()
    real = child.terminate_tree

    def slow(timeout: float = 10.0):  # noqa: ANN202
        ending.set()
        assert go.wait(TIMEOUT)
        return real(timeout)

    child.terminate_tree = slow
    ended = threading.Thread(target=site.train.runner.end_process, daemon=True)
    ended.start()
    assert ending.wait(TIMEOUT)
    runner, answers = site.train.runner, []
    for ask in (runner.view, runner.cancel, lambda: runner.running, site.rt.training_busy_reason, site.rt.gpu_view):
        asker = threading.Thread(target=lambda ask=ask: answers.append(ask() or "answered"), daemon=True)
        asker.start()
        asker.join(5.0)
    assert len(answers) == 5
    go.set()
    ended.join(TIMEOUT)


@STUCK
def test_closing_is_bounded_with_a_training_process_that_cannot_be_ended(make_site, how) -> None:  # noqa: F811
    """While it runs; the rest of the close is still done."""
    site: Site = make_site(how)
    after: list[str] = []
    site.rt._owned = [lambda: after.append("the rest")]  # noqa: SLF001
    site.begin(TRAINING)
    assert site.spawned.wait(TIMEOUT)
    closing = threading.Thread(target=site.rt.close, daemon=True)
    closing.start()
    closing.join(TIMEOUT)
    assert not closing.is_alive() and after == ["the rest"] and site.children[0].kills <= 3
    last = site.ended(TRAINING)
    assert (last["state"], last["message"]) == ("cancelled", jobs.INTERRUPTED)


@KINDS
def test_a_job_never_starts_beside_what_another_jobs_step_left(make_site, kind) -> None:  # noqa: F811
    """The other way round too: what Generate or Fit left keeps a training out."""
    site: Site = make_site(LAUNCHER_ONLY)
    for earlier in (GENERATE, FIT, TRAINING):
        site.begin(earlier)
        until(lambda: len(site.children) == 1, "the first job's process did not start")
        site.runner(earlier).cancel()
        assert site.ended(earlier)["state"] == "cancelled"
        site.begin(kind)
        last = site.ended(kind)
        assert last["state"] == "failed" and "could not be" in last["message"] and len(site.children) == 1
        assert "so this did not start; restart the app" in last["message"] and "Error" not in last["message"]
        site.children.pop().die()
    assert site.train.runner.end_process() and site.images.end_process() and site.unsafe == []


@STUCK
@pytest.mark.parametrize("model", ["worker", "klein"])
def test_a_training_never_starts_beside_a_model_that_cannot_be_unloaded(make_site, model, how,  # noqa: F811
                                                                        monkeypatch) -> None:  # fmt: skip
    site: Site = make_site(how)
    target = site.worker if model == "worker" else site.klein
    monkeypatch.setattr(target, "process_left", lambda: True)
    site.begin(TRAINING)
    last = site.ended(TRAINING)
    name = "video" if model == "worker" else "image"
    assert last["message"].endswith(f": the {name} model could not be unloaded, so this did not start; restart the app")
    assert site.children == [] and last["state"] == "failed"


def test_a_process_whose_exit_cannot_be_read_is_not_confirmed_and_raises_nothing() -> None:
    child = Child()
    child.gone = lambda: 1 / 0
    assert end_confirmed(child) is False and child.kills == 1


def test_an_ended_steps_process_is_kept_until_its_exit_is_confirmed() -> None:
    kept, child = StepProcess("the test's"), Child(KILL_FAILS)
    assert kept.gone()
    kept.end(child)
    assert [kept.gone(), kept.gone()] == [False, False] and child.kills == 3  # one attempt each time
    child.die()
    assert kept.gone() and kept.gone() and child.kills == 3  # gone by itself: nothing more to end
