"""A live error and an error's stored text are read by functions of their own (``page_errors.py``), and neither kind
of function shows anything of a value of the other kind. An export's failure, the model selection's refused files and
the words of every class keep saying exactly what they said. No GPU."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now import page_errors
from i_am_the_director_now.childproc import ProcessStuckError
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.host_memory import HostMemoryError
from i_am_the_director_now.inference.client import WorkerCrashed, WorkerJobError, WorkerMemoryError
from i_am_the_director_now.inference.protocol import ErrorMessage
from i_am_the_director_now.media import export
from i_am_the_director_now.media.leases import LeaseRefused
from i_am_the_director_now.models import formats, overrides
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.server import routes_timeline

from i_am_the_director_now.steering.split import SplitResult

from .test_api import BASE, TIMEOUT, FakeDirector, LiveServer, Rig, _read_events, _seed
from .test_cast import CastRig
from .test_error_answers import PRIVATE, failing, hidden
from .test_error_words import WAYS, WORDS, odd
from .test_keyframes import KeyframeRig, _scene
from .test_model_overrides import STRUCTURES, Site, write_safetensors

TECHNICAL = f"MadeUpInternalError: cannot open {PRIVATE}"
OTHERWISE = "It failed: make it again."
# Stored text each of whose kinds the stored functions show (its words, fixed words, that it stopped or ran out of the
# card's memory) or not: none of it is ever shown by a function for a live error.
TEXTS = [f"HostMemoryError: {TECHNICAL}", f"ProcessStuckError: {TECHNICAL}", f"WorkerCrashed: {TECHNICAL}",
         f"WorkerJobError: OOM: {TECHNICAL}", f"OOM: {TECHNICAL}", f"interrupted: {TECHNICAL}", TECHNICAL,
         f"{TECHNICAL}\nmore", "Made-up words with no class.", ""]  # fmt: skip


def errors() -> list[BaseException]:
    """Errors whose own text (``str()``, arguments, a note, a cause) is technical: with words, without, and errors
    whose stored text the stored functions would show."""
    found: list[BaseException] = []
    for kind in (SubmissionRejected, HostMemoryError, ProcessStuckError):
        found += [odd(kind, way) for way in WAYS]
    for error in (WorkerCrashed(TECHNICAL), WorkerJobError(ErrorMessage("j", "OOM", TECHNICAL, False)),
                  WorkerMemoryError(ErrorMessage("j", "HOST_MEMORY", TECHNICAL, True)), KeyError(TECHNICAL),
                  RuntimeError(f"HostMemoryError: {TECHNICAL}"), UserError(WORDS, TECHNICAL)):  # fmt: skip
        error.add_note(TECHNICAL)
        error.__cause__ = RuntimeError(TECHNICAL)
        found.append(error)
    return found


@pytest.mark.parametrize("text", [*TEXTS, None], ids=lambda t: repr(t)[:30])
def test_what_reads_a_live_error_never_shows_text_it_is_given(text) -> None:  # noqa: ANN001
    assert page_errors.words(text) is None and page_errors.words(text, "Make it again.") is None  # type: ignore[arg-type]
    assert page_errors.page_text(text, OTHERWISE) == OTHERWISE  # type: ignore[arg-type]
    assert page_errors.out_of_memory(text) is False  # type: ignore[arg-type]


@pytest.mark.parametrize("error", errors(), ids=lambda e: f"{type(e).__name__}-{e.__dict__.get('user_words') is None}")
def test_what_reads_stored_text_never_shows_an_error_it_is_given(error) -> None:  # noqa: ANN001
    assert page_errors.stored_words(error) is None and page_errors.stored_words(error, "Make it again.") is None
    assert page_errors.stored_page_text(error, OTHERWISE) == OTHERWISE
    assert page_errors.stored_out_of_memory(error) is False


@pytest.mark.parametrize("error", errors(), ids=lambda e: f"{type(e).__name__}-{e.__dict__.get('user_words') is None}")
def test_each_kind_reads_its_own_as_it_did(error) -> None:  # noqa: ANN001
    """A live error shows its own words (or its class's fixed words), never its text; its record reads back the same
    where the page shows a record's words."""
    said = page_errors.words(error)
    assert said is None or said in (WORDS, "The video worker stopped unexpectedly.", "The GPU ran out of memory.") or (
        isinstance(error, WorkerMemoryError) and said == str(error))  # fmt: skip
    assert page_errors.page_text(error, OTHERWISE) == (said or OTHERWISE)
    assert page_errors.out_of_memory(error) is (isinstance(error, WorkerJobError) and error.code == "OOM")
    record = page_errors.recorded(error)
    if type(error).__name__ in page_errors._classes():  # noqa: SLF001 - the classes whose record the page reads
        assert page_errors.stored_words(record) == said and page_errors.stored_out_of_memory(record) is False
    assert page_errors.stored_out_of_memory(record) is (isinstance(error, WorkerJobError) and error.code == "OOM")


# --- an export ----------------------------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path):  # noqa: ANN001, ANN201
    rig = CastRig(tmp_path)
    app = rig.app(web_dist=rig.settings.repo_root / "no-dist")
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        assert c.get("/").status_code == 200
        c.rig = rig
        yield c


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("where", ["holding the segments", "joining them"])
def test_an_export_that_fails_says_only_its_words(client, tmp_path, monkeypatch, caplog, where, way) -> None:  # noqa: ANN001
    """Through the real routes: the answer that starts it (holding the segments fails at once) and the status asked
    for later (the join fails on its thread); the log has the whole error."""
    clip = tmp_path / "made-up.mp4"
    clip.write_bytes(b"a clip")
    monkeypatch.setattr(client.rig.runtime, "scene_list", lambda: [(SimpleNamespace(epoch=1), "")])
    monkeypatch.setattr(routes_timeline, "scene_media", lambda *a: (None, [export.ExportClip("e1", 1, clip, 48, 24)], []))
    jobs = client.app.state.exports
    error = odd(LeaseRefused if where == "holding the segments" else export.ExportError, way)
    monkeypatch.setattr(jobs, "_hold" if where == "holding the segments" else "_join", failing(error))
    with caplog.at_level(logging.WARNING):
        started = client.post("/api/scenes/1/export", json={})
        assert started.status_code == 202, started.text
        job = jobs.get(started.json()["id"])
        assert job.done.wait(TIMEOUT)
        status = client.get(f"/api/exports/{job.id}")
    said = WORDS if way == "words" else export.EXPORT_FAILED
    for answer in ((started,) if where == "holding the segments" else ()) + (status,):
        assert (answer.json()["state"], answer.json()["error"]) == ("failed", said)
        assert hidden(answer.text.replace(WORDS, "")), answer.text
    assert PRIVATE in caplog.text and job.error == said


# --- the model selection's refused files ------------------------------------------------------------------------------


@pytest.mark.parametrize("why", ["refused", "unreadable", "no words"])
def test_a_refused_part_file_is_said_in_words_beside_the_usable_one(tmp_path, monkeypatch, caplog, why) -> None:  # noqa: ANN001
    site = Site(tmp_path / "clone")
    folder = site.slot("video_vae")
    good, bad = (write_safetensors(folder / name, STRUCTURES["video_vae"]) for name in ("a.safetensors", "b.safetensors"))
    validate = overrides.validate_ltx_file
    error = {"refused": odd(overrides.SlotRejected), "unreadable": OSError(5, TECHNICAL, str(bad)),
             "no words": odd(overrides.SlotRejected, "no words")}[why]  # fmt: skip

    def check(slot: str, path: Path, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        if path.name == bad.name:
            raise error
        return validate(slot, path, *args, **kwargs)

    monkeypatch.setattr(overrides, "validate_ltx_file", check)
    with caplog.at_level(logging.WARNING):
        bundle = select_bundle(site.settings, "ltx", picks={"video_vae": bad.name})
    report = next(r for r in bundle.slots if r.slot == "video_vae")
    said = WORDS if why == "refused" else formats.UNREADABLE
    assert report.chosen == good.name and good.name in report.usable and bad.name not in report.usable
    assert dict(report.formats)[bad.name] == f"refused: {said}" and f"{bad.name} is refused: {said}" in report.notes
    shown = json.dumps(bundle.to_json())
    assert hidden(shown.replace(WORDS, "")), shown
    assert why == "refused" or TECHNICAL in caplog.text


# --- a direction's stored texts, as the page gets them --------------------------------------------------------------

OWN = "this director has no split request"  # a director's own words, kept without a class


class SayingDirector(FakeDirector):
    """Its direction fell back to the words as typed, and its split kept the direction whole, each saying why."""

    def split_direction(self, text: str) -> SplitResult:
        return SplitResult((text,), OWN, 1.0, self.bundle_id, "ab" * 32)

    def _result(self, *args):  # noqa: ANN002, ANN202
        return dataclasses.replace(super()._result(*args), enhanced=False, failure_reason="timeout")


def test_a_direction_s_stored_failures_are_read_as_stored_text(tmp_path) -> None:
    """Its director's failure and its split's (the state and the split's event), and its render that ran out of the
    card's memory (the state and the failure's event: the words and that it ran out)."""
    rig = Rig(tmp_path)
    rig.director = SayingDirector()
    with LiveServer(rig) as c:
        rig.runtime.set_split_directions(True)
        assert _seed(c).status_code == 202
        rig.runtime.wait_until(lambda s: s.epoch_status == "ready", TIMEOUT)
        with c.stream("GET", "/api/events", params={"after": 0}) as stream:
            made = c.post("/api/scene", json={"instruction": "she waves"}).json()["revision"]
            rig.wait_published(made)
            rig.runtime.renderer.render = failing(WorkerJobError(ErrorMessage("j", "OOM", TECHNICAL, False)))
            failed = c.post("/api/scene", json={"instruction": "she waits"}).json()["revision"]
            events, _ = _read_events(stream, lambda e: e["event"] == "revision.phase"
                                     and json.loads(e["data"])["data"].get("error") is not None)  # fmt: skip
        rig.runtime.wait_for_revision(failed, TIMEOUT)
        state = c.get("/api/state").json()
    told = [json.loads(e["data"]) for e in events]
    split = next(e for e in told if e["kind"] == "direction.split" and e["revision"] == made)
    assert split["data"]["failure"] == OWN
    phase = told[-1]
    assert (phase["error_text"], phase["out_of_memory"]) == ("The GPU ran out of memory.", True)
    views = {r["revision"]: r for r in state["revisions"]}
    assert views[made]["director_failure"] == "timeout" and views[made]["part"]["split"]["failure"] == OWN
    assert (views[failed]["error_text"], views[failed]["out_of_memory"]) == ("The GPU ran out of memory.", True)


def test_a_preview_says_why_its_director_did_not_direct_it(tmp_path) -> None:
    rig = KeyframeRig(tmp_path)
    rig.start()
    try:
        _scene(rig)
        resolve = rig.director.resolve_direction
        rig.director.resolve_direction = lambda *a, **k: dataclasses.replace(resolve(*a, **k), enhanced=False,
                                                                            failure_reason="timeout")  # fmt: skip
        rt = rig.runtime
        job = rt.wait_keyframe_job(rt.start_keyframe_preview("she stands")["id"], TIMEOUT)
    finally:
        rig.runtime.close()
    assert job["state"] == "done" and job["result"]["director"] == {"enhanced": False, "failure": "timeout"}
