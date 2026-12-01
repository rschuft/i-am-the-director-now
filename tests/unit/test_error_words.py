"""What the app shows or keeps of an error is the words the error was given for the user, never its own text.

Each place is given two made-up errors of a class it expects. The first has words, and another text of its own
(``str()``, arguments, a note and a technical cause): only its words are shown. The second has no words, as a technical
error has none: nothing of it is shown, the answer is the fixed plain one, or the place says what failed. No GPU."""

from __future__ import annotations

import json
import logging
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.domain.storyboard as storyboard
from i_am_the_director_now import page_errors
from i_am_the_director_now.application import models_in_use, storage
from i_am_the_director_now.application.runtime_keyframes import PREVIEW_UNDIRECTED
from i_am_the_director_now.application.runtime_storyboard import PICTURE_FAILED
from i_am_the_director_now.cast import geometry, triggers
from i_am_the_director_now.cast.library import CastRejected
from i_am_the_director_now.childproc import ProcessStuckError
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import NotFound, ReferencesChanged
from i_am_the_director_now.host_memory import HostMemoryError
from i_am_the_director_now.imagegen import detect, start_jobs, start_prompts, still
from i_am_the_director_now.imagegen.jobs import JobFailed
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import WorkerError
from i_am_the_director_now.media import anchors, export
from i_am_the_director_now.media.anchors import PictureRejected
from i_am_the_director_now.media.framing import FramingRejected
from i_am_the_director_now.media.keyframes import KeyframeMissing
from i_am_the_director_now.media.leases import LeaseRefused
from i_am_the_director_now.models import comfy_int8, containment, downloads, face_detector, formats, layout, lora
from i_am_the_director_now.models import overrides, picks, weight_formats
from i_am_the_director_now.models.hub_account import SignInRejected
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.server import routes_scene, routes_timeline
from i_am_the_director_now.server.events import InvalidResumePoint
from i_am_the_director_now.steering import split
from i_am_the_director_now.steering.prompt_loader import PromptRejected
from i_am_the_director_now.training import dataset, environment
from i_am_the_director_now.training import jobs as training

from .test_api import BASE, TIMEOUT, LiveServer, Rig, _read_events, _seed
from .test_card_memory import World
from .test_cast import CastRig
from .test_early_gpu_work import SEED, EarlySite
from .test_error_answers import BEAT, DRAFT, NOT_DONE, PICTURE, PRIVATE, ask, failing, hidden, unexpected
from .test_keyframes import KeyframeRig, _scene
from .test_model_overrides import STRUCTURES, Site, _director_pair, write_safetensors
from .test_page_errors import _plain
from .test_start_images import SIZE, StartRig, _runner, _wait
from .test_storyboard import SIZE as BOARD_SIZE
from .test_storyboard import _start_new_scene
from .test_storyboard_pictures import PictureRig, _new_board, prig  # noqa: F401 - a fixture
from .test_timeline import FakeJoin, _clip, _jobs
from .test_training import JobRig, job_rig  # noqa: F401 - a fixture
from .test_training_backgrounds import BgRig

WORDS = "Made-up words for the user: choose another one."
OFFER = {"text": WORDS, "enough_space": True, "space_text": "", "operation": downloads.VIDEO}
# The classes that take more than their words, and how one is made with them.
MADE: dict[type, Any] = {
    still.StillUnavailable: lambda kind, words: kind(still.MEMORY, words, {"made": 1}),
    HostMemoryError: lambda kind, words: kind(words, "ram", {}),
    downloads.ModelsNeeded: lambda kind, words: kind({**OFFER, "text": words}),
    training.ModelsNeeded: lambda kind, words: kind({**OFFER, "text": words}),
    InvalidResumePoint: lambda kind, words: kind(),
}
WAYS = ["words", "no words"]


def odd(kind: type[Exception], way: str = "words", words: str = WORDS) -> Exception:
    """An error of ``kind`` with ``words`` (or with none) whose own text is another, technical one. It is of a made-up
    class derived from ``kind``: no class of the app has another text than its words everywhere."""
    text = f"MadeUpInternalError: cannot open {PRIVATE}"
    made = type(kind.__name__, (kind,), {"__str__": lambda self: text, "__repr__": lambda self: text})
    error = MADE.get(kind, lambda cls, said: cls(said))(made, words)
    error.args = (text,)
    error.add_note(text)
    error.__cause__ = unexpected(OSError)
    if way == "no words":
        error.user_words = None
    return error


def whole(caplog: pytest.LogCaptureFixture) -> bool:
    """Whether the log has the error itself, with its traceback."""
    return any(r.exc_info and r.exc_info[1] is not None and r.exc_info[2] is not None and PRIVATE in str(r.exc_info[1])
               for r in caplog.records)  # fmt: skip


@pytest.fixture
def client(tmp_path):  # noqa: ANN001, ANN201
    """The app with a cast. A defect is answered as the browser gets it."""
    rig = CastRig(tmp_path)
    app = rig.app(web_dist=rig.settings.repo_root / "no-dist")
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        assert c.get("/").status_code == 200
        c.rig = rig
        yield c


# --- every answer that repeats an error's words ---------------------------------------------------------------------


def _service(**members: Any) -> SimpleNamespace:
    """A stand-in for a part of the runtime that this rig has none of."""
    return SimpleNamespace(**{"close": lambda *a, **k: None, "view": lambda: {}, **members})


def _set(path: str):  # noqa: ANN202
    """Make what ``path`` names under the runtime (an attribute, or one of an attribute) raise the error."""

    def fail(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
        owner, _, name = path.rpartition(".")
        if owner and getattr(rt, owner) is None:
            m.setattr(rt, owner, _service(**{name: failing(error)}))
        else:
            m.setattr(getattr(rt, owner) if owner else rt, name, failing(error))

    return fail


def _training(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    m.setattr(rt, "cast_view", dict)
    m.setattr(rt, "training", _service(start=failing(error)))


def _photos(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    m.setattr(rt, "cast_view", dict)
    m.setattr(rt, "start_images", _service(set_photos_mode=failing(error)))


def _start_image(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    m.setattr(rt, "start_images", _service(models_needed=lambda *a: (), start=failing(error), take=failing(error)))


def _gate(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    """Nothing to download, but a model downloaded earlier cannot be started."""
    m.setattr(rt, "video_model_gate", lambda: SimpleNamespace())
    m.setattr(rt, "needed_offer", lambda gates: None)
    m.setattr(rt, "models_gate", failing(error))


def _second_look(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    looks = iter([lambda: {"text": "she waves"}, failing(error)])
    m.setattr(rt, "storyboard_opening", lambda size: next(looks)())


def _prompt(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    m.setattr(rt.prompts, "loader", lambda prompt_id: SimpleNamespace(save=failing(error)))


def _export(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    m.setattr(rt, "scene_list", lambda: [(SimpleNamespace(epoch=1), "")])
    m.setattr(routes_timeline, "scene_media", lambda *a: (None, [], []))
    m.setattr(export.ExportJobs, "start", failing(error))


def _resume(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    m.setattr(routes_scene, "parse_resume_point", failing(error))


IMAGE, PIC = "unusable image: ", "unusable picture: "
YES = {"json": {"download": True}}
SAY = {"json": {"instruction": "x"}}
BOARD = {"files": {"storyboard": (None, "new")}}
FIT = {"files": {**PICTURE, "mode": (None, "fit"), "fit_mode": (None, "blurred")}}
TAKEN = {"files": {"start_image": (None, f"start_{'0' * 16}")}}
MODEL = {"json": {"model": "made-up"}}
# (the request, what fails, how to make it fail, and for each kind of error the status and what comes before its words)
ANSWERS: list[tuple[str, dict, str, Any, list[tuple[type, int, str]]]] = [
    ("POST /api/cast/actors", {"json": {"name": "Wren"}}, "create_actor", _set("cast.create_actor"),
     [(PictureRejected, 422, IMAGE), (CastRejected, 409, "")]),
    ("POST /api/cast/actors/made-up/train", {"json": {}}, "training", _training,
     [(training.ModelsNeeded, 409, ""), (training.TrainingRejected, 409, "")]),
    ("PUT /api/cast/generate-photos", {"json": {"mode": "cutout"}}, "photos", _photos, [(start_jobs.StartRejected, 422, "")]),
    ("POST /api/scene", SAY, "submit", _set("submit_instruction"),
     [(SubmissionRejected, 409, ""), (downloads.ModelsNeeded, 409, "")]),
    ("POST /api/scene", SAY, "gate", _set("video_model_gate"), [(SubmissionRejected, 409, "")]),
    ("POST /api/scene/start-again", {"json": {}}, "start_again", _set("start_again"), [(SubmissionRejected, 409, "")]),
    ("POST /api/scene/redo", {"json": {"slot": 1, "instruction": "x"}}, "gate", _set("video_model_gate"),
     [(SubmissionRejected, 409, "")]),
    ("POST /api/scene/retry", {"json": {"revision": 1}}, "retry", _set("retry"), [(SubmissionRejected, 409, "")]),
    ("PUT /api/scene/takes/1", {"json": {"revision": 1}}, "select_take", _set("select_take"),
     [(SubmissionRejected, 409, "")]),
    ("GET /api/events?after=0", {}, "resume", _resume, [(InvalidResumePoint, 400, "")]),
    ("POST /api/scene/queue/remove", {"json": {"revision": 1}}, "remove_queued", _set("remove_queued"),
     [(SubmissionRejected, 409, "")]),
    ("POST /api/scene/queue/clear", {"json": {"reason": "stop"}}, "clear_queue", _set("clear_queue"),
     [(SubmissionRejected, 409, "")]),
    ("POST /api/downloads/retry", {"json": {}}, "retry_download", _set("downloads.retry"),
     [(downloads.ModelsNeeded, 409, ""), (downloads.DownloadBusy, 409, ""), (downloads.DownloadRefused, 409, "")]),
    ("POST /api/settings/hub/sign-in", {"json": {"token": "x"}}, "sign_in", _set("hub_account.sign_in"),
     [(SignInRejected, 422, "")]),
    ("POST /api/settings/models/download", MODEL, "optional_model", _set("download_optional_model"),
     [(NotFound, 404, ""), (SubmissionRejected, 409, ""), (downloads.ModelsNeeded, 409, "")]),
    ("POST /api/downloads/length", YES, "length", _set("answer_length_question"),
     [(downloads.ModelsNeeded, 409, ""), (SubmissionRejected, 409, "")]),
    ("POST /api/downloads/director", YES, "director", _set("download_director"), [(SubmissionRejected, 409, "")]),
    ("POST /api/downloads/detection", YES, "detector", _set("download_detector"), [(SubmissionRejected, 409, "")]),
    ("POST /api/keyframes/discard", {"json": {"id": DRAFT}}, "keyframe", _set("discard_keyframe"),
     [(SubmissionRejected, 409, ""), (PictureRejected, 422, PIC), (NotFound, 404, "")]),
    ("POST /api/playback", {"json": {"holder": "h", "action": "heartbeat"}}, "playback", _set("playback_heartbeat"),
     [(LeaseRefused, 429, "")]),
    ("PATCH /api/references/r", {"json": {"label": "x"}}, "reference", _set("edit_reference"),
     [(PictureRejected, 422, IMAGE), (SubmissionRejected, 409, "")]),
    ("POST /api/seed", {"files": PICTURE}, "submit_seed", _set("submit_seed"),
     [(PictureRejected, 422, IMAGE), (SubmissionRejected, 422, "")]),
    ("POST /api/seed", {"files": PICTURE}, "gate", _set("video_model_gate"), [(SubmissionRejected, 409, "")]),
    ("POST /api/seed", {"files": PICTURE}, "models_gate", _gate, [(SubmissionRejected, 409, "")]),
    ("POST /api/seed", BOARD, "opening", _set("storyboard_opening"), [(SubmissionRejected, 409, "")]),
    ("POST /api/seed", BOARD, "opening_again", _second_look, [(SubmissionRejected, 409, "")]),
    ("POST /api/seed", TAKEN, "take", _start_image, [(start_jobs.StartRejected, 409, "")]),
    ("POST /api/seed/start-image", FIT, "start_image", _start_image, [(start_jobs.StartRejected, 409, "")]),
    ("POST /api/seed/frame", {"files": PICTURE}, "propose_frame", _set("propose_frame"),
     [(PictureRejected, 422, IMAGE), (SubmissionRejected, 422, "")]),
    ("PUT /api/settings/model-pick", {"json": {"key": "k", "choice": "c"}}, "pick", _set("set_model_pick"),
     [(SubmissionRejected, 409, "")]),
    ("PUT /api/settings/lora-strength", {"json": {"key": "k", "value": 1}}, "checked",
     lambda m, rt, error: m.setattr(picks, "checked_strength", failing(error)), [(picks.StrengthRejected, 422, "")]),
    ("PUT /api/settings/lora-strength", {"json": {"key": "k", "value": 1}}, "strength", _set("set_lora_strength"),
     [(SubmissionRejected, 409, "")]),
    ("PUT /api/settings/split-directions", {"json": {"enabled": True}}, "split", _set("set_split_directions"),
     [(SubmissionRejected, 409, "")]),
    ("PUT /api/settings/segment-length", {"json": {"longest_s": 4}}, "longest", _set("set_segment_length"),
     [(SubmissionRejected, 409, "")]),
    ("PUT /api/settings/prompts/director", {"json": {"text": "x"}}, "prompt", _prompt, [(PromptRejected, 422, "")]),
    ("GET /api/storyboard", {}, "storyboard", _set("storyboard_view"),
     [(SubmissionRejected, 409, ""), (PictureRejected, 422, PIC), (NotFound, 404, "")]),
    ("POST /api/storyboard/render", {"json": {"direct": True}}, "gate", _set("video_model_gate"),
     [(SubmissionRejected, 409, "")]),
    ("POST /api/storyboard/render", {"json": {"direct": True}}, "render", _set("render_storyboard"),
     [(NotFound, 404, ""), (SubmissionRejected, 409, "")]),
    ("POST /api/scenes/1/export", {"json": {}}, "export", _export,
     [(export.ExportBusy, 409, ""), (export.ExportError, 422, "")]),
    ("GET /api/deletion?kind=all", {}, "deletion", _set("delete_preview"),
     [(NotFound, 404, ""), (SubmissionRejected, 409, "")]),
]
EACH = [(r, kw, how, kind, status, before) for r, kw, _, how, kinds in ANSWERS for kind, status, before in kinds]
IDS = [f"{r.split()[1].split('?')[0]}-{what}-{kind.__module__.rpartition('.')[2]}.{kind.__name__}"
       for r, _, what, _, kinds in ANSWERS for kind, _, _ in kinds]  # fmt: skip


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(("request_", "kwargs", "fail", "kind", "status", "before"), EACH, ids=IDS)
def test_an_answer_has_an_error_s_words_never_its_text(client, monkeypatch, caplog, request_, kwargs, fail, kind,
                                                       status, before, way) -> None:  # noqa: ANN001
    fail(monkeypatch, client.rig.runtime, odd(kind, way))
    answer = ask(client, request_, kwargs)
    assert hidden(answer.text.replace(WORDS, "")), answer.text
    if way == "words":
        words = "invalid event id; reload the page" if kind is InvalidResumePoint else WORDS
        assert (answer.status_code, answer.json()["detail"]) == (status, before + words)
        assert ("models_needed" in answer.json()) is issubclass(kind, downloads.ModelsNeeded | training.ModelsNeeded)
    else:
        assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
        assert whole(caplog)


# --- an error made from another one ---------------------------------------------------------------------------------


def _normalize(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    m.setattr(rt.media, "normalize_upload", failing(error))


def _coordinator(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    """The runtime finds the references right, the coordinator does not."""
    checks = iter([refs.check_set, failing(error)])
    m.setattr(refs, "check_set", lambda *a: next(checks)(*a))


WRAPPED = [
    # (the request, how it fails further down, the first error's kind, the status, what comes before its words)
    ("PUT /api/settings/segment-length", {"json": {"longest_s": 4}},
     lambda m, rt, e: m.setattr(recipe, "check_longest_s", failing(e)), recipe.ChoiceRejected, 409, ""),
    ("POST /api/seed", {"files": PICTURE}, lambda m, rt, e: m.setattr(recipe, "check_size", failing(e)),
     recipe.ChoiceRejected, 422, ""),
    ("POST /api/seed/frame", {"files": PICTURE}, lambda m, rt, e: m.setattr(recipe, "check_size", failing(e)),
     recipe.ChoiceRejected, 422, ""),
    ("PUT /api/storyboard/start", {"files": PICTURE}, lambda m, rt, e: m.setattr(recipe, "check_size", failing(e)),
     recipe.ChoiceRejected, 409, ""),
    ("POST /api/seed", {"files": PICTURE}, lambda m, rt, e: m.setattr(refs, "check_set", failing(e)),
     refs.ReferenceRejected, 422, ""),
    ("POST /api/seed", {"files": PICTURE}, _coordinator, refs.ReferenceRejected, 422, ""),
    ("PUT /api/storyboard/start", {"files": PICTURE}, _normalize, PictureRejected, 409, IMAGE),
    ("POST /api/keyframes/preview",
     {"files": {**PICTURE, "opening": (None, "true"), "text": (None, "x"), "direct": (None, "true")}},
     _normalize, PictureRejected, 409, IMAGE),
    ("PUT /api/storyboard/start", {"files": PICTURE}, _set("_keyframes.store_draft"), PictureRejected, 409, PIC),
    ("POST /api/keyframes/upload", {"files": {**PICTURE, "opening": (None, "true")}}, _set("_keyframes.store_draft"),
     PictureRejected, 409, PIC),
    ("POST /api/keyframes/discard", {"json": {"id": DRAFT}}, _set("_keyframes.discard_draft"), KeyframeMissing, 409, ""),
    (f"PATCH /api/storyboard/beats/{BEAT}", {"json": {"scope": "new", "keyframe": DRAFT}},
     _set("_keyframes.draft"), KeyframeMissing, 409, ""),
    ("POST /api/storyboard/beats", {"json": {"scope": "new", "text": "x"}},
     lambda m, rt, e: m.setattr(storyboard, "beat", failing(e)), storyboard.StoryboardRejected, 409, ""),
    ("POST /api/cast/actors", {"json": {"name": "Wren"}}, lambda m, rt, e: m.setattr(refs, "checked_label", failing(e)),
     refs.ReferenceRejected, 409, ""),
]  # fmt: skip


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(("request_", "kwargs", "fail", "kind", "status", "before"), WRAPPED,
                         ids=[f"{r.split()[1]}-{kind.__name__}-{n}" for n, (r, _, _, kind, _, _) in enumerate(WRAPPED)])
def test_an_error_made_from_another_gets_its_words_never_its_text(client, monkeypatch, caplog, request_, kwargs, fail,
                                                                  kind, status, before, way) -> None:  # noqa: ANN001
    fail(monkeypatch, client.rig.runtime, odd(kind, way))
    answer = ask(client, request_, kwargs)
    assert hidden(answer.text.replace(WORDS, "")), answer.text
    if way == "words":  # (the Cast says "an actor" where a label's rule says "a reference": below)
        assert (answer.status_code, answer.json()["detail"]) == (status, before + WORDS)
    else:
        assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
        assert whole(caplog)


def test_a_made_error_still_says_it_in_its_own_place_s_words(client, monkeypatch) -> None:  # noqa: ANN001
    """The Cast says "an actor" where the rule for labels says "a reference"."""
    answer = client.post("/api/cast/actors", json={"name": " "})
    assert (answer.status_code, answer.json()["detail"]) == (409, "an actor needs a short label, for example a name")
    monkeypatch.setattr(refs, "checked_label", failing(odd(refs.ReferenceRejected, words="a reference label is made up")))
    answer = client.post("/api/cast/actors", json={"name": "Wren"})
    assert (answer.status_code, answer.json()["detail"]) == (409, "an actor's name is made up")


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("gate_kind", [downloads.DownloadBusy, downloads.DownloadRefused])
def test_a_download_that_cannot_start_says_its_words(client, monkeypatch, gate_kind, way) -> None:  # noqa: ANN001
    rt = client.rig.runtime
    offer = {**OFFER, "models": [{"name": "made-up"}]}
    monkeypatch.setattr(rt, "needed_offer", lambda gates: offer)
    monkeypatch.setattr(rt, "downloads", _service(start=failing(odd(gate_kind, way))))
    with pytest.raises(SubmissionRejected if way == "words" else gate_kind) as raised:
        rt.models_gate([SimpleNamespace(op=downloads.VIDEO, names=("made-up",))], True, dict)
    assert page_errors.words(raised.value) == (WORDS if way == "words" else None)


@pytest.mark.parametrize("way", WAYS)
def test_the_models_of_a_folder_say_an_error_s_words(tmp_path, monkeypatch, caplog, way) -> None:  # noqa: ANN001
    """The reasons of refused model files, LoRAs and folders, in the launch's report and in Settings > Models."""
    words = WORDS if way == "words" else formats.UNREADABLE
    path = tmp_path / "made-up.safetensors"
    path.write_bytes((10).to_bytes(8, "little") + b"{}        ")
    error = odd(formats.FormatError, way)
    for module in (lora, overrides, detect):
        monkeypatch.setattr(module, "read_safetensors_header", failing(error))
    with pytest.raises(lora.LoraRejected) as refused:
        lora._identity("made-up", path, None, dict, str, "made-up")  # noqa: SLF001
    assert page_errors.words(refused.value) == f"made-up.safetensors: {words}"
    with pytest.raises(overrides.SlotRejected) as refused:
        overrides.validate_ltx_file("transformer", path, {}, None)
    assert page_errors.words(refused.value) == f"made-up.safetensors: {words}"
    with pytest.raises(detect.ImageModelRejected) as refused:
        detect.detect_single(tmp_path, path, {})
    assert page_errors.words(refused.value) == f"made-up.safetensors is not a complete safetensors file: {words}"
    monkeypatch.setattr(lora, "_validate_file", failing(odd(lora.LoraRejected, way)))
    (found,) = lora.collect_loras(tmp_path, dict, str)
    assert found.reason == words
    for reason in (formats.refusal(error), overrides._plain_format(error, dict).removeprefix("refused: ")):  # noqa: SLF001
        assert reason == words
    outcome = picks.run_chain(["made-up"], None, failing(odd(overrides.SlotRejected, way)), (overrides.SlotRejected,),
                              reason=formats.refusal)  # fmt: skip
    assert outcome.refused == (("made-up", words),) and outcome.notes[0] == f"made-up is refused: {words}"
    assert way == "words" or PRIVATE in caplog.text


@pytest.mark.parametrize("way", WAYS)
def test_a_video_model_s_folder_says_an_error_s_words(tmp_path, monkeypatch, way) -> None:  # noqa: ANN001
    folder = layout.kind_root(tmp_path, layout.OVERRIDE, layout.VIDEO) / "made-up"
    (folder / "transformer").mkdir(parents=True)
    (folder / "transformer" / "a.safetensors").write_bytes(b"x")
    monkeypatch.setattr(containment, "read_video_manifest", failing(odd(containment.ModelRefused, way)))
    models = containment.scan_video(tmp_path)
    refused = [m.refused for m in models if m.name == "made-up"]
    assert refused == [WORDS if way == "words" else formats.UNREADABLE]


@pytest.mark.parametrize("way", WAYS)
def test_a_director_s_folder_and_files_say_an_error_s_words(tmp_path, monkeypatch, way) -> None:  # noqa: ANN001
    words = WORDS if way == "words" else formats.UNREADABLE
    folder = layout.kind_root(tmp_path, layout.OVERRIDE, layout.LANGUAGE) / "made-up"
    folder.mkdir(parents=True)
    path = folder / "a.gguf"
    path.write_bytes(b"x")
    with monkeypatch.context() as m:
        m.setattr(containment, "classify_gguf", failing(odd(containment.ModelRefused, way)))
        (model,) = containment.scan_language(tmp_path)
    assert model.refused.endswith(f": {words}") and hidden(model.refused.replace("made-up", "").replace(WORDS, ""))
    for module in (containment, overrides):
        monkeypatch.setattr(module, "sniff", lambda path: "gguf")
        monkeypatch.setattr(module, "read_gguf_header", failing(odd(formats.FormatError, way)))
    with pytest.raises(containment.ModelRefused) as refused:
        containment.classify_gguf([path])
    assert page_errors.words(refused.value) == f"a.gguf: {words}"
    with pytest.raises(overrides.SlotRejected) as refused:
        overrides.validate_director_pair(path, path, dict, dict)
    assert page_errors.words(refused.value) == f"a.gguf: {words}"
    monkeypatch.setattr(overrides, "sniff", lambda path: "safetensors")
    monkeypatch.setattr(overrides, "read_safetensors_header", lambda path: None)
    monkeypatch.setattr(overrides, "detect_file", failing(odd(weight_formats.UnsupportedFormat, way)))
    default = SimpleNamespace(structure=dict)
    with pytest.raises(overrides.SlotRejected) as refused:
        overrides.validate_ltx_file("transformer", path, {"transformer": lambda: default}, None)
    assert page_errors.words(refused.value) == f"a.gguf uses an unsupported weight format: {words}"


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(("fails", "bundle"), [("validate_ltx_file", "ltx"), ("_chosen_notes", "ltx"),
                                               ("validate_director_pair", "director")],
                         ids=["a part", "a video model", "the director"])  # fmt: skip
def test_a_launch_s_selection_says_an_error_s_words(tmp_path, monkeypatch, fails, bundle, way) -> None:  # noqa: ANN001
    """The real selection of a part's file, a video model and the director, as the state's diagnostics have it."""
    site = Site(tmp_path / "clone")
    if bundle == "director":
        _director_pair(site)
    else:
        write_safetensors(site.slot("video_vae") / "made.safetensors", STRUCTURES["video_vae"])
    monkeypatch.setattr(overrides, fails, failing(odd(overrides.SlotRejected, way)))
    shown = json.dumps(select_bundle(site.settings, bundle).to_json())
    assert (WORDS if way == "words" else formats.UNREADABLE) in shown and hidden(shown.replace(WORDS, "")), shown


def test_where_a_toml_file_is_wrong_is_still_said(tmp_path) -> None:
    path = tmp_path / "manifest.toml"
    path.write_text('kind = "lora"\nfamily klein\n', encoding="utf-8")
    for read, refused in ((lambda: overrides.read_manifest(path, {"kind"}), overrides.SlotRejected),
                          (lambda: lora.read_lora_manifest(path), lora.LoraRejected)):  # fmt: skip
        with pytest.raises(refused) as said:
            read()
        assert page_errors.words(said.value) == ("manifest.toml is not valid TOML: Expected '=' after a key in a key/value pair "
                                         "(at line 2, column 8)")  # fmt: skip


@pytest.mark.parametrize("way", WAYS)
def test_an_image_model_s_folders_and_a_weight_format_say_an_error_s_words(tmp_path, monkeypatch, way) -> None:  # noqa: ANN001
    monkeypatch.setattr(detect, "diffusers_model", failing(odd(detect.ImageModelRejected, way)))
    entry = detect._Entry("made-up", tmp_path, layout.OVERRIDE, "x", None, {}, tmp_path / "model_index.json", {})  # noqa: SLF001
    with pytest.raises(detect.ImageModelRejected) as refused:
        detect._merge_model("made-up", [entry])  # noqa: SLF001
    assert page_errors.words(refused.value) == (f"incomplete: {WORDS}" if way == "words" else None)
    path = tmp_path / "made-up.safetensors"
    path.write_bytes((10).to_bytes(8, "little") + b"{}        ")
    monkeypatch.setattr(lora, "detect", failing(odd(lora.LoraRejected, way)))
    with pytest.raises(lora.LoraRejected) as refused:
        lora._identity("made-up", path, None, dict, str, "made-up")  # noqa: SLF001
    assert page_errors.words(refused.value) == (f"made-up.safetensors {WORDS}" if way == "words" else None)
    error = odd(comfy_int8.ComfyQuantRefused, way)
    monkeypatch.setattr(comfy_int8, "decode_config", failing(error))
    header = formats.SafetensorsHeader({"a.weight": formats.SafeTensor("U8", (1,), 0, 1),
                                        "a.comfy_quant": formats.SafeTensor("U8", (1,), 1, 2)}, {}, 8, 10)  # fmt: skip
    with pytest.raises(weight_formats.UnsupportedFormat if way == "words" else comfy_int8.ComfyQuantRefused) as raised:
        weight_formats.detect(header, {}, lambda name: b"x")
    assert page_errors.words(raised.value) == WORDS if way == "words" else raised.value is error


@pytest.mark.parametrize("way", WAYS)
def test_the_face_detector_says_an_error_s_words(client, tmp_path, monkeypatch, caplog, way) -> None:  # noqa: ANN001
    error = odd(face_detector.DetectorUnavailable, way)
    library = client.rig.runtime.cast
    monkeypatch.setattr(library, "_detector", None)
    monkeypatch.setattr(library, "_detector_factory", failing(error))
    note = library.detector_view()["note"]
    words = WORDS if way == "words" else "the face detector did not start"
    assert note == f"No face boxes are proposed: {words}. Draw each box by hand."
    assert PRIVATE in caplog.text
    monkeypatch.setattr(face_detector, "verified_model", failing(error))
    context = SimpleNamespace(settings=client.rig.settings)
    if way == "words":
        group = models_in_use.helper_group(context)
        assert next(c for c in group["components"] if c["id"] == "face-detector")["notes"] == [WORDS]
    else:
        with pytest.raises(face_detector.DetectorUnavailable) as raised:
            models_in_use.helper_group(context)
        assert raised.value is error


# --- what is kept and shown later -----------------------------------------------------------------------------------


@pytest.fixture
def krig(tmp_path):  # noqa: ANN001, ANN201
    rig = KeyframeRig(tmp_path)
    rig.start()
    _scene(rig)
    yield rig
    rig.runtime.close()


@pytest.mark.parametrize("way", WAYS)
def test_an_end_picture_and_a_preview_keep_an_error_s_words(krig, caplog, way) -> None:  # noqa: ANN001
    rt = krig.runtime
    krig.stills.make = failing(odd(still.StillUnavailable, way))
    edit = rt.wait_keyframe_job(rt.start_keyframe_edit("last", "she stands")["id"], TIMEOUT)
    assert (edit["state"], edit["error_code"]) == ("failed", still.MEMORY)
    assert edit["error"] == (WORDS if way == "words" else still.EDIT_FAILED)
    for kind in (HostMemoryError, ProcessStuckError):
        krig.renderer.render = failing(odd(kind, way))
        job = rt.wait_keyframe_job(rt.start_keyframe_preview("she stands", direct=True)["id"], TIMEOUT)
        assert job["state"] == "failed" and hidden(json.dumps(job).replace(WORDS, "")), job
        assert job["error"] == WORDS if way == "words" else "Make the preview again." in job["error"]
    krig.director.resolve_direction = failing(odd(SubmissionRejected, way))  # before the preview's render
    job = rt.wait_keyframe_job(rt.start_keyframe_preview("she stands")["id"], TIMEOUT)
    assert job["error"] == (WORDS if way == "words" else PREVIEW_UNDIRECTED)
    assert caplog.text.count(PRIVATE) >= 4 and (way == "words" or whole(caplog))
    rt._keyframes.bind = failing(odd(KeyframeMissing, way))  # noqa: SLF001 - and a render's end picture
    _, kept = rt._keyframe_plan(SimpleNamespace(job_id="made-up", keyframe={"source": "upload"}))  # noqa: SLF001
    assert kept["reason"] == (WORDS if way == "words" else "its file could not be read")
    rt._keyframes.draft = failing(odd(KeyframeMissing, way))  # noqa: SLF001 - and what an edit starts from
    with pytest.raises(SubmissionRejected if way == "words" else KeyframeMissing) as raised:
        rt.start_keyframe_edit("keyframe", "she stands", keyframe=DRAFT)
    assert page_errors.words(raised.value) == (WORDS if way == "words" else None)


@pytest.mark.parametrize("way", WAYS)
def test_a_beat_keeps_an_error_s_words(prig: PictureRig, way) -> None:  # noqa: F811, ANN001
    """Its end picture's, and why it was not sent to the video model."""
    rt = prig.runtime
    _, beats = _new_board(prig, "she stands up", "she waves")
    prig.stills.make = failing(odd(still.StillStopped, way))
    rt.make_beat_picture("new", beats[0], size=BOARD_SIZE)
    picture = rt.wait_beat_picture(beats[0], TIMEOUT)
    assert picture["state"] == "failed"
    assert picture["error"] == (WORDS if way == "words" else still.EDIT_FAILED)
    rt._describe_end = failing(odd(SubmissionRejected, way))  # noqa: SLF001 - before the image model
    rt.make_beat_picture("new", beats[0], size=BOARD_SIZE)
    assert rt.wait_beat_picture(beats[0], TIMEOUT)["error"] == (WORDS if way == "words" else PICTURE_FAILED)
    revision, _ = _start_new_scene(rt)
    prig.published(revision)
    view = rt.add_beat("scene", text="she sits")
    rt.submit_instruction = failing(odd(SubmissionRejected, way))
    with nullcontext() if way == "words" else pytest.raises(SubmissionRejected):
        rt.render_storyboard(start=view["beats"][-1]["id"], direct=True)
    last = rt.storyboard_view("scene")["beats"][-1]
    assert last["note"] == (f"not sent: {WORDS}" if way == "words" else None)
    assert hidden(json.dumps(rt._board(rt._board_key("scene")[0])).replace(WORDS, ""))  # noqa: SLF001


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(("where", "kind"), [("render", HostMemoryError), ("publish", ProcessStuckError)])
def test_a_direction_keeps_an_error_s_words_and_its_events_have_them(tmp_path, caplog, where, kind, way) -> None:  # noqa: ANN001
    rig = Rig(tmp_path)
    with LiveServer(rig) as c, caplog.at_level(logging.INFO):
        assert _seed(c).status_code == 202
        rig.runtime.wait_until(lambda s: s.epoch_status == "ready", TIMEOUT)
        setattr(rig.runtime.renderer if where == "render" else rig.runtime.media, where, failing(odd(kind, way)))
        with c.stream("GET", "/api/events", params={"after": 0}) as stream:
            failed = c.post("/api/scene", json={"instruction": "she waits"}).json()["revision"]
            events, _ = _read_events(stream, lambda e: e["event"] == "revision.phase"
                                     and json.loads(e["data"])["data"].get("error") is not None)  # fmt: skip
        record = rig.runtime.wait_for_revision(failed, TIMEOUT)
        state, history = c.get("/api/state").json(), c.get("/api/history").json()
    told = json.loads(events[-1]["data"])
    words = WORDS if way == "words" else None
    assert record.error == f"{kind.__name__}:{f' {WORDS}' if words else ''}"
    assert (told["data"]["error"], told["error_text"]) == (record.error, words)
    assert state["last_error"] == state["last_error_text"] == words
    for body in (state, history):
        view = next(r for r in body["revisions"] if r["revision"] == failed)
        assert (view["error"], view["error_text"]) == (record.error, words)
    assert hidden(json.dumps([told, state, history]).replace(WORDS, ""))


@pytest.mark.parametrize("way", WAYS)
def test_a_director_s_failures_keep_an_error_s_words(tmp_path, way) -> None:  # noqa: ANN001
    rig = Rig(tmp_path)
    with LiveServer(rig) as c:
        assert _seed(c).status_code == 202
        rt = rig.runtime
        rt.wait_until(lambda s: s.epoch_status == "ready", TIMEOUT)
        rt.director.resolve_direction = failing(odd(SubmissionRejected, way))
        failed = c.post("/api/scene", json={"instruction": "she waits"}).json()["revision"]
        record = rt.wait_for_revision(failed, TIMEOUT)
        state = c.get("/api/state").json()
    view = next(r for r in state["revisions"] if r["revision"] == failed)
    assert view["error_text"] == (WORDS if way == "words" else None)
    if way == "words":
        assert record.error == WORDS and hidden(json.dumps(state).replace(WORDS, ""))


@pytest.mark.parametrize("way", WAYS)
def test_a_failed_split_keeps_an_error_s_words(way) -> None:  # noqa: ANN001
    from i_am_the_director_now.server.views import part_view

    result = split.split_with(SimpleNamespace(), "made-up", SimpleNamespace(text="x", sha256="0"), "she waves",
                              build_payload=failing(odd(ProcessStuckError, way)), errors=(Exception,))  # fmt: skip
    assert result.beats == ("she waves",) and hidden(result.failure.replace(WORDS, ""))
    shown = part_view({"split": result.record()})["split"]["failure"]
    assert shown == (WORDS if way == "words" else None)


def test_a_technical_error_whose_class_is_named_like_a_user_error_shows_nothing() -> None:
    """A stored error is text: its class's name alone must not make a technical message the app's own words."""
    from i_am_the_director_now.application.runtime_support import director_failure
    from i_am_the_director_now.server.views import failure_view

    error = type("HostMemoryError", (RuntimeError,), {})(f"cannot open {PRIVATE}")
    assert failure_view(director_failure(error))["error_text"] is None


@pytest.mark.parametrize("way", WAYS)
def test_a_starting_image_keeps_an_error_s_words(tmp_path, caplog, monkeypatch, way) -> None:  # noqa: ANN001
    runner, _ = _runner(tmp_path)
    monkeypatch.setattr(runner, "_compose", failing(odd(JobFailed, way)))
    runner.start(start_jobs.GENERATE, size=SIZE, text="A lighthouse on a cliff at dusk.")
    _wait(runner)
    message = runner.view()["last"]["message"]
    assert message.startswith("The starting image failed while") and hidden(message.replace(WORDS, "")), message
    assert message.endswith(f": {WORDS}") is (way == "words")
    _plain(message)
    assert PRIVATE in caplog.text


@pytest.mark.parametrize("way", WAYS)
def test_what_a_starting_image_refuses_has_an_error_s_words(tmp_path, monkeypatch, caplog, way) -> None:  # noqa: ANN001
    rig = StartRig(tmp_path)
    app = rig.app(web_dist=rig.settings.repo_root / "no-dist")
    generate = {"files": {"mode": (None, "generate"), "text": (None, "A lighthouse.")}}
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        assert c.get("/").status_code == 200
        for target, name, kind, request, before in (
            (start_jobs.start_compose, "decoded", PictureRejected, FIT, IMAGE),
            (start_prompts, "text_of", start_prompts.TextRejected, generate, ""),
        ):
            monkeypatch.setattr(target, name, failing(odd(kind, way)))
            answer = c.post("/api/seed/start-image", **request)
            assert hidden(answer.text.replace(WORDS, "")), answer.text
            if way == "words":
                assert (answer.status_code, answer.json()["detail"]) == (409, before + WORDS)
            else:
                assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE}) and whole(caplog)


@pytest.mark.parametrize("way", WAYS)
def test_a_training_keeps_an_error_s_words(job_rig: JobRig, caplog, monkeypatch, way) -> None:  # noqa: F811, ANN001
    actor = job_rig.actor()

    def run() -> str:
        job_rig.runner.start(actor)
        row = job_rig.wait()
        assert row["state"] == "failed" and hidden(row["message"].replace(WORDS, "")), row["message"]
        assert WORDS in row["message"] if way == "words" else training.TRAIN_AGAIN in row["message"]
        return row["message"]

    job_rig.runner._assets = failing(odd(training.TrainingFailed, way))  # noqa: SLF001
    assert run().startswith("Training failed while")
    job_rig.runner = job_rig.make_runner()
    monkeypatch.setattr(job_rig.runner.host, "stop_renderer", failing(odd(ProcessStuckError, way)))
    run()
    job_rig.runner = job_rig.make_runner()
    monkeypatch.setattr(dataset, "write_dataset", failing(odd(dataset.DatasetRejected, way)))
    run()
    assert caplog.text.count(PRIVATE) >= 1


@pytest.mark.parametrize("way", WAYS)
def test_a_training_s_environment_and_its_background_step_keep_an_error_s_words(tmp_path, monkeypatch, way) -> None:  # noqa: ANN001
    rig = BgRig(tmp_path)
    try:
        rig.runner.set_background_mode("grey")
        phase, fail = rig.runner._phase, failing(odd(training.TrainingFailed, way))  # noqa: SLF001
        rig.runner._phase = lambda live, python, command, *a, **k: (  # noqa: SLF001
            fail() if command == "backgrounds" else phase(live, python, command, *a, **k))  # fmt: skip
        actor = rig.actor()
        rig.runner.start(actor)
        reason = rig.wait()["dataset"]["backgrounds"]["reason"]
        assert reason == f"the background step failed{f': {WORDS}' if way == 'words' else ''}"
        rig.runner = rig.make_runner()
        rig.runner._environment = None  # noqa: SLF001
        monkeypatch.setattr(training, "default_environment", failing(odd(environment.InUse, way)))
        rig.runner.start(actor)
        message = rig.wait()["message"]
        assert message.endswith(f": {WORDS if way == 'words' else training.CHECK_FAILED}"), message
    finally:
        rig.close()


@pytest.mark.parametrize("way", WAYS)
def test_a_cut_out_step_keeps_an_error_s_words(tmp_path, monkeypatch, way) -> None:  # noqa: ANN001
    runner, _ = _runner(tmp_path)
    monkeypatch.setattr(runner, "_set", lambda live, state: None)
    monkeypatch.setattr(start_jobs.sources, "prepare", lambda *a, **k: None)
    monkeypatch.setattr(start_jobs.cutouts, "write_inputs", failing(odd(JobFailed, way)))
    cut = start_jobs.cutouts.CUTOUT
    live = SimpleNamespace(sources_plan={"asked": cut, "used": cut, "reason": None, "model": None}, record={}, job_id="x",
                           picked=[(SimpleNamespace(photo_id="p"), tmp_path)], folder=tmp_path, cut_done=0, cut_total=0,
                           cancel=threading.Event())  # fmt: skip
    runner._cut_out(live)  # noqa: SLF001
    reason = f"the cut-out step failed{f': {WORDS}' if way == 'words' else ''}"
    assert live.sources_plan["reason"] == live.record["sources_reason"] == reason


@pytest.mark.parametrize("way", WAYS)
def test_what_waited_for_a_download_keeps_an_error_s_words(caplog, way) -> None:  # noqa: ANN001
    service = downloads.ModelDownloads.__new__(downloads.ModelDownloads)
    service._lock = threading.RLock()  # noqa: SLF001
    service._settled, service._closed, service._ending = threading.Condition(service._lock), False, 0  # noqa: SLF001
    request = SimpleNamespace(op=downloads.VIDEO, key=None, on_ready=failing(odd(SubmissionRejected, way)))
    service._end(SimpleNamespace(request=request, models=[], cancel=threading.Event(), failure=None), 0)  # noqa: SLF001
    message = service._last["message"]  # noqa: SLF001
    assert message.startswith("The models are downloaded, but") and hidden(message.replace(WORDS, ""))
    assert message.endswith(f": {WORDS}") is (way == "words") and PRIVATE in caplog.text


@pytest.mark.parametrize("way", WAYS)
def test_an_export_keeps_an_error_s_words(tmp_path, caplog, way) -> None:  # noqa: ANN001
    join = FakeJoin()
    join.error = odd(export.ExportError, way)
    jobs, _, _ = _jobs(tmp_path, join)
    refused = export.ExportJobs(tmp_path / "refused", FakeJoin(), failing(odd(LeaseRefused, way)), lambda holder: None)
    for each in (jobs, refused):  # while it joins, and before that
        job = each.start(1, [_clip(tmp_path, "e1-r1", 1)], [])
        assert job.done.wait(TIMEOUT)
        assert job.view()["error"] == (WORDS if way == "words" else export.EXPORT_FAILED)
    assert caplog.text.count(PRIVATE) >= 2


@pytest.mark.parametrize("way", WAYS)
def test_a_clean_up_keeps_an_error_s_words(tmp_path, monkeypatch, caplog, way) -> None:  # noqa: ANN001
    item = storage.Item("one", (), 0, failing(odd(SubmissionRejected, way)))
    monkeypatch.setitem(storage.PLANNERS, storage.PREVIEWS_CACHES, lambda places, ctx: storage.Plan(
        storage.PREVIEWS_CACHES, [item]))  # fmt: skip
    report = storage.run(storage.PREVIEWS_CACHES, SimpleNamespace(), SimpleNamespace())
    assert report["failed"] == ["one"] and report["notes"] == ([WORDS] if way == "words" else [])
    assert PRIVATE in caplog.text


@pytest.mark.parametrize("way", WAYS)
def test_the_image_model_s_early_load_keeps_an_error_s_words(tmp_path, way) -> None:  # noqa: ANN001
    site = EarlySite(tmp_path)
    runtime = site.start()
    try:
        site.published(runtime.submit_seed(site.image, SEED))
        site.stills.preload = failing(odd(still.StillUnavailable, way))
        runtime.prepare_keyframe_edit()
        runtime.wait_until(lambda _: bool(runtime.prepared), TIMEOUT)
        runtime.wait_prepared(TIMEOUT)
        last = runtime.gpu_view()["last"]
    finally:
        runtime.close()
    words = WORDS if way == "words" else "the image model was not loaded early"
    assert (last["released"], last["detail"]) == (still.MEMORY, words) and hidden(json.dumps(last).replace(WORDS, ""))


def test_an_end_picture_says_nothing_technical_of_the_video_worker(tmp_path, krig, caplog) -> None:  # noqa: ANN001
    """To make room for the image model the video worker gives up memory or stops. When that fails, why is for the
    log. The picture's own record keeps what was done; no answer has it, also for a picture made by another build."""
    world = World(tmp_path, 31.84, ram=6.0)
    text = f"the worker could not release its parts (INTERNAL: OSError: cannot open {PRIVATE})"
    world.worker.use_retention = failing(WorkerError(text))
    _, done = world.owner.make_picture(world.make, "the test")
    assert done["release_failed"]["failed"] == "the video worker could not release its optional parts"
    assert hidden(json.dumps(done)) and text in caplog.text

    rt, make_picture = krig.runtime, krig.runtime._gpu.make_picture  # noqa: SLF001
    earlier = {"stopped": True, "release_failed": {"failed": f"WorkerError: {text}"}}
    rt._gpu.make_picture = lambda *args: (make_picture(*args)[0], earlier)  # noqa: SLF001
    job = rt.wait_keyframe_job(rt.start_keyframe_edit("last", "she stands")["id"], TIMEOUT)
    draft = job["result"]
    assert draft["made"]["description"] == "she stands" and "video_worker" not in draft["made"]
    assert hidden(json.dumps([job, rt.keyframe(draft["id"])]))
    assert rt._keyframes.draft(draft["id"])["made"]["video_worker"] == earlier  # noqa: SLF001


# --- a direction's technical error is only where the page shows it --------------------------------------------------


def test_only_what_the_page_shows_under_details_has_a_direction_s_technical_error(tmp_path) -> None:
    """The state's and the history's revisions and the event of the failure, which the page shows under the History's
    Details; nothing else, so not the queue that the failed direction holds."""
    rig = Rig(tmp_path)
    with LiveServer(rig) as c:
        assert _seed(c).status_code == 202
        rig.runtime.wait_until(lambda s: s.epoch_status == "ready", TIMEOUT)
        both, fail = threading.Event(), failing(unexpected(OSError))
        rig.runtime.renderer.render = lambda *a, **k: fail() if both.wait(TIMEOUT) else None
        with c.stream("GET", "/api/events", params={"after": 0}) as stream:
            failed = c.post("/api/scene", json={"instruction": "she waits"}).json()["revision"]
            assert c.post("/api/scene", json={"instruction": "she waves"}).status_code == 202  # it waits behind it
            both.set()
            assert rig.runtime.wait_for_revision(failed, TIMEOUT).status == "failed"
            events, _ = _read_events(stream, lambda e: e["event"] == "queue.changed"
                                     and json.loads(e["data"])["data"]["change"] == "held")  # fmt: skip
        epoch = rig.runtime.snapshot().epoch
        bodies = [c.get(path).json() for path in ("/api/state", "/api/history", f"/api/scenes/{epoch}")]
        removed = c.post("/api/scene/queue/remove", json={"revision": failed})
    error = f"MadeUpInternalError: cannot open {PRIVATE}"
    held = bodies[0]["queue"]["held"]
    assert held == {"revision": failed, "instruction": "she waits", "interrupted": False}
    for body in bodies:
        view = next(r for r in body["revisions"] if r["revision"] == failed)
        assert view.pop("error") == error and view["error_text"] is None
        assert hidden(json.dumps(body)), body
    told = [json.loads(e["data"]) for e in events]
    (phase,) = [e for e in told if e["data"].get("error")]
    assert phase["kind"] == "revision.phase" and phase["data"].pop("error") == error and phase["error_text"] is None
    assert hidden(json.dumps(told)) and hidden(removed.text)


# --- the rest of the errors made from another one --------------------------------------------------------------------


@pytest.mark.parametrize("way", WAYS)
def test_a_person_picked_in_a_reference_keeps_an_error_s_words(client, monkeypatch, way) -> None:  # noqa: ANN001
    rig = client.rig
    rig.wait_published(_seed(client).json()["revision"])
    assert client.post("/api/references", files={**PICTURE, "label": (None, "Anna")}).status_code == 200
    slot = client.get("/api/references").json()["slots"][0]
    url = f"/api/references/{slot['ref_id']}/person"
    box = {"box": {"x": 1, "y": 1, "w": 200, "h": 200}}
    for target, name, kind, before in (
        (rig.runtime, "_picked", PictureRejected, "this picture cannot be cut: "),
        (rig.runtime, "_picked", refs.ReferenceRejected, ""),
        (geometry, "choose_box", geometry.BoxRejected, ""),
    ):
        with monkeypatch.context() as m:
            m.setattr(target, name, failing(odd(kind, way)))
            answer = client.put(url, json=box)
        assert hidden(answer.text.replace(WORDS, "")), answer.text
        if way == "words":
            assert (answer.status_code, answer.json()["detail"]) == (409, before + WORDS)
        else:
            assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})


def _queued(m: pytest.MonkeyPatch, rt: Any, error: Exception) -> None:
    """A beat that waits in the queue, which refuses to change or let go of its direction."""
    m.setattr(rt, "_board", lambda key: {"beats": [{"id": BEAT, "text": "she waves"}]})
    m.setattr(rt, "_states", lambda board: [(storyboard.QUEUED, None, SimpleNamespace(kind="continuation", revision=1))])
    m.setattr(rt, "edit_queued", failing(error))
    m.setattr(rt, "remove_queued", failing(error))


FROM_START = SimpleNamespace(source=Path("made-up.png"), label="Anna", role="subject", face_only=False)
CALLS: list[tuple[str, Any, type, Any]] = [
    # (what the runtime is asked, what fails further down, its kind, the call)
    ("a keyframe", _set("_keyframes.draft"), KeyframeMissing, lambda rt: rt.keyframe(DRAFT)),
    ("a submission's keyframe", _set("_keyframes.draft"), KeyframeMissing,
     lambda rt: rt._keyframe_request(DRAFT, width=768, height=448)),
    ("a beat's keyframe", _set("_keyframes.draft"), KeyframeMissing, lambda rt: rt._checked_keyframe(DRAFT)),
    ("a preview from a keyframe", _set("_keyframes.draft"), KeyframeMissing,
     lambda rt: rt.start_keyframe_preview("she waves", direct=True, opening=True, from_keyframe=DRAFT)),
    ("a preview let go", _set("_keyframes.discard_preview"), KeyframeMissing, lambda rt: rt.discard_preview("p")),
    ("a keyframe's size", lambda m, rt, e: m.setattr(recipe, "check_size", failing(e)), recipe.ChoiceRejected,
     lambda rt: rt._keyframe_size(True, (768, 448))),
    ("a keyframe from a starting image", _start_image, start_jobs.StartRejected,
     lambda rt: rt.keyframe_from_start_image("x", opening=True)),
    ("an opening's starting image", _start_image, start_jobs.StartRejected,
     lambda rt: rt._opening_base(None, "x", None, 768, 448, Path("made-up.png"))),
    ("a storyboard's starting image", _start_image, start_jobs.StartRejected,
     lambda rt: rt.set_storyboard_start(size=(768, 448), start_image="x")),
    ("a dragged window", lambda m, rt, e: m.setattr(anchors, "frame_upload", failing(e)), FramingRejected,
     lambda rt: rt._framing(Path("made-up.png"), 768, 448, {"x": 0})),
    ("a reference's label", lambda m, rt, e: m.setattr(refs, "checked_label", failing(e)), refs.ReferenceRejected,
     lambda rt: rt.add_reference(Path("made-up.png"), "Anna", "subject")),
    ("a reference a scene starts with", lambda m, rt, e: m.setattr(refs, "checked_label", failing(e)),
     refs.ReferenceRejected, lambda rt: rt.submit_seed(Path("made-up.png"), None, references=[FROM_START])),
    ("a reference's change", lambda m, rt, e: None, refs.ReferenceRejected, "change"),
    ("an actor in a scene", _set("cast.scene_material"), CastRejected, lambda rt: rt._actor_reference("made-up")),
    ("a pick", lambda m, rt, e: m.setattr(models_in_use, "set_pick", failing(e)), models_in_use.PickRejected,
     lambda rt: rt.set_model_pick("k", "c")),
    ("a strength", lambda m, rt, e: m.setattr(models_in_use, "set_strength", failing(e)), models_in_use.PickRejected,
     lambda rt: rt.set_lora_strength("k", 1.0)),
    ("a strength's check", lambda m, rt, e: m.setattr(picks, "checked_strength", failing(e)), picks.StrengthRejected,
     lambda rt: rt.set_lora_strength("k", 1.0)),
    ("an actor's trigger", lambda m, rt, e: m.setattr(triggers, "checked", failing(e)), triggers.TriggerRejected,
     lambda rt: rt.cast.update_actor(rt.cast.view()["actors"][0]["actor_id"], trigger="x")),
    ("a queued beat's change", _queued, SubmissionRejected, lambda rt: rt.update_beat("new", BEAT, text="x")),
    ("a queued beat that goes", _queued, SubmissionRejected, lambda rt: rt.delete_beat("new", BEAT)),
    ("the coordinator's references", lambda m, rt, e: m.setattr(refs, "check_set", failing(e)), refs.ReferenceRejected,
     lambda rt: rt._deliver(ReferencesChanged((), "remove", 0.0))),
]  # fmt: skip


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(("fail", "kind", "call"), [c[1:] for c in CALLS], ids=[c[0] for c in CALLS])
def test_the_runtime_s_own_error_gets_the_first_one_s_words(client, monkeypatch, fail, kind, call, way) -> None:  # noqa: ANN001
    rt = client.rig.runtime
    client.rig.wait_published(_seed(client).json()["revision"])
    assert client.post("/api/cast/actors", json={"name": "Wren"}).status_code == 200
    monkeypatch.setattr(rt, "models_context", SimpleNamespace(dirty=False, reselect=None))
    error = odd(kind, way)
    fail(monkeypatch, rt, error)
    if call == "change":
        call = lambda rt: rt._change_references("remove", failing(error))  # noqa: E731, SLF001
    with pytest.raises(Exception) as raised:  # noqa: PT011 - which one is checked below
        call(rt)
    if way == "words":
        # (a beat's own rule, then the submission it becomes: the words of the first)
        assert raised.value is not error and page_errors.words(raised.value) == WORDS
        assert isinstance(raised.value, SubmissionRejected | NotFound | CastRejected)
    else:
        assert raised.value is error


@pytest.mark.parametrize("way", WAYS)
def test_starting_again_keeps_an_error_s_words(client, monkeypatch, way) -> None:  # noqa: ANN001
    rig = client.rig
    monkeypatch.setattr(rig.renderer, "render", failing(RuntimeError("made up")))
    failed = _seed(client, prompt="she waves").json()["revision"]
    assert rig.runtime.wait_for_revision(failed, TIMEOUT).status == "failed"
    rig.runtime.wait_until(lambda s: s.epoch_status == "failed", TIMEOUT)
    monkeypatch.setattr(rig.runtime.media, "normalize_upload", failing(odd(PictureRejected, way)))
    answer = client.post("/api/scene/start-again", json={})
    assert hidden(answer.text.replace(WORDS, "")), answer.text
    if way == "words":
        assert (answer.status_code, answer.json()["detail"]) == (
            409, f"its starting image cannot be used again: {WORDS}")  # fmt: skip
    else:
        assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})


@pytest.mark.parametrize("way", WAYS)
def test_the_cast_s_boxes_keep_an_error_s_words(client, monkeypatch, way) -> None:  # noqa: ANN001
    library = client.rig.runtime.cast
    actor = client.post("/api/cast/actors", json={"name": "Wren"}).json()["actors"][0]["actor_id"]
    photo = client.post(f"/api/cast/actors/{actor}/photos", files=PICTURE).json()["actors"][0]["photos"][0]
    if photo["crop"] is None:
        assert client.put(f"/api/cast/photos/{photo['photo_id']}/box", json={"face": 0}).status_code == 200
    library.rows.update_actor(actor, {"lora_id": "wren-3f9a"})
    error = odd(geometry.BoxRejected, way)
    refused = SimpleNamespace(save_reference=failing(error), get=lambda _: None, header=lambda _: {}, scan=list)
    monkeypatch.setattr(library, "lora_refs", refused)
    monkeypatch.setattr(geometry, "choose_box", failing(error))
    for request, body in ((f"PUT /api/cast/photos/{photo['photo_id']}/box", {"face": 0}),
                          (f"PUT /api/cast/actors/{actor}/lora-reference", {"photo_id": photo["photo_id"]})):  # fmt: skip
        answer = ask(client, request, {"json": body})
        assert hidden(answer.text.replace(WORDS, "")), answer.text
        if way == "words":
            assert (answer.status_code, answer.json()["detail"]) == (409, WORDS)
        else:
            assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})


def test_the_log_has_what_an_answer_has_not(client, monkeypatch, caplog) -> None:  # noqa: ANN001
    """The whole error: its text, its note, its cause and where it was raised."""
    monkeypatch.setattr(client.rig.runtime, "set_model_pick", failing(odd(SubmissionRejected, "no words")))
    answer = client.put("/api/settings/model-pick", json={"key": "k", "choice": "c"})
    assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE}) and whole(caplog)
    written = "\n".join(logging.Formatter().format(r) for r in caplog.records)
    assert written.count(PRIVATE) >= 3 and "The above exception was the direct cause" in written
    assert "Traceback" in written
