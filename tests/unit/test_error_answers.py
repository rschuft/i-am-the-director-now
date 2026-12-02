"""What an answer says when something goes wrong: words written for the user, or what failed and what to do next.

Each place is given an error nobody expected, with a made-up path and class name in it. The answer holds neither; the
log holds the whole error with its traceback. The messages meant for the user, and their status codes, are still
there. A request the app cannot take is not repeated in the answer. No GPU."""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.application import storage
from i_am_the_director_now.application.runtime_downloads import Downloading
from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.imagegen import start_jobs
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media import anchors, gc
from i_am_the_director_now.models import downloads as dl
from i_am_the_director_now.models import picks
from i_am_the_director_now.steering import llama_server
from i_am_the_director_now.steering.split import SplitResult

from .test_api import BASE, TIMEOUT, FakeDirector, LiveServer, Rig, _jpeg, _read_events, _seed
from .test_cast import CannedCaptioner, CastRig, FakeDetector, _photo, _store
from .test_early_gpu_work import SEED, EarlySite
from .test_media_gc import Tree, _job
from .test_optional_download import Runtime as DownloadsRuntime
from .test_start_images import StartRig

PRIVATE = r"D:\made-up\private\folder\model.bin"
SECRET = "made-up-secret-value-42"
NOT_DONE = "The app could not do that. Try again; if it fails again, restart the app."
NOT_ACCEPTED = "The app did not accept that. Reload the page, then try again."


def unexpected(kind: type[Exception]) -> Exception:
    """An error of ``kind`` nobody wrote for the user."""
    return type("MadeUpInternalError", (kind,), {})(f"cannot open {PRIVATE}")


def failing(error: BaseException):  # noqa: ANN201
    def call(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise error

    return call


def hidden(text: str) -> bool:
    """Whether ``text`` holds nothing of :func:`unexpected`'s error."""
    return not any(part in text for part in ("made-up", "private", "MadeUpInternalError", "cannot open", "Traceback"))


def logged(caplog: pytest.LogCaptureFixture) -> bool:
    """Whether the log holds the whole of :func:`unexpected`'s error, with its traceback."""
    return any(r.exc_info and r.exc_info[0] and r.exc_info[0].__name__ == "MadeUpInternalError"
               and r.exc_info[2] is not None and PRIVATE in r.exc_info[1].args[0] for r in caplog.records)  # fmt: skip


@pytest.fixture
def client(tmp_path):  # noqa: ANN001, ANN201
    """The app with a cast. A defect is answered as the browser gets it."""
    rig = CastRig(tmp_path)
    app = rig.app(web_dist=rig.settings.repo_root / "no-dist")
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        assert c.get("/").status_code == 200
        c.rig = rig
        yield c


# --- an unexpected error -------------------------------------------------------------------------------------------

PICTURE = {"image": ("made-up.jpg", _jpeg(), "image/jpeg")}
DRAFT = "k_0123456789ab"
BEAT = "b_0123456789"
PLACES = [
    # (the request, the runtime's method it fails in, the broad errors that could come from there)
    ("POST /api/playback", {"json": {"holder": "h", "action": "heartbeat"}}, "playback_heartbeat", (ValueError, RuntimeError)),
    ("PUT /api/settings/model-pick", {"json": {"key": "k", "choice": "c"}}, "set_model_pick", (RuntimeError,)),
    ("PUT /api/settings/lora-strength", {"json": {"key": "k", "value": 1}}, "set_lora_strength", (RuntimeError, ValueError)),
    ("PUT /api/settings/split-directions", {"json": {"enabled": True}}, "set_split_directions", (RuntimeError,)),
    ("PUT /api/settings/segment-length", {"json": {"longest_s": 4}}, "set_segment_length", (RuntimeError,)),
    ("POST /api/settings/models/download", {"json": {"model": "m"}}, "download_optional_model", (LookupError, KeyError)),
    ("GET /api/keyframes/jobs/w_0123456789ab", {}, "keyframe_job", (KeyError, ValueError)),
    ("POST /api/keyframes/discard", {"json": {"id": DRAFT}}, "discard_keyframe", (KeyError, anchors.AnchorError)),
    ("POST /api/keyframes/upload", {"files": PICTURE}, "keyframe_from_upload", (KeyError, anchors.AnchorError)),
    ("POST /api/keyframes/preview", {"files": {"text": (None, "x")}}, "start_keyframe_preview", (KeyError, anchors.AnchorError)),
    ("GET /api/storyboard", {}, "storyboard_view", (KeyError, anchors.AnchorError)),
    (f"POST /api/storyboard/beats/{BEAT}/delete", {"json": {}}, "delete_beat", (KeyError,)),
    ("POST /api/storyboard/render", {"json": {"direct": True}}, "render_storyboard", (KeyError,)),
    ("PUT /api/storyboard/start", {"files": PICTURE}, "set_storyboard_start", (KeyError, anchors.AnchorError)),
    ("GET /api/deletion?kind=all", {}, "delete_preview", (KeyError, RuntimeError)),
    ("DELETE /api/scenes/1", {"json": {"confirm": True}}, "delete", (KeyError, RuntimeError)),
    ("PATCH /api/references/r", {"json": {"label": "x"}}, "edit_reference", (KeyError, RuntimeError, anchors.AnchorError)),
    ("POST /api/references", {"files": {**PICTURE, "label": (None, "x")}}, "add_reference", (KeyError, anchors.AnchorError)),
    ("POST /api/seed", {"files": PICTURE}, "submit_seed", (KeyError, anchors.AnchorError)),
    ("POST /api/seed/frame", {"files": PICTURE}, "propose_frame", (anchors.AnchorError,)),
    ("POST /api/scene/redo", {"json": {"slot": 1, "instruction": "x"}}, "submit_redo", (KeyError,)),
    ("PUT /api/scene/takes/1", {"json": {"revision": 1}}, "select_take", (KeyError,)),
    ("POST /api/scene/retry", {"json": {"revision": 1}}, "retry", (KeyError,)),
    ("GET /api/history", {}, "scene_records", (KeyError, ValueError, OSError)),
]


def ask(client: TestClient, request: str, kwargs: dict):  # noqa: ANN201
    method, _, path = request.partition(" ")
    return client.request(method, path, **kwargs)


@pytest.mark.parametrize(("request_", "kwargs", "method", "kind"),
                         [(r, k, m, kind) for r, k, m, kinds in PLACES for kind in kinds],
                         ids=[f"{m}-{kind.__name__}" for _, _, m, kinds in PLACES for kind in kinds])  # fmt: skip
def test_an_unexpected_error_is_plain_words_and_the_log_has_it_whole(client, monkeypatch, caplog, request_, kwargs,
                                                                     method, kind) -> None:  # noqa: ANN001
    monkeypatch.setattr(client.rig.runtime, method, failing(unexpected(kind)))
    answer = ask(client, request_, kwargs)
    assert hidden(answer.text), answer.text
    assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
    assert answer.headers["cache-control"] == "no-store" and logged(caplog)


@pytest.mark.parametrize("kind", [KeyError, anchors.AnchorError, RuntimeError, ValueError])
def test_an_unexpected_error_in_the_cast_is_plain_words(client, monkeypatch, caplog, kind) -> None:  # noqa: ANN001
    monkeypatch.setattr(client.rig.runtime.cast, "create_actor", failing(unexpected(kind)))
    answer = client.post("/api/cast/actors", json={"name": "Made Up"})
    assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
    assert logged(caplog)


def test_an_unexpected_error_when_a_reference_image_is_saved_is_plain_words(client, monkeypatch, caplog) -> None:  # noqa: ANN001
    rig = client.rig
    actor = client.post("/api/cast/actors", json={"name": "Made Up"}).json()["actors"][0]["actor_id"]
    photo = client.post(f"/api/cast/actors/{actor}/photos", files=PICTURE).json()["actors"][0]["photos"][0]
    rig.runtime.cast.rows.update_actor(actor, {"lora_id": "wren-3f9a"})
    if photo["crop"] is None:
        assert client.put(f"/api/cast/photos/{photo['photo_id']}/box", json={"face": 0}).status_code == 200
    rig.runtime.cast.lora_refs = SimpleNamespace(save_reference=failing(unexpected(ValueError)), get=lambda _: None,
                                                 header=lambda _: {}, scan=list)  # fmt: skip
    answer = client.put(f"/api/cast/actors/{actor}/lora-reference", json={"photo_id": photo["photo_id"]})
    assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
    assert logged(caplog)


@pytest.mark.parametrize(("where", "request_", "kwargs"), [
    ("a size", "POST /api/seed", {"files": PICTURE}),
    ("a size", "POST /api/seed/frame", {"files": PICTURE}),
    ("a size", "PUT /api/storyboard/start", {"files": PICTURE}),
    ("a size", "POST /api/keyframes/upload", {"files": {**PICTURE, "opening": (None, "true")}}),
    ("a strength", "PUT /api/settings/lora-strength", {"json": {"key": "k", "value": 1}}),
    ("a length", "PUT /api/settings/segment-length", {"json": {"longest_s": 4}}),
    ("a picture", "POST /api/seed", {"files": PICTURE}),
    ("a picture", "PUT /api/storyboard/start", {"files": PICTURE}),
    ("a picture", "POST /api/keyframes/preview",
     {"files": {**PICTURE, "opening": (None, "true"), "text": (None, "x"), "direct": (None, "true")}}),
    ("a draft", "POST /api/keyframes/upload", {"files": {**PICTURE, "opening": (None, "true")}}),
    ("a draft", "PUT /api/storyboard/start", {"files": PICTURE}),
])  # fmt: skip
def test_an_error_from_further_down_never_becomes_a_message_for_the_user(client, monkeypatch, caplog, where, request_,
                                                                         kwargs) -> None:  # noqa: ANN001
    """The runtime turns an error it knows into its own: one it does not know stays what it is."""
    runtime = client.rig.runtime
    if where == "a size":
        monkeypatch.setattr(recipe, "check_size", failing(unexpected(ValueError)))
    elif where == "a strength":
        monkeypatch.setattr(picks, "checked_strength", failing(unexpected(ValueError)))
    elif where == "a length":
        monkeypatch.setattr(recipe, "check_longest_s", failing(unexpected(ValueError)))
    elif where == "a picture":
        monkeypatch.setattr(runtime.media, "normalize_upload", failing(unexpected(anchors.AnchorError)))
    else:
        monkeypatch.setattr(runtime._keyframes, "store_draft", failing(unexpected(anchors.AnchorError)))  # noqa: SLF001
    answer = ask(client, request_, kwargs)
    assert hidden(answer.text), answer.text
    assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
    assert logged(caplog)


def test_a_picture_written_twice_says_nothing_of_where_it_is(client, monkeypatch, caplog) -> None:  # noqa: ANN001
    """A real error of this kind: its text holds the file's whole path."""
    monkeypatch.setattr(anchors, "_write_png_once", failing(anchors.AnchorError(f"anchor {PRIVATE} already exists")))
    answer = client.post("/api/seed", files=PICTURE)
    assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
    assert PRIVATE in caplog.text


def test_starting_again_and_a_cut_picture_keep_an_unexpected_error_to_the_log(client, monkeypatch, caplog) -> None:  # noqa: ANN001
    rig = client.rig
    rig.wait_published(_seed(client).json()["revision"])
    assert client.post("/api/references", files={**PICTURE, "label": (None, "Anna")}).status_code == 200
    slot = client.get("/api/references").json()["slots"][0]
    monkeypatch.setattr(rig.runtime, "_picked", failing(unexpected(anchors.AnchorError)))
    answer = client.put(f"/api/references/{slot['ref_id']}/person", json={"box": {"x": 1, "y": 1, "w": 200, "h": 200}})
    assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})

    monkeypatch.setattr(rig.renderer, "render", failing(RuntimeError("made up")))
    failed = _seed(client, prompt="she waves").json()["revision"]
    assert rig.runtime.wait_for_revision(failed, TIMEOUT).status == "failed"
    rig.runtime.wait_until(lambda s: s.epoch_status == "failed", TIMEOUT)
    monkeypatch.setattr(rig.runtime.media, "normalize_upload", failing(unexpected(anchors.AnchorError)))
    answer = client.post("/api/scene/start-again", json={})
    assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
    assert logged(caplog)


@pytest.mark.parametrize("kind", [ValueError, LookupError, KeyError])
def test_an_unexpected_error_when_a_download_is_retried_is_plain_words(client, monkeypatch, caplog, kind) -> None:  # noqa: ANN001
    monkeypatch.setattr(client.rig.runtime, "downloads",
                        SimpleNamespace(retry=failing(unexpected(kind)), view=lambda: None, close=lambda: None))  # fmt: skip
    answer = client.post("/api/downloads/retry", json={})
    assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
    assert logged(caplog)


def test_an_unexpected_error_when_a_download_starts_stays_what_it_is() -> None:
    runtime = DownloadsRuntime()
    assert isinstance(runtime.download_optional_model("ltx-nvfp4-transformer", True), Downloading)
    error = unexpected(ValueError)
    runtime.downloads.start = failing(error)
    with pytest.raises(ValueError) as raised:  # noqa: PT011 - the very same error
        runtime.download_optional_model("ltx-nvfp4-transformer", True)
    assert raised.value is error


def test_an_unexpected_error_while_a_photo_is_read_for_fit_is_plain_words(tmp_path, monkeypatch, caplog) -> None:  # noqa: ANN001
    rig = StartRig(tmp_path)
    app = rig.app(web_dist=rig.settings.repo_root / "no-dist")
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        assert c.get("/").status_code == 200
        form = {"mode": (None, "fit"), "fit_mode": (None, "blurred")}
        junk = c.post("/api/seed/start-image", files={"image": ("a.png", b"x", "image/png"), **form})
        assert junk.status_code == 409 and junk.json()["detail"].startswith("unusable image: it could not be read")
        monkeypatch.setattr(start_jobs.start_compose, "decoded", failing(unexpected(anchors.AnchorError)))
        answer = c.post("/api/seed/start-image", files={**PICTURE, **form})
        assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
    assert logged(caplog)


# --- the messages that are for the user ------------------------------------------------------------------------------


def test_the_messages_for_the_user_and_their_status_codes_are_kept(client) -> None:  # noqa: ANN001
    none = "0" * 16
    expected = [
        ("POST /api/seed", {"files": {"image": ("a.png", b"not a picture", "image/png")}}, 422,
         "unusable image: it could not be read as a picture; use a PNG, JPEG or WebP file"),
        ("POST /api/seed/frame", {"files": {"image": ("a.png", b"not a picture", "image/png")}}, 422,
         "unusable image: it could not be read as a picture; use a PNG, JPEG or WebP file"),
        ("POST /api/seed", {"files": {**PICTURE, "cast": (None, json.dumps([f"actor_{none}"]))}}, 422,
         "no such actor in the cast"),
        ("POST /api/keyframes/upload", {"files": {"image": ("a.png", b"x", "image/png"), "opening": (None, "true")}}, 409,
         "unusable picture: it could not be read as a picture; use a PNG, JPEG or WebP file"),
        ("PUT /api/storyboard/start", {"files": {"image": ("a.png", b"x", "image/png")}}, 422,
         "unusable picture: it could not be read as a picture; use a PNG, JPEG or WebP file"),
        ("GET /api/keyframes/jobs/w_0123456789ab", {}, 404, "no such keyframe job"),
        ("PATCH /api/cast/actors/nobody", {"json": {"name": "Wren"}}, 404, "no such actor or photo in the cast"),
        ("DELETE /api/cast/photos/photo_1", {"json": {}}, 404, "no such actor or photo in the cast"),
        ("POST /api/storyboard/beats/b_0123456789/delete", {"json": {"scope": "new"}}, 404, "no such beat"),
        ("POST /api/storyboard/beats/b_0123456789/duplicate", {"json": {"scope": "new"}}, 404, "no such beat"),
        ("PATCH /api/storyboard/beats/b_0123456789", {"json": {"scope": "new", "text": "x"}}, 404, "no such beat"),
        ("DELETE /api/scenes/7", {"json": {"confirm": True}}, 404, "no scene 7"),
        ("DELETE /api/scenes/7/segments/2", {"json": {"confirm": True}}, 404, "segment 2 is not part of scene 7"),
        ("DELETE /api/history/9", {"json": {"confirm": True}}, 404, "no history entry 9"),
        ("GET /api/deletion?kind=scene", {}, 404, "no scene given"),
        ("POST /api/scene/retry", {"json": {"revision": 9}}, 404, "no such direction"),
        ("PUT /api/scene/takes/4", {"json": {"revision": 9}}, 404, "no such take of a segment of the current scene"),
        ("POST /api/cast/actors", {"json": {"name": " "}}, 409, "an actor needs a short label, for example a name"),
    ]  # fmt: skip
    for request, kwargs, status, words in expected:
        answer = ask(client, request, kwargs)
        assert (answer.status_code, answer.json()["detail"]) == (status, words), (request, answer.text)
    client.rig.wait_published(_seed(client).json()["revision"])
    for request, kwargs, status, words in [
        ("PATCH /api/references/nothing", {"json": {"label": "x"}}, 404, "no such reference in the current scene"),
        ("PUT /api/references/nothing/face-only", {"json": {"on": True}}, 404, "no such reference in the current scene"),
        ("POST /api/references", {"files": {"image": ("a", b"x"), "label": (None, "A")}}, 422,
         "unusable image: it could not be read as a picture; use a PNG, JPEG or WebP file"),
        ("POST /api/scene/redo", {"json": {"slot": 5, "instruction": "x"}}, 404,
         "that segment is not part of the current scene"),
        ("POST /api/storyboard/render", {"json": {"start": BEAT, "direct": True}}, 404, "no such beat"),
    ]:  # fmt: skip
        answer = ask(client, request, kwargs)
        assert (answer.status_code, answer.json()["detail"]) == (status, words), request


def test_the_limits_and_choices_still_say_what_is_allowed(client) -> None:  # noqa: ANN001
    assert client.post("/api/playback", json={"holder": "h", "action": "heartbeat"}).status_code == 200
    leases = client.rig.runtime.leases
    for n in range(64):
        leases.heartbeat(f"holder-{n}", [f"made-up-{n}/action.mp4"])
    answer = client.post("/api/playback", json={"holder": "one-more", "action": "heartbeat"})
    assert (answer.status_code, answer.json()) == (429, {"detail": "more than 64 playback holders"})
    answer = client.put("/api/settings/lora-strength", json={"key": "k", "value": 10.5})
    assert (answer.status_code, answer.json()) == (422, {"detail": "a LoRA strength is a number from -10 to 10, not 10.5"})
    answer = client.put("/api/settings/lora-strength", json={"key": "k", "value": 10**400})
    assert (answer.status_code, answer.json()) == (422, {"detail": "a LoRA strength is a number from -10 to 10, not inf"})


def test_a_download_still_says_why_it_cannot_start(tmp_path) -> None:
    runtime = DownloadsRuntime()
    with pytest.raises(LookupError, match="not an optional video model file"):
        runtime.download_optional_model("made-up", True)
    service = dl.ModelDownloads.__new__(dl.ModelDownloads)
    service._lock, service._retry, service._closed, service._live = threading.RLock(), None, False, None  # noqa: SLF001
    with pytest.raises(LookupError, match="^no download failed$"):
        service.retry()
    for offer, words in ((None, "nothing to download"), ({"enough_space": False, "space_text": "Not enough space."},
                                                         "Not enough space.")):  # fmt: skip
        service.offer = lambda *args, offer=offer, **kwargs: offer
        with pytest.raises(ValueError, match=f"^{words}$"):
            service.start(dl.LENGTH, lambda: None)


def test_a_closed_runtime_is_still_said_to_be_closed(client) -> None:  # noqa: ANN001
    cast = client.rig.runtime.cast
    cast._closed = True  # noqa: SLF001 - as it is between the route's check and the call
    try:
        answer = client.post("/api/cast/actors", json={"name": "Wren"})
    finally:
        cast._closed = False  # noqa: SLF001
    assert (answer.status_code, answer.json()) == (503, {"detail": "the scene runtime is not running"})


# --- a request the app cannot take -------------------------------------------------------------------------------------


@pytest.mark.parametrize(("request_", "kwargs"), [
    ("POST /api/scene", {"json": {"instruction": [SECRET]}}),
    ("POST /api/scene", {"json": {"instruction": "x", SECRET: 1}}),
    ("POST /api/scene", {"json": {"instruction": "x", "keyframe": SECRET}}),
    ("POST /api/scene", {"json": {"instruction": SECRET * 1000}}),
    ("POST /api/scene", {"content": f'{{"instruction": "{SECRET}', "headers": {"Content-Type": "application/json"}}),
    ("POST /api/scene", {"content": f'["{SECRET}"]', "headers": {"Content-Type": "application/json"}}),
    ("POST /api/scene", {"content": SECRET, "headers": {"Content-Type": "text/plain"}}),
    ("PUT /api/settings/model-pick", {"json": {"key": SECRET * 99, "choice": "x"}}),
    ("PUT /api/settings/lora-strength", {"json": {"key": "x", "value": SECRET}}),
    (f"GET /api/scenes/{SECRET}", {}),
    (f"GET /api/history?limit={SECRET}", {}),
    (f"DELETE /api/scenes/1/segments/{SECRET}", {"json": {"confirm": True}}),
])  # fmt: skip
def test_a_request_the_app_cannot_take_is_not_repeated(client, caplog, request_, kwargs) -> None:  # noqa: ANN001
    answer = ask(client, request_, kwargs)
    assert (answer.status_code, answer.json()) == (422, {"detail": NOT_ACCEPTED})
    said = [r.getMessage() for r in caplog.records if "was not accepted" in r.getMessage()]
    assert len(said) == 1 and (SECRET not in said[0] or SECRET in str(kwargs.get("json", {}).keys()))


@pytest.mark.parametrize(("request_", "kwargs", "status"), [
    (f"GET /api/events?after={SECRET}", {}, 400),
    ("GET /api/events", {"headers": {"Last-Event-ID": SECRET}}, 400),
    ("GET /api/events", {"headers": {"Last-Event-ID": f"stream.{SECRET}"}}, 400),
    ("POST /api/seed", {"files": {**PICTURE, SECRET: (None, "x")}}, 400),
    (f"GET /api/{SECRET}", {}, 404),
    (f"PUT /api/settings/prompts/{SECRET}", {"json": {"text": "x"}}, 404),
    (f"POST /api/settings/prompts/{SECRET}/restore", {"json": {}}, 404),
    ("POST /api/settings/models/download", {"json": {"model": SECRET, "download": True}}, 404),
    (f"PATCH /api/health?{SECRET}", {"json": {}}, 405),
    ("GET /api/health", {"headers": {"Host": SECRET}}, 400),
    ("GET /api/health", {"headers": {"Origin": f"http://{SECRET}"}}, 403),
    ("POST /api/scene", {"content": SECRET, "headers": {"Cookie": f"iatdn_token_8765={SECRET}"}}, None),
    ("POST /api/scene", {"json": {"instruction": "x"}, "headers": {"Idempotency-Key": f"{SECRET}!"}}, 400),
])  # fmt: skip
def test_no_other_refusal_repeats_what_was_sent(client, request_, kwargs, status) -> None:  # noqa: ANN001
    answer = ask(client, request_, kwargs)
    assert status in (None, answer.status_code) and answer.status_code >= 400
    assert SECRET not in answer.text and set(answer.json()) <= {"detail", "code"}
    assert isinstance(answer.json()["detail"], str)


# --- what the page reads later -----------------------------------------------------------------------------------------


class BadDirector(FakeDirector):
    """Every answer of it says, in technical words, what went wrong."""

    def split_direction(self, text: str) -> SplitResult:
        return SplitResult((text,), f"MadeUpInternalError: cannot open {PRIVATE}", 1.0, self.bundle_id, "ab" * 32)

    def _result(self, *args):  # noqa: ANN002, ANN202
        return dataclasses.replace(super()._result(*args), enhanced=False, failure_reason=f"server_error: {PRIVATE}")


def test_the_state_the_history_and_the_events_have_no_technical_words_but_a_directions_details(tmp_path) -> None:
    rig = Rig(tmp_path)
    rig.director = BadDirector()
    with LiveServer(rig) as c:
        rig.runtime.set_split_directions(True)
        assert _seed(c).status_code == 202
        rig.runtime.wait_until(lambda s: s.epoch_status == "ready", TIMEOUT)
        with c.stream("GET", "/api/events", params={"after": 0}) as stream:
            revision = c.post("/api/scene", json={"instruction": "she waves"}).json()["revision"]
            rig.wait_published(revision)
            events, _ = _read_events(stream, lambda e: e["event"] == "bundle.published"
                                     and json.loads(e["data"])["revision"] == revision)  # fmt: skip
        split = next(json.loads(e["data"]) for e in events if e["event"] == "direction.split")
        assert split["data"]["failure"] is None and split["data"]["parts"] == 1
        rig.runtime.renderer.render = failing(unexpected(OSError))
        failed = c.post("/api/scene", json={"instruction": "she waits"}).json()["revision"]
        rig.runtime.wait_for_revision(failed, TIMEOUT)
        state, history = c.get("/api/state").json(), c.get("/api/history").json()
    assert state["last_error"] is None and state["last_error_text"] is None
    for body in (state, history):
        views = {r["revision"]: r for r in body["revisions"]}
        assert PRIVATE in views[failed]["error"]  # the History's Details show a direction's error
        assert views[failed].pop("error_text") is None and views[failed].pop("error")
        assert views[revision]["director_failure"] is None and views[revision]["part"]["split"]["failure"] is None
        assert hidden(json.dumps(body)), body


def test_a_length_that_could_not_be_predicted_has_no_technical_words() -> None:
    from i_am_the_director_now.server.views import length_view

    def shown(**length):  # noqa: ANN003, ANN202
        return length_view(SimpleNamespace(recipe={"length": {"source": "fallback", **length}}))["reason"]

    assert shown(reason=f"CUDA out of memory: cannot open {PRIVATE}", head="made-up-head") == "the prediction failed"
    assert shown(reason=f"MadeUpInternalError: cannot open {PRIVATE}", head=None) == "the prediction failed"
    assert shown(reason="no duration head is loaded", head=None) == "no duration head is loaded"


def test_the_medias_and_the_gpus_reports_have_no_technical_words(client, caplog) -> None:  # noqa: ANN001
    runtime = client.rig.runtime
    report = {"trigger": "timer", "scene": None, "deferred_count": 1,
              "deferred": [{"entry": "bundle:e0001", "reason": f"MadeUpInternalError: {PRIVATE}"}],
              "refused": [{"entry": "published/x", "reason": f"{PRIVATE} is not inside {PRIVATE}"}]}  # fmt: skip
    runtime.gc_last, runtime.gc_startup = report, dict(report)
    media = client.get("/api/state").json()["diagnostics"]["media"]
    for shown in (media["last"], media["startup"]):
        assert shown["deferred"] == [{"entry": "bundle:e0001"}] and shown["refused"] == [{"entry": "published/x"}]
        assert shown["deferred_count"] == 1
    assert runtime.gc_last is report and report["refused"][0]["reason"]  # the runtime's own report keeps them


def test_why_media_stays_is_in_the_log(tmp_path, caplog, monkeypatch) -> None:  # noqa: ANN001
    tree = Tree(tmp_path)
    tree.bundle(_job(1), 300)
    reclaimer = gc.MediaReclaimer(tree.media, tree.store, ceiling_bytes=0)
    monkeypatch.setattr(gc.os, "rename", failing(unexpected(OSError)))
    with caplog.at_level(logging.WARNING):
        report = reclaimer.run(gc.Holds(), trigger="made up")
    tree.store.close()
    entry = f"bundle:{_job(1)}"
    assert [d["entry"] for d in report["deferred"]] == [entry] and PRIVATE in caplog.text and entry in caplog.text


def test_an_early_load_of_the_image_model_that_fails_is_plain_words(tmp_path, caplog) -> None:  # noqa: ANN001
    site = EarlySite(tmp_path)
    runtime = site.start()
    try:
        site.published(runtime.submit_seed(site.image, SEED))
        site.stills.preload = failing(unexpected(RuntimeError))
        runtime.prepare_keyframe_edit()
        runtime.wait_until(lambda _: bool(runtime.prepared), TIMEOUT)
        runtime.wait_prepared(TIMEOUT)
        assert runtime.gpu_view()["last"]["error"] == "the image model was not loaded early"
        assert logged(caplog)
    finally:
        runtime.close()


def test_a_clean_up_says_only_words_for_the_user(tmp_path, monkeypatch, caplog) -> None:  # noqa: ANN001
    def plan(places, ctx) -> storage.Plan:  # noqa: ANN001
        return storage.Plan(storage.PREVIEWS_CACHES, [
            storage.Item("one", (), 0, failing(unexpected(RuntimeError))),
            storage.Item("two", (), 0, failing(storage_refusal)),
            storage.Item("three", (tmp_path / "outside",), 0),
        ])  # fmt: skip

    from i_am_the_director_now.domain.coordinator import SubmissionRejected

    storage_refusal = SubmissionRejected("A LoRA is training now.")
    monkeypatch.setitem(storage.PLANNERS, storage.PREVIEWS_CACHES, plan)
    nowhere = tmp_path / "app"
    places = SimpleNamespace(media=nowhere, training=nowhere, trained=nowhere, cast=nowhere, logs=nowhere, data=nowhere)
    report = storage.run(storage.PREVIEWS_CACHES, places, SimpleNamespace())
    assert report["failed"] == ["one", "two", "three"] and report["notes"] == ["A LoRA is training now."]
    assert hidden(json.dumps(report)) and logged(caplog) and str(tmp_path / "outside") in caplog.text


def test_the_casts_notes_say_only_words_for_the_user(tmp_path, caplog) -> None:  # noqa: ANN001
    store = _store(tmp_path)
    captioner = CannedCaptioner()
    library = CastLibrary(tmp_path / "cast", store, detector_factory=failing(unexpected(OSError)), captioner=captioner)
    try:
        note = library.detector_view()["note"]
        assert note == "No face boxes are proposed: the face detector did not start. Draw each box by hand."
        assert logged(caplog)
        captioner.caption_image = lambda *args, **kwargs: SimpleNamespace(text=None, failure=f"server_error: {PRIVATE}")
        library._detector = FakeDetector()  # noqa: SLF001
        photo = library.add_photo(library.create_actor("Wren")["actor_id"], _photo(tmp_path / "a.jpg"))
        assert library.wait_captions(TIMEOUT)
        assert library.photo_view(photo["photo_id"])["caption_error"] == "no caption drafted"
        assert PRIVATE in caplog.text
    finally:
        library.close()
        store.close()


def test_the_directors_status_has_no_technical_words(tmp_path, monkeypatch, caplog) -> None:  # noqa: ANN001
    from .test_llama_server import _cfg  # noqa: PLC0415

    server = llama_server.LlamaServer(_cfg(tmp_path))
    monkeypatch.setattr(server, "_request", failing(unexpected(OSError)))
    found = server.validate_multimodal()
    assert not found.ok and hidden(found.detail) and PRIVATE in caplog.text and "MadeUpInternalError" in caplog.text


@pytest.mark.parametrize("bad", [r"..\made-up", "keyframes/../made-up", "p_1", PRIVATE])
def test_a_recorded_keyframe_that_is_none_is_said_to_be_gone(tmp_path, bad) -> None:  # noqa: ANN001
    from i_am_the_director_now.media import keyframes as kf

    files = kf.KeyframeFiles(Path(tmp_path))
    for call, words in ((lambda: files.verify({"file": bad}), "that end picture is gone: set it again"),
                        (lambda: files.draft(bad), "that end picture is gone: set it again"),
                        (lambda: files.discard_preview(bad), "that preview is gone: preview again")):  # fmt: skip
        with pytest.raises(kf.KeyframeMissing) as gone:
            call()
        assert str(gone.value) == words


def test_a_defect_is_logged_once_whole_by_the_app_and_not_again_by_the_server(tmp_path, monkeypatch) -> None:
    """Starlette answers a defect with the app's 500 (its log line holds the whole error) and then raises it again for
    the server, which logged the same traceback a second time ("Exception in ASGI application"). The app as it is
    served (``api.uvicorn_config``) logs it once."""
    import socket

    from i_am_the_director_now.server import api
    from i_am_the_director_now.settings import Settings

    error = unexpected(RuntimeError)
    seen: list[logging.LogRecord] = []

    class Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(record)

    sock = socket.create_server(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    rig = Rig(tmp_path)
    rig.settings = Settings(repo_root=rig.settings.repo_root, port=port)
    app = rig.app(web_dist=rig.settings.repo_root / "no-dist", heartbeat_s=0.2)
    monkeypatch.setattr(api, "create_app", lambda settings, runtime_factory: app)
    server = api.AppServer(api.uvicorn_config(rig.settings))  # (its logging set up: the handlers go on after it)
    assert server.config.app.state is app.state  # what the server's shutdown reads (its event streams end)
    keep = Keep(logging.DEBUG)
    loggers = [logging.getLogger("uvicorn.error"), logging.getLogger("i_am_the_director_now.server")]
    for logger in loggers:
        logger.addHandler(keep)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        import httpx

        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=TIMEOUT) as c:
            assert c.get("/").status_code == 200  # served once the app has started (no polling)
            monkeypatch.setattr(rig.runtime, "scene_records", failing(error))
            answer = c.get("/api/history")
        assert (answer.status_code, answer.json()) == (500, {"detail": NOT_DONE})
    finally:
        server.should_exit = True
        thread.join(TIMEOUT)  # the request's task has ended, its logging with it
        for logger in loggers:
            logger.removeHandler(keep)
        sock.close()
    assert not thread.is_alive()
    whole = [r for r in seen if r.exc_info and r.exc_info[1] is error]
    assert [r.name for r in whole] == ["i_am_the_director_now.server"], [(r.name, r.getMessage()) for r in whole]
    assert "GET /api/history failed" in whole[0].getMessage()
