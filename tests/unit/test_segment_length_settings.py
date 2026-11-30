"""Post-S13 W38: the longest segment and predicting the length are settings (the Owner, 2026-11-29: "Just switch.
Ideally the limit is a setting as is the use of the predictor.").

The recipe's arithmetic (snapping and clamping to the setting, the valid lengths up to 20 s), the runtime over fake
services (tests/unit/test_scene_runtime.py, tests/unit/test_length_parts.py fakes: predicted and capped, predicting
off, the fallback at the longest, the preferences kept and restored, a take of an earlier length), the API, old
records read as before, and the director told the longest as context (a director without it is called as before).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime import SceneRuntime, take_frames
from i_am_the_director_now.application.runtime_ports import ServiceDirector
from i_am_the_director_now.application.runtime_support import (
    LENGTH_LONGEST,
    LONGEST_PREFERENCE_KEY,
    PREDICT_OFF,
    PREDICT_PREFERENCE_KEY,
)
from i_am_the_director_now.domain.types import Phase, RenderProfile, RevisionKind, SessionRecord
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import MotionPrefix, ProtocolError, RenderRequest
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.server.views import length_view
from i_am_the_director_now.steering import split as splitting
from i_am_the_director_now.steering.director import (
    Director,
    ShotLength,
    build_payload,
    continuation_task_text,
    opening_task_text,
)
from i_am_the_director_now.steering.prompt_loader import PromptLoader
from i_am_the_director_now.steering.scene_context import SceneContext

from .test_api import BASE, Rig
from .director_replies import reply
from .test_director import FakeTransport, _context, png  # noqa: F401 - png is a fixture
from .test_length_parts import ACTION, ANCHOR, BUNDLE, OUT, LengthRenderer, Reply, Transport
from .test_scene_runtime import TIMEOUT, FakeDirector, FakeMedia, FakeRenderer

GPU = "ltx25-distilled@0123456789ab"


# --- the recipe: the choices, snapping and clamping to the setting, validation ---------------------------------------


def test_the_longest_segment_is_2_to_20_whole_seconds_20_by_default_and_on_the_8_frame_grid() -> None:
    assert recipe.LONGEST_CHOICES_S == tuple(range(2, 21)) and recipe.LONGEST_DEFAULT_S == 20
    assert recipe.PREDICT_LENGTH_DEFAULT is True
    assert [recipe.longest_frames(s) for s in (2, 10, 12, 20)] == [48, 240, 288, 480]
    assert all(recipe.longest_frames(s) in recipe.SEGMENT_LENGTHS for s in recipe.LONGEST_CHOICES_S)
    for bad in (1, 21, 0, -3, True, 20.0, "20", None):
        with pytest.raises(ValueError):
            recipe.check_longest_s(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(("seconds", "longest", "frames"), [
    (17.0, 480, 408), (25.0, 480, 480), (17.0, 240, 240), (9.0, 240, 216), (0.5, 240, 48), (3.0, 48, 48),
    (float("inf"), 192, 192), (12.0, 288, 288), (11.9, 288, 288), (13.0, 288, 288),
])  # fmt: skip
def test_a_prediction_snaps_to_the_grid_and_clamps_to_2_s_and_the_longest(seconds, longest, frames) -> None:
    assert recipe.snap_length(seconds, longest=longest) == frames


def test_the_longest_must_itself_be_a_valid_length() -> None:
    for bad in (47, 488, 481, 500):
        with pytest.raises(ValueError):
            recipe.snap_length(3.0, longest=bad)


def test_480_frames_is_valid_and_488_and_47_are_refused_in_requests() -> None:
    assert recipe.check_segment_frames(480) == 480
    for bad in (488, 47):
        with pytest.raises(ValueError, match="48..480"):
            recipe.check_segment_frames(bad)
    common = dict(job_id="e0001-r000003-action", revision=3, model_bundle_id=BUNDLE, prompt="She waves.", seed=7,
                  output_dir=OUT)  # fmt: skip
    prefix = MotionPrefix(ACTION, 431, 24, 1.0)
    longest = RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, output_frames=456, **common)
    opening = RenderRequest.seeded_opening(image_path=ANCHOR, output_frames=480, **common)
    plain = RenderRequest.continuation(anchor_path=ANCHOR, output_frames=480, **common)  # no prefix: 480 + 1
    assert (longest.frames, opening.frames, plain.frames) == (481, 481, 481)  # 8 * 60 + 1, W38c's ceiling
    assert recipe.redo_tail_start(480) == 455 and recipe.hold_guide_frame_idx(longest.frames) == 480
    for bad in (488, 47, 464, 480):  # W38c: 464 and 480 with a prefix would render 489 and 505 frames
        if bad in (464, 480):
            with pytest.raises(ProtocolError):
                RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, output_frames=bad, **common)
            continue
        with pytest.raises(ProtocolError):
            RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, output_frames=bad, **common)
        with pytest.raises(ProtocolError):
            RenderRequest.seeded_opening(image_path=ANCHOR, output_frames=bad, **common)


# --- the runtime ------------------------------------------------------------------------------------------------------


class TellingDirector(FakeDirector):
    """A fake director that takes the length context (as the real one does)."""

    def __init__(self) -> None:
        super().__init__()
        self.lengths: list[ShotLength | None] = []

    def set_shot_length(self, length: ShotLength | None) -> None:
        self.lengths.append(length)


@pytest.fixture
def scene(tmp_path):
    made: list[SceneRuntime] = []

    def make(renderer: FakeRenderer, *, director=None, store=None, name: str = "media") -> tuple[SceneRuntime, Path]:
        image = tmp_path / "table.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\npixels")
        media = FakeMedia(tmp_path / name)
        if store == "file":
            store = SqliteSceneStore.open(tmp_path / "state.sqlite3", MediaRoots.of(media))
        rt = SceneRuntime(director=director or FakeDirector(), renderer=renderer, media=media, gpu_bundle_id=GPU,
                          **({} if store is None else {"store": store}))  # fmt: skip
        made.append(rt)
        return rt, image

    yield make
    for rt in made:
        if not rt.closed:
            rt.close()
        assert rt.faults == []


def test_the_defaults_are_20_s_and_predicting_on(scene) -> None:
    rt, _ = scene(FakeRenderer())
    assert rt.segment_length_view() == {"longest_s": 20, "predict": True, "choices_s": list(range(2, 21)),
                                        "default_longest_s": 20, "default_predict": True, "min_s": 2.0,
                                        "applies_to": "the next segment", "continuation_max_s": 19.0}  # fmt: skip


def test_a_lower_longest_caps_the_next_predicted_segment_and_is_recorded(scene) -> None:
    renderer = LengthRenderer(17.0)
    rt, image = scene(renderer)
    opening = rt.wait_for_revision(rt.submit_seed(image, "she sits down"), TIMEOUT)
    assert opening.render_profile.frames == 408 and opening.recipe["length"]["longest_s"] == 20
    assert rt.set_segment_length(longest_s=8)["longest_s"] == 8
    cont = rt.wait_for_revision(rt.submit_instruction("she waves"), TIMEOUT)
    assert cont.status is Phase.PUBLISHED and renderer.requests[-1].output_frames == 192 == take_frames(cont)
    assert cont.recipe["length"] == {"frames": 192, "seconds": 8.0, "source": "duration-head", "predicted_s": 17.0,
                                     "head": "ltx-2.5-duration-head@2ec71e4206ed", "ms": 2.0,
                                     "longest_s": 8}  # fmt: skip
    assert take_frames(opening) == 408  # the earlier segment keeps its own length


def test_predicting_off_renders_every_segment_at_the_longest_without_asking_the_worker(scene) -> None:
    renderer = LengthRenderer(3.1)
    rt, image = scene(renderer)
    rt.set_segment_length(predict=False)
    opening = rt.wait_for_revision(rt.submit_seed(image, "she sits down"), TIMEOUT)
    rt.set_segment_length(longest_s=12)
    cont = rt.wait_for_revision(rt.submit_instruction("she waves"), TIMEOUT)
    assert [r.output_frames for r in renderer.requests] == [480, 288] and renderer.length_requests == []
    assert [r.frames for r in renderer.requests] == [481, 288 + 25]  # the opening drops 1 frame, the continuation 25
    for record, frames, longest in ((opening, 480, 20), (cont, 288, 12)):
        assert record.recipe["length"] == {"frames": frames, "seconds": frames / 24, "source": LENGTH_LONGEST,
                                           "reason": PREDICT_OFF, "longest_s": longest}  # fmt: skip
    assert rt.length_gate(new_scene=True).names == ()  # nothing to download while predicting is off
    events = [e.data for e in rt.events_after(0) if e.kind == "job.progress" and e.revision == cont.revision]
    assert events[0]["phase"] == "length" and events[0]["frames"] == 288  # no prompt-encoding phase first


def test_the_fallback_is_the_longest_with_the_reason(scene) -> None:
    renderer = LengthRenderer("no duration head is installed")
    rt, image = scene(renderer)
    rt.set_segment_length(longest_s=6)
    opening = rt.wait_for_revision(rt.submit_seed(image, "she sits down"), TIMEOUT)
    assert opening.render_profile.frames == 144 and opening.recipe["length"]["source"] == "fallback"
    assert opening.recipe["length"]["reason"] == "no duration head is installed"
    assert opening.recipe["length"]["longest_s"] == 6


def test_the_settings_are_preferences_restored_at_the_next_launch_and_bad_values_refused(scene) -> None:
    rt, _ = scene(FakeRenderer(), store="file")
    view = rt.set_segment_length(longest_s=14, predict=False)
    assert (view["longest_s"], view["predict"]) == (14, False)
    for bad in ({"longest_s": 21}, {"longest_s": 1}, {"longest_s": True}, {"longest_s": 8.0}, {"predict": "off"}):
        with pytest.raises(SubmissionRejected):
            rt.set_segment_length(**bad)
    prefs = rt.store.load_preferences()
    assert (prefs[LONGEST_PREFERENCE_KEY], prefs[PREDICT_PREFERENCE_KEY]) == (14, False)
    assert rt.split_view()["lengths"] == {"min_s": 2.0, "max_s": 14.0, "fallback_s": 14.0, "predicted": False}
    rt.close()
    again, _ = scene(FakeRenderer(), store="file", name="media2")
    assert (again.segment_length_view()["longest_s"], again.segment_length_view()["predict"]) == (14, False)
    again.store.save_preferences({LONGEST_PREFERENCE_KEY: 99, PREDICT_PREFERENCE_KEY: "no"})
    again.close()
    third, _ = scene(FakeRenderer(), store="file", name="media3")
    assert (third.segment_length_view()["longest_s"], third.segment_length_view()["predict"]) == (20, True)


def test_a_body_redo_keeps_its_takes_length_whatever_the_longest_is_now(scene) -> None:
    renderer = LengthRenderer(10.0)  # every new part 240 frames, D6's old cap
    rt, image = scene(renderer)
    rt.wait_for_revision(rt.submit_seed(image), TIMEOUT)
    first = rt.wait_for_revision(rt.submit_instruction("she stands up"), TIMEOUT)
    rt.wait_for_revision(rt.submit_instruction("she waves"), TIMEOUT)
    rt.set_segment_length(longest_s=4)
    redo = rt.wait_for_revision(rt.submit_redo(first.revision, "she stands up quickly", direct=True), TIMEOUT)
    assert renderer.requests[-1].output_frames == 240 and redo.recipe["length"]["source"] == "take"


def test_the_director_is_told_the_longest_at_launch_and_at_each_change(scene) -> None:
    director = TellingDirector()
    rt, _ = scene(FakeRenderer(), director=director)
    rt.set_segment_length(longest_s=9)
    rt.set_segment_length(predict=False)
    assert director.lengths == [ShotLength(20, True), ShotLength(9, True), ShotLength(9, False)]
    rt2, _ = scene(FakeRenderer(), name="media2")  # a director without the hook is called exactly as before
    assert rt2.set_segment_length(longest_s=5)["longest_s"] == 5


# --- old records ------------------------------------------------------------------------------------------------------


def _record(length: dict | None, frames: int) -> SessionRecord:
    from .test_persistence import _record as make  # noqa: PLC0415 - the persistence tests' record builder

    return make(2, 1, RevisionKind.CONTINUATION, Phase.PUBLISHED, "she waves",
                render_profile=RenderProfile(768, 448, 24, frames),
                recipe=None if length is None else {"length": length})  # fmt: skip


def test_records_of_earlier_lengths_and_sources_read_exactly_as_before() -> None:
    d6 = {"frames": 240, "seconds": 10.0, "source": "fallback", "predicted_s": None,
          "reason": "no duration head is installed"}  # fmt: skip
    predicted = {"frames": 144, "seconds": 6.0, "source": "duration-head", "predicted_s": 6.2, "head": "h@1",
                 "ms": 812.5}  # fmt: skip
    for length, frames in ((d6, 240), (predicted, 144)):
        assert length_view(_record(length, frames)) == length
        assert take_frames(_record(length, frames)) == frames
    assert length_view(_record(None, 288)) is None and take_frames(_record(None, 288)) == 288  # a pre-D6 segment
    assert take_frames(_record(None, 241)) == 288  # an R1-era profile (the render's frames): the pre-D6 length


# --- the API ------------------------------------------------------------------------------------------------------------


def test_the_settings_route_serves_and_changes_both_settings(tmp_path) -> None:
    rig = Rig(tmp_path)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as client:
        assert client.get("/").status_code == 200
        view = client.get("/api/settings").json()["segment_length"]
        assert (view["longest_s"], view["predict"], view["choices_s"][0], view["choices_s"][-1]) == (20, True, 2, 20)
        changed = client.put("/api/settings/segment-length", json={"longest_s": 12})
        assert changed.status_code == 200 and changed.json()["segment_length"]["longest_s"] == 12
        assert changed.json()["split"]["lengths"]["max_s"] == 12.0
        off = client.put("/api/settings/segment-length", json={"predict": False}).json()
        assert (off["segment_length"]["longest_s"], off["segment_length"]["predict"]) == (12, False)
        for bad in ({"longest_s": 21}, {"longest_s": 1}, {"longest_s": "20"}, {"longest_s": 20.5},
                    {"predict": "no"}, {"predict": 1}, {}, {"longest_s": 10, "x": 1}):  # fmt: skip
            assert client.put("/api/settings/segment-length", json=bad).status_code == 422, bad
        both = client.put("/api/settings/segment-length", json={"longest_s": 20, "predict": True}).json()
        assert (both["segment_length"]["longest_s"], both["segment_length"]["predict"]) == (20, True)
        assert client.get("/api/state").json()["split"]["lengths"]["predicted"] is True
    assert rig.runtime is not None and rig.runtime.faults == []


# --- the director's context ----------------------------------------------------------------------------------------------


def test_the_task_texts_carry_the_length_as_context_and_are_unchanged_without_it() -> None:
    assert ShotLength(20, True).text() == "This shot lasts as long as its action takes, up to 20 seconds."
    assert ShotLength(20, False).text() == "This shot lasts 20 seconds."
    assert ShotLength(8, False).text("Each shot") == "Each shot lasts 8 seconds."
    context = SceneContext(appearance="People: 1\nA woman.\nPlace: A room.", appearance_origin="observed",
                           appearance_revision=1)  # fmt: skip
    plain, longer = opening_task_text(None), opening_task_text(None, length=ShotLength(20, False))
    assert longer == plain.replace("the place or the light.", "the place or the light. This shot lasts 20 seconds.", 1)
    plain, longer = continuation_task_text(context), continuation_task_text(context, length=ShotLength(6, True))
    assert longer == plain.replace("of the next shot.", "of the next shot. This shot lasts as long as its action "
                                   "takes, up to 6 seconds.", 1)  # fmt: skip


def test_the_real_director_sends_the_length_in_each_direction_and_split_request(tmp_path, png) -> None:
    default = tmp_path / "default.md"
    default.write_text("# Director\nReturn ONLY a short cinematic prompt.", encoding="utf-8")
    prompts = PromptLoader(default, tmp_path / "active.md")
    transport = FakeTransport(reply(), reply())
    director = Director(transport, prompts, "director@0123456789ab")
    sha = prompts.current().sha256
    from i_am_the_director_now.steering.director import AnchorRef

    anchor = AnchorRef("a1", png, 41)
    director.resolve_direction(anchor, "she waves", _context(), sha)
    director.set_shot_length(ShotLength(20, False))
    director.resolve_direction(anchor, "she waves", _context(), sha)
    before, after = (call[0]["messages"][0]["content"] for call in transport.direction_calls())
    assert "This shot lasts" not in before
    assert after == before.replace("of the next shot.", "of the next shot. This shot lasts 20 seconds.", 1)
    # The split request: the shipped text, then the length; without one, the text alone as before.
    repo = Path(__file__).resolve().parents[2]
    request = splitting.SplitRequest.load(splitting.split_prompt_path(repo))
    assert "ten seconds" not in request.text and "in one shot." in request.text
    good = Transport(Reply("1. She stands.\n2. She waves."))
    splitting.split_with(good, "d@0", request, "she stands, then waves", build_payload=build_payload,
                         length=ShotLength(12, True).text("Each shot"))  # fmt: skip
    assert good.payloads[0]["messages"][0]["content"] == (
        f"{request.text}\n\nEach shot lasts as long as its action takes, up to 12 seconds.")


def test_the_service_director_passes_the_length_on_also_to_a_director_attached_later() -> None:
    class Inner:
        def __init__(self) -> None:
            self.bundle_id, self.got = "director@0123456789ab", []

        def set_shot_length(self, length) -> None:
            self.got.append(length)

    class Service:
        def __init__(self) -> None:
            self.director = Inner()

    port = ServiceDirector(None, prompts=None)
    port.set_shot_length(ShotLength(10, True))
    service = Service()
    port.attach(service)
    port.set_shot_length(ShotLength(10, False))
    assert service.director.got == [ShotLength(10, True), ShotLength(10, False)]
