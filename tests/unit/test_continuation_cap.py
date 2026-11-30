"""Post-S13 W38c: no render exceeds 481 frames, so every render stays inside LTX-2.5's 20 s position range.

The supervisor's decision after W38b: stay inside the trained range rather than extrapolate. An opening (or a
continuation without a motion prefix) publishes up to 480 frames; a continuation that carries the 24-frame prefix and
its anchor publishes up to 456 (19 s). The recipe (snap, limit, validation), every source of a continuation's length
(prediction, predicting off, fallback, fixed, split parts, a body redo's take), the record of the cap, the worker's
refusal above 481, byte identity at or below 481, and the old records.
"""

from __future__ import annotations

import json

import pytest

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime import SceneRuntime
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import (
    MotionPrefix,
    ProtocolError,
    RenderRequest,
    decode_server_message,
    encode,
)
from i_am_the_director_now.steering.split import SplitResult

from .test_length_parts import ACTION, ANCHOR, BUNDLE, OUT, LengthRenderer
from .test_scene_runtime import TIMEOUT, FakeDirector, FakeMedia, FakeRenderer

GPU = "ltx25-distilled@0123456789ab"
CAP = {"frames": 456, "reason": "the model's 20 s range includes the 1 s a continuation carries over"}


# --- the recipe ---------------------------------------------------------------------------------------------------------


def test_no_render_exceeds_481_frames_an_opening_publishes_480_a_continuation_456() -> None:
    assert recipe.MAX_RENDER_FRAMES == 481 == 8 * 60 + 1
    assert (recipe.max_published(prefix=False), recipe.max_published(prefix=True)) == (480, 456)
    assert recipe.CONTINUATION_CAP_REASON == CAP["reason"]
    assert recipe.render_frames(prefix=True, output_frames=456) == 481
    assert recipe.render_frames(prefix=False, output_frames=480) == 481
    for frames, prefix in ((464, True), (480, True)):
        with pytest.raises(ValueError, match="481"):
            recipe.render_frames(prefix=prefix, output_frames=frames)
    with pytest.raises(ValueError, match="481"):
        recipe.profile_for("continuation", prefix=True, output_frames=480)


@pytest.mark.parametrize(("seconds", "longest", "prefix", "frames"), [
    (25.0, 480, True, 456), (19.0, 480, True, 456), (18.0, 480, True, 432), (25.0, 480, False, 480),
    (25.0, 240, True, 240), (25.0, 456, True, 456), (float("inf"), 480, True, 456), (1.0, 480, True, 48),
])  # fmt: skip
def test_the_snap_clamps_a_continuation_to_19_s_and_leaves_shorter_settings_alone(seconds, longest, prefix,
                                                                                  frames) -> None:  # fmt: skip
    assert recipe.snap_length(seconds, longest=longest, prefix=prefix) == frames
    assert recipe.length_limit(longest, prefix=prefix) == min(longest, 456 if prefix else 480)


def test_481_is_accepted_and_489_refused_by_the_worker_protocol() -> None:
    common = dict(job_id="e0001-r000003-action", revision=3, model_bundle_id=BUNDLE, prompt="She waves.", seed=7,
                  output_dir=OUT)  # fmt: skip
    prefix = MotionPrefix(ACTION, 431, 24, 1.0)
    for request in (RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, output_frames=456, **common),
                    RenderRequest.continuation(anchor_path=ANCHOR, output_frames=480, **common),
                    RenderRequest.seeded_opening(image_path=ANCHOR, output_frames=480, **common)):  # fmt: skip
        assert request.frames == 481 and decode_server_message(encode(request)) == request
    data = json.loads(encode(RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, output_frames=456,
                                                        **common)))  # fmt: skip
    for frames in (489, 505):  # a wire request the worker reads: refused before anything renders
        with pytest.raises(ProtocolError, match=f"{frames} frames"):
            decode_server_message(json.dumps({**data, "frames": frames}))
    with pytest.raises(ProtocolError):
        RenderRequest.seeded_opening(image_path=ANCHOR, frames=489, **common)


def test_a_request_at_or_below_481_frames_is_byte_for_byte_what_it_was() -> None:
    common = dict(job_id="e0001-r000003-action", revision=3, model_bundle_id=BUNDLE, prompt="She waves.", seed=7,
                  output_dir=OUT)  # fmt: skip
    prefix = MotionPrefix(ACTION, 215, 24, 1.0)
    old = json.loads(encode(RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, output_frames=240,
                                                       **common)))  # fmt: skip
    assert old["frames"] == 265 and "cap" not in old and "length" not in old  # nothing new on the wire
    longest = json.loads(encode(RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, output_frames=456,
                                                           **common)))  # fmt: skip
    assert set(old) == set(longest) and {k for k in old if old[k] != longest[k]} == {"frames"}


# --- every source of a continuation's length ------------------------------------------------------------------------------


@pytest.fixture
def scene(tmp_path):
    made: list[SceneRuntime] = []

    def make(renderer: FakeRenderer, *, director=None, **kw) -> tuple[SceneRuntime, object]:
        image = tmp_path / "table.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\npixels")
        rt = SceneRuntime(director=director or FakeDirector(), renderer=renderer, media=FakeMedia(tmp_path / "media"),
                          gpu_bundle_id=GPU, **kw)  # fmt: skip
        made.append(rt)
        return rt, image

    yield make
    for rt in made:
        rt.close()
        assert rt.faults == []


def _lengths(rt: SceneRuntime, image, *, seed: str | None = "she sits down", directions=("she waves",)) -> list:
    records = [rt.wait_for_revision(rt.submit_seed(image, seed), TIMEOUT)]
    for text in directions:
        records.append(rt.wait_for_revision(rt.submit_instruction(text), TIMEOUT))
    assert all(r.status is Phase.PUBLISHED for r in records)
    return records


@pytest.mark.parametrize(("answer", "predict", "source"), [
    (25.0, True, "duration-head"), ("no duration head is installed", True, "fallback"), (3.0, False, "longest"),
])  # fmt: skip
def test_a_continuation_is_capped_at_19_s_and_says_why_the_opening_keeps_20(scene, answer, predict, source) -> None:
    renderer = LengthRenderer(answer)
    rt, image = scene(renderer)
    rt.set_segment_length(predict=predict)
    opening, cont = _lengths(rt, image)
    assert [r.output_frames for r in renderer.requests] == [480, 456]
    assert [r.frames for r in renderer.requests] == [481, 481]
    assert opening.recipe["length"]["source"] == cont.recipe["length"]["source"] == source
    assert "cap" not in opening.recipe["length"]
    assert cont.recipe["length"]["cap"] == {**CAP, "from": 480} and cont.recipe["length"]["frames"] == 456


def test_a_shorter_longest_is_not_capped_and_records_no_cap(scene) -> None:
    renderer = LengthRenderer(25.0)
    rt, image = scene(renderer)
    rt.set_segment_length(longest_s=19)
    records = _lengths(rt, image)
    assert [r.output_frames for r in renderer.requests] == [456, 456]
    assert all("cap" not in r.recipe["length"] for r in records)


def test_a_continuation_without_a_motion_prefix_may_publish_20_s(scene) -> None:
    renderer = LengthRenderer(25.0)
    rt, image = scene(renderer)
    rt.wait_for_revision(rt.submit_seed(image), TIMEOUT)  # an image-only scene: its first segment has no prefix
    first = rt.wait_for_revision(rt.submit_instruction("she stands up"), TIMEOUT)
    second = rt.wait_for_revision(rt.submit_instruction("she waves"), TIMEOUT)
    assert [(r.prefix is None, r.output_frames, r.frames) for r in renderer.requests] == [(True, 480, 481),
                                                                                         (False, 456, 481)]
    assert "cap" not in first.recipe["length"] and second.recipe["length"]["cap"] == {**CAP, "from": 480}


def test_a_fixed_length_is_capped_too(scene) -> None:
    renderer = FakeRenderer()
    rt, image = scene(renderer, fixed_length=480)
    _, cont = _lengths(rt, image)
    assert [r.output_frames for r in renderer.requests] == [480, 456]
    assert cont.recipe["length"]["source"] == "fixed" and cont.recipe["length"]["cap"] == {**CAP, "from": 480}


class SplittingDirector(FakeDirector):
    def split_direction(self, text: str) -> SplitResult:
        beats = ("She stands.", "She waves.")
        return SplitResult(beats, None, 1.0, self.bundle_id, "ab" * 32, len(beats))


def test_each_part_of_a_split_direction_is_capped(scene) -> None:
    renderer = LengthRenderer(25.0)
    rt, image = scene(renderer, director=SplittingDirector())
    rt.set_split_directions(True)
    rt.wait_for_revision(rt.submit_seed(image, "she sits down"), TIMEOUT)
    first = rt.submit_instruction("she stands, then waves")
    rt.wait_for_revision(first, TIMEOUT)
    rt.wait_for_revision(first + 1, TIMEOUT)
    parts = [rt.store.load_record(r) for r in (first, first + 1)]
    assert [p.part["count"] for p in parts] == [2, 2]
    assert [r.output_frames for r in renderer.requests[1:]] == [456, 456]
    assert all(p.recipe["length"]["cap"] == {**CAP, "from": 480} for p in parts)


def test_a_body_redo_of_a_take_longer_than_19_s_is_refused_and_a_shorter_take_keeps_its_length(scene,
                                                                                            monkeypatch) -> None:  # fmt: skip
    renderer = LengthRenderer(25.0)
    rt, image = scene(renderer)
    # A take of 20 s with a motion prefix, as W38 (before the cap) made it.
    with monkeypatch.context() as m:
        m.setattr(recipe, "MAX_RENDER_FRAMES", 505)
        _, long_take, _ = _lengths(rt, image, directions=("she stands up", "she waves"))
    assert long_take.render_profile.frames == 480
    with pytest.raises(SubmissionRejected, match="longer than a continuing segment can be made"):
        rt.submit_redo(long_take.slot_id, "she stands up quickly", direct=True)
    renderer.answer = 10.0  # a 240-frame take: redone at its own length
    short = rt.wait_for_revision(rt.submit_instruction("she sits"), TIMEOUT)
    rt.wait_for_revision(rt.submit_instruction("she smiles"), TIMEOUT)
    redo = rt.wait_for_revision(rt.submit_redo(short.slot_id, "she sits slowly", direct=True), TIMEOUT)
    assert redo.recipe["length"]["source"] == "take" and renderer.requests[-1].output_frames == 240
    assert "cap" not in redo.recipe["length"]
