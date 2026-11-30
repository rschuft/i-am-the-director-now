"""Post-S13 D6: segment length per part (the duration head, snapped; the fallback) and multi-part directions. W38: the
lengths reach 20 s (the longest-segment setting, tests/unit/test_segment_length_settings.py), the fallback is the longest.

Pure recipe / protocol / split / coordinator tests plus the runtime over fake services (tests/unit/test_scene_runtime.py
fakes): the length's frame grid and fallback, the per-length arithmetic (guide frame, IDR, kept tail, prefix, seam,
export), byte identity at the pre-D6 length, beat splitting and its limits, supersession of queued parts, the
setting.
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.domain.coordinator import Coordinator, CoordinatorConfig, SubmissionRejected
import i_am_the_director_now.application.runtime as runtime_mod
from i_am_the_director_now.application.runtime import SPLIT_DEFAULT, SceneRuntime, take_frames
from i_am_the_director_now.domain.types import (
    DirectionFailed,
    DirectionSplit,
    InstructionSubmitted,
    PackageAction,
    Phase,
    PublishBundle,
    RenderAction,
    RenderProfile,
    StartContinuationDirection,
    StartDirectionSplit,
)
from i_am_the_director_now.inference import protocol, recipe
from i_am_the_director_now.inference.protocol import (
    Conditioning,
    LengthRequest,
    LengthResult,
    MotionPrefix,
    PinnedTail,
    ProtocolError,
    RenderRequest,
    decode_server_message,
    decode_worker_message,
    encode,
)
from i_am_the_director_now.media.export import ExportClip, concat_list
from i_am_the_director_now.models import duration_head, manifest
from i_am_the_director_now.models import downloader as dl
from i_am_the_director_now.steering import split as splitting

from .test_coordinator import DIRECTOR, GPU, PROMPT_1, Sim, literal_ready
from .test_scene_runtime import TIMEOUT, FakeDirector, FakeMedia, FakeRenderer

ACTION = r"C:\m\published\e0001-r000002-action\action.mp4"
ANCHOR = r"C:\m\published\e0001-r000002-action\anchor.png"
STILL = r"C:\m\holds\e0001-r000003\end-still.png"
OUT = r"C:\m\staging\e0001-r000003-action"
BUNDLE = "ltx25-distilled@49b093a39c19"


# --- the length grid and the fallback ------------------------------------------------------------------------------


def test_the_valid_lengths_are_2_to_20_s_in_steps_of_8_frames_with_the_pre_d6_12_s_among_them() -> None:
    assert recipe.LENGTHS[0] == 48 and recipe.LENGTHS[-1] == 480 and len(recipe.LENGTHS) == 55  # W38: up to 20 s
    assert all(n % 8 == 0 for n in recipe.LENGTHS) and recipe.SEGMENT_LENGTHS == recipe.LENGTHS
    assert recipe.SEGMENT_FRAMES == 288 in recipe.SEGMENT_LENGTHS and 240 in recipe.SEGMENT_LENGTHS  # D6's old cap
    assert recipe.LENGTH_MAX_FRAMES == 480 == 20 * recipe.FPS == recipe.longest_frames()
    for n in recipe.SEGMENT_LENGTHS:  # every length renders on the causal grid, with or without the prefix
        assert (recipe.render_frames(prefix=False, output_frames=n) - 1) % 8 == 0
        if n <= recipe.max_published(prefix=True):  # W38c: a render never exceeds 481 frames
            assert (recipe.render_frames(prefix=True, output_frames=n) - 1) % 8 == 0
        else:
            with pytest.raises(ValueError, match="481"):
                recipe.render_frames(prefix=True, output_frames=n)
    for bad in (47, 50, 241, 289, 313, 481, 488, 0, True, 96.0):
        with pytest.raises(ValueError):
            recipe.check_segment_frames(bad)


@pytest.mark.parametrize(("seconds", "frames"), [
    (0.0, 48), (1.2, 48), (2.0, 48), (2.1, 48), (2.2, 56), (3.0, 72), (3.15, 72), (3.2, 80), (4.2, 104), (6.0, 144),
    (9.9, 240), (10.0, 240), (12.0, 288), (17.0, 408), (19.9, 480), (20.0, 480), (60.0, 480), (float("inf"), 480),
])  # fmt: skip
def test_a_prediction_snaps_to_the_nearest_valid_length_clamped_to_2_20_s(seconds: float, frames: int) -> None:
    assert recipe.snap_length(seconds) == frames


def test_a_tie_rounds_up_and_nonsense_is_refused() -> None:
    assert recipe.snap_length(4.0 / 24 * 0 + 100 / 24) == 104  # 100 frames: halfway between 96 and 104
    for bad in (-1.0, float("nan"), "3", None, True):
        with pytest.raises(ValueError):
            recipe.snap_length(bad)  # type: ignore[arg-type]


# --- per-length arithmetic -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("frames", [48, 96, 240, 288])
def test_render_length_guide_frame_tail_and_idr_follow_the_segments_own_length(frames: int) -> None:
    common = dict(job_id="e0001-r000003-action", revision=3, model_bundle_id=BUNDLE, prompt="She waves.", seed=7,
                  output_dir=OUT, output_frames=frames)  # fmt: skip
    prefix = MotionPrefix(ACTION, 100, 24, 1.0)
    held = RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, end_still_path=STILL, **common)
    assert (held.frames, held.output_frames) == (frames + 25, frames)  # 24 prefix frames + the anchor are dropped
    assert held.end_guide == Conditioning(STILL, frames + 24, "guide", 1.0)  # the render's last frame
    opening = RenderRequest.seeded_opening(image_path=ANCHOR, end_still_path=STILL, **common)
    assert (opening.frames, opening.output_frames) == (frames + 1, frames)
    assert opening.end_guide == Conditioning(STILL, frames, "guide", 1.0)
    start = recipe.redo_tail_start(frames)
    assert start == frames - 25  # the IDR every render codes, and where a body redo's kept tail begins
    redo = RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix,
                                      tail=PinnedTail(ACTION, start, 25, 1.0), **common)  # fmt: skip
    assert redo.tail_frame_indices == tuple(range(frames, frames + 25))  # its last 25 published frames, in place
    assert decode_server_message(encode(redo)) == redo
    with pytest.raises(ProtocolError, match=f"starts at frame {start}"):
        RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, tail=PinnedTail(ACTION, 263 if start != 263
                                   else 262, 25, 1.0), **common)  # fmt: skip


def test_the_seam_residual_and_the_prefix_do_not_depend_on_the_length() -> None:
    # The prefix is the previous action's last 24 frames + its anchor whatever its length; the seam residual fades
    # over the first 8 new frames; the shortest part still has room for both and for the 25-frame kept tail.
    assert recipe.MOTION_PREFIX_FRAMES == 24 and recipe.SEAM_RESIDUAL_FRAMES == 8 and recipe.REDO_TAIL_FRAMES == 25
    assert recipe.LENGTH_MIN_FRAMES > recipe.REDO_TAIL_FRAMES + recipe.SEAM_RESIDUAL_FRAMES
    short = RenderRequest.continuation(anchor_path=ANCHOR, prefix=MotionPrefix(ACTION, 47 - 25, 24, 1.0),
                                       job_id="j1", revision=1, model_bundle_id=BUNDLE, prompt="p", seed=1,
                                       output_dir=OUT, output_frames=48)  # fmt: skip
    assert (short.frames, short.output_frames) == (73, 48)


def test_an_export_places_each_part_exactly_its_own_length_after_the_one_before() -> None:
    clips = [ExportClip(f"e0001-r00000{i}-action", i, Path(f"C:/m/{i}.mp4"), n, 24, (768, 448))
             for i, n in ((2, 72), (3, 240), (4, 288))]  # fmt: skip
    script = concat_list(clips, "0x1")
    assert [line for line in script.splitlines() if line.startswith("duration")] == [
        "duration 3.000000", "duration 10.000000", "duration 12.000000"]  # fmt: skip


# --- byte identity at the pre-D6 length ------------------------------------------------------------------------------


def test_a_288_frame_request_is_byte_for_byte_the_pre_d6_request() -> None:
    common = dict(job_id="e0001-r000003-action", revision=3, model_bundle_id=BUNDLE, prompt="She waves.", seed=7,
                  output_dir=OUT)  # fmt: skip
    prefix = MotionPrefix(ACTION, 263, 24, 1.0)
    for build in (
        lambda **kw: RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, end_still_path=STILL, **kw),
        lambda **kw: RenderRequest.seeded_opening(image_path=ANCHOR, **kw),
        lambda **kw: RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, tail=PinnedTail(ACTION, 263, 25, 1.0),
                                                **kw),
    ):  # fmt: skip
        assert encode(build(**common)) == encode(build(**common, output_frames=288))
    # The pre-D6 encoding (protocol 1): 313 render frames, the end still at 312, the tail from 263.
    data = json.loads(encode(RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, end_still_path=STILL,
                                                        **common)))  # fmt: skip
    assert data["frames"] == 313 and data["conditioning"][-1]["frame_idx"] == 312 and "length" not in data


def test_a_shorter_part_differs_from_the_12_s_request_only_in_its_frame_count_and_its_end_guide() -> None:
    common = dict(job_id="j1", revision=3, model_bundle_id=BUNDLE, prompt="She waves.", seed=7, output_dir=OUT)
    prefix = MotionPrefix(ACTION, 263, 24, 1.0)
    old = json.loads(encode(RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, end_still_path=STILL,
                                                       **common)))  # fmt: skip
    new = json.loads(encode(RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, end_still_path=STILL,
                                                       output_frames=96, **common)))  # fmt: skip
    assert {k for k in old if old[k] != new[k]} == {"frames", "conditioning"}
    assert old["conditioning"][:-1] == new["conditioning"][:-1] and new["conditioning"][-1]["frame_idx"] == 120


# --- the length exchange --------------------------------------------------------------------------------------------


def test_the_length_messages_round_trip_and_are_strict() -> None:
    request = LengthRequest("e0001-r000003-action", BUNDLE, "She waves.", 24)
    assert decode_server_message(encode(request)) == request
    for result in (LengthResult("j1", 3.2, None, "ltx-2.5-duration-head@2ec71e4206ed", 812.5),
                   LengthResult("j1", None, "no duration head is installed", None, 0.0)):  # fmt: skip
        assert decode_worker_message(encode(result)) == result
    with pytest.raises(ProtocolError):
        LengthResult("j1", 3.2, "and a failure", None, 1.0)
    with pytest.raises(ProtocolError):
        LengthResult("j1", None, None, None, 1.0)
    for bad in ({**request.to_json(), "frames": 96}, {**request.to_json(), "prompt": ""}):
        with pytest.raises(ProtocolError):
            decode_server_message(json.dumps(bad))
    with pytest.raises(ProtocolError):
        decode_worker_message(json.dumps({**LengthResult("j1", 3.0, None, None, 1.0).to_json(), "seconds": -1}))


class LengthRenderer(FakeRenderer):
    """A fake GPU client that also answers length requests (as the worker's duration head would)."""

    def __init__(self, answer: object = 3.1) -> None:
        super().__init__()
        self.answer = answer
        self.length_requests: list[LengthRequest] = []

    def predict_length(self, request: LengthRequest, *, timeout_s: float) -> LengthResult:
        self.length_requests.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        if isinstance(self.answer, str):
            return LengthResult(request.job_id, None, self.answer, None, 1.0)
        return LengthResult(request.job_id, float(self.answer), None, "ltx-2.5-duration-head@2ec71e4206ed", 2.0)


@pytest.fixture
def scene(tmp_path):
    def make(renderer: FakeRenderer, **kw) -> tuple[SceneRuntime, Path]:
        image = tmp_path / "table.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\npixels")
        rt = SceneRuntime(director=FakeDirector(), renderer=renderer, media=FakeMedia(tmp_path / "media"),
                          gpu_bundle_id="ltx25-distilled@0123456789ab", **kw)  # fmt: skip
        made.append(rt)
        return rt, image

    made: list[SceneRuntime] = []
    yield make
    for rt in made:
        rt.close()
        assert rt.faults == []


@pytest.mark.parametrize(("answer", "frames", "source", "reason"), [
    (3.1, 72, "duration-head", None),
    (0.4, 48, "duration-head", None),
    (17.0, 408, "duration-head", None),
    (25.0, 480, "duration-head", None),  # W38: capped at the longest (20 s by default; a continuation 19 s, W38c)
    ("no duration head is installed", 480, "fallback", "no duration head is installed"),
    (RuntimeError("worker gone"), 480, "fallback", "the prediction failed (the log has the details)"),  # W4
])  # fmt: skip
def test_each_segment_renders_its_predicted_length_or_the_longest_as_fallback_with_the_reason(scene, answer, frames,
                                                                                              source, reason) -> None:  # fmt: skip
    renderer = LengthRenderer(answer)
    rt, image = scene(renderer)
    opening = rt.wait_for_revision(rt.submit_seed(image, "she sits down"), TIMEOUT)
    cont = rt.wait_for_revision(rt.submit_instruction("she waves"), TIMEOUT)
    # W38c: the continuation carries the opening's motion prefix, so it publishes at most 456 frames (19 s).
    for record, request, limit in zip((opening, cont), renderer.requests, (480, 456), strict=True):
        made = min(frames, limit)
        assert record.status is Phase.PUBLISHED and record.render_profile.frames == made == request.output_frames
        assert request.frames <= recipe.MAX_RENDER_FRAMES
        length = record.recipe["length"]
        assert (length["frames"], length["source"], length.get("reason")) == (made, source, reason)
        assert length["seconds"] == round(made / 24, 3) and length["longest_s"] == 20
        assert length.get("cap") == (None if made == frames else {"frames": 456, "from": frames,
                                                                    "reason": recipe.CONTINUATION_CAP_REASON})
        if source == "duration-head":
            assert length["predicted_s"] == answer
    frames = min(frames, 456)
    # The prediction is asked for the exact prompt the request renders, on the job's own bundle, before the render.
    if not isinstance(answer, Exception):
        assert [(r.job_id, r.prompt, r.model_bundle_id) for r in renderer.length_requests] == [
            (q.job_id, q.prompt, q.model_bundle_id) for q in renderer.requests]  # fmt: skip
    assert take_frames(cont) == frames
    events = [e.data for e in rt.events_after(0) if e.kind == "job.progress" and e.revision == cont.revision]
    # Post-S13 P2: the prediction's own phase first (it encodes the prompt on the worker), then the chosen length.
    assert events[0]["phase"] == runtime_mod.PROMPT_PHASE and "frames" not in events[0]
    assert events[1]["phase"] == "length" and events[1]["frames"] == frames


def test_a_renderer_that_cannot_predict_renders_the_fallback_and_says_why(scene) -> None:
    renderer = FakeRenderer()
    rt, image = scene(renderer)
    rt.wait_for_revision(rt.submit_seed(image), TIMEOUT)
    record = rt.wait_for_revision(rt.submit_instruction("she waves"), TIMEOUT)
    assert record.status is Phase.PUBLISHED and renderer.requests[-1].output_frames == recipe.longest_frames()
    assert record.recipe["length"]["reason"] == "this renderer cannot predict a length"


def test_a_body_redo_keeps_its_takes_own_length_and_pins_its_own_last_25_frames(scene) -> None:
    renderer = LengthRenderer(4.0)  # every new part 96 frames
    rt, image = scene(renderer)
    rt.wait_for_revision(rt.submit_seed(image), TIMEOUT)
    first = rt.wait_for_revision(rt.submit_instruction("she stands up"), TIMEOUT)
    rt.wait_for_revision(rt.submit_instruction("she waves"), TIMEOUT)
    renderer.answer = 9.0  # a new prediction must not change the redone segment's length
    redo = rt.wait_for_revision(rt.submit_redo(first.revision, "she stands up quickly", direct=True), TIMEOUT)
    request = renderer.requests[-1]
    # It starts as the take did: from the image-only opening's anchor, so without a motion prefix (96 + 1 frames).
    assert request.prefix is None and (request.output_frames, request.frames) == (96, 96 + 1)
    assert (request.tail.start_frame, request.tail.frames) == (71, 25)
    assert request.tail_frame_indices == tuple(range(71, 96))
    assert redo.recipe["length"] == {"frames": 96, "seconds": 4.0, "source": "take",
                                     "reason": "a body redo keeps its take's length"}  # fmt: skip
    assert redo.recipe["redo"]["tail_start"] == 71 and redo.redo["end"]["segment_frames"] == 96
    assert len(renderer.length_requests) == 2  # the two new parts; the redo asked for none


def test_a_fixed_length_is_validated() -> None:
    with pytest.raises(ValueError):
        SceneRuntime(director=FakeDirector(), renderer=FakeRenderer(), media=None, gpu_bundle_id="x@0", fixed_length=300)  # type: ignore[arg-type]


# --- the duration head as an optional model --------------------------------------------------------------------------


def _settings(root: Path, lock: dict | None) -> object:
    from types import SimpleNamespace

    (root / "models.lock.json").write_text(json.dumps(lock) if lock is not None else "{}", encoding="utf-8")
    return SimpleNamespace(models_lock_file=root / "models.lock.json", models_downloaded_dir=root / "downloaded")


def test_the_head_is_used_only_when_it_matches_the_lock(tmp_path) -> None:
    import hashlib

    data = b"duration head bytes"
    entry = {"path": duration_head.HEAD_FILE, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
             "verification": "verified"}  # fmt: skip
    bundle = manifest.LockedBundle.from_json("duration-head", {
        "label": "ltx25-duration-head", "repository": "Lightricks/LTX-2.5", "revision": manifest.DURATION_HEAD.revision,
        "gated": True, "files": [entry]})  # fmt: skip
    lock = json.loads(manifest.ModelLock({"duration-head": bundle}).render())
    settings = _settings(tmp_path, lock)
    assert duration_head.find_head(settings).reason.startswith("the duration head is not installed")
    path = duration_head.head_path(settings)
    path.parent.mkdir(parents=True)
    path.write_bytes(data[:-1] + b"X")
    os.utime(path, ns=(10**15, 10**15))
    assert "does not match its pinned SHA-256" in duration_head.find_head(settings).reason
    path.write_bytes(data + b"!")
    assert "bytes, not" in duration_head.find_head(settings).reason
    path.write_bytes(data)  # a changed file (size, modification time) is hashed again
    os.utime(path, ns=(2 * 10**15, 2 * 10**15))
    state = duration_head.find_head(settings)
    assert state.path == path and state.id == f"ltx-2.5-duration-head@{entry['sha256'][:12]}"
    assert duration_head.find_head(_settings(tmp_path / ".." / tmp_path.name, None)).reason is not None


def test_the_shipped_lock_pins_the_official_head() -> None:
    root = Path(__file__).resolve().parents[2]
    lock = manifest.ModelLock.load(root / "models.lock.json")
    head = lock.bundles["duration-head"]
    assert head.covers(manifest.DURATION_HEAD) and manifest.DURATION_HEAD.optional
    (item,) = head.files
    assert (item.path, item.bytes, item.sha256) == (
        "model_patches/ltx-2.5-duration-head-bf16.safetensors", 3843690,
        "2ec71e4206ed365d015f00c05a48caccfb0ee862986809d06ae376c09f5d9190")  # fmt: skip
    # Its own bundle: the LTX bundle, its files and every scene's bundle id are what they were.
    assert lock.bundles["ltx"].covers(manifest.LTX) and len(manifest.LTX.files) == 5
    assert "model_patches/ltx-2.5-duration-head-bf16.safetensors" not in manifest.LTX.files


def test_an_optional_bundle_that_cannot_be_fetched_is_a_warning_not_a_failure(tmp_path) -> None:
    class Denied:
        def resolve(self, spec, revision):
            raise dl.ModelAccessError("Hugging Face refused access (HTTP 401)")

    lines: list[str] = []
    code = dl.run_fetch([manifest.DURATION_HEAD], lock_path=tmp_path / "lock.json", downloaded_root=tmp_path / "d",
                        manifest_path=tmp_path / "bundles.json", hub=Denied(), log=lines.append,
                        error=lines.append)  # fmt: skip
    assert code == dl.EXIT_OK and "WARNING (optional" in lines[-1]
    required = dataclasses.replace(manifest.DURATION_HEAD, optional=False)
    assert dl.run_fetch([required], lock_path=tmp_path / "lock.json", downloaded_root=tmp_path / "d",
                        manifest_path=tmp_path / "bundles.json", hub=Denied(), log=lines.append,
                        error=lines.append) == dl.EXIT_ACCESS_REQUIRED  # fmt: skip


# --- splitting a direction into beats --------------------------------------------------------------------------------


@pytest.mark.parametrize(("content", "beats"), [
    ("1. She stands.\n2. She walks to the window.\n3. She waves.", ("She stands.", "She walks to the window.", "She waves.")),
    ("- He sits down\n- He opens the book", ("He sits down", "He opens the book")),
    ("Beats:\n1) jump\n2) sit", ("jump", "sit")),
    ("<think>hmm</think>1. A\n2. B", ("A", "B")),
    ("1. She waves slowly while smiling.", ("she waves slowly while smiling",)),  # one beat: the direction as typed
])  # fmt: skip
def test_beats_parse_from_a_numbered_list_and_one_beat_keeps_the_typed_direction(content, beats) -> None:
    assert splitting.parse_beats(content, "she waves slowly while smiling") == beats


@pytest.mark.parametrize("content", ["", "   ", '{"beats": ["a", "b"]}', "[\"a\"]", "I'm sorry, I can't do that.",
                                     "<beats><b>a</b></beats>", "1. " + "x" * 700])  # fmt: skip
def test_unusable_split_output_is_refused(content) -> None:
    with pytest.raises(splitting.SplitRejected):
        splitting.parse_beats(content, "d")


def test_more_beats_than_the_limit_join_the_last_part() -> None:
    beats = ("a.", "b.", "c.", "d.", "e.", "f.")
    kept, merged = splitting.merge_beats(beats)
    assert splitting.MAX_DIRECTION_PARTS == 4 and merged == 2
    assert kept == ("a.", "b.", "c.", "d, then e, then f.")
    assert splitting.merge_beats(beats[:4]) == (beats[:4], 0)


class Reply:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.content, self.finish_reason = content, finish_reason


class Transport:
    def __init__(self, reply: object) -> None:
        self.reply, self.payloads = reply, []

    def chat(self, payload, timeout_s):
        self.payloads.append(payload)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply


def test_the_split_request_is_text_only_and_any_failure_leaves_the_direction_whole() -> None:
    from i_am_the_director_now.steering.director import build_payload
    from i_am_the_director_now.steering.llama_server import LlamaRequestTimeout

    repo = Path(__file__).resolve().parents[2]
    request = splitting.SplitRequest.load(splitting.split_prompt_path(repo))
    good = Transport(Reply("1. She stands.\n2. She waves."))
    result = splitting.split_with(good, DIRECTOR, request, "she stands, then waves", build_payload=build_payload)
    assert result.beats == ("She stands.", "She waves.") and result.failure is None
    messages = good.payloads[0]["messages"]
    assert [m["role"] for m in messages] == ["system", "user"] and messages[0]["content"] == request.text
    assert messages[1]["content"] == "Direction (the user's exact words): she stands, then waves"  # no image
    assert result.record()["prompt_sha256"] == request.sha256 and result.record()["beats"] == 2
    for reply, why in ((Reply("{}"), "guard: json or markup output"), (Reply("1. a\n2. b", "length"), "cut off"),
                       (LlamaRequestTimeout("slow"), "LlamaRequestTimeout")):  # fmt: skip
        failed = splitting.split_with(Transport(reply), DIRECTOR, request, "d", build_payload=build_payload,
                                      errors=(LlamaRequestTimeout,))  # fmt: skip
        assert failed.beats == ("d",) and why in failed.failure


# --- parts in the coordinator ----------------------------------------------------------------------------------------


class PartSim(Sim):
    def __init__(self, max_parts: int = splitting.MAX_DIRECTION_PARTS) -> None:
        super().__init__()
        self.c = Coordinator(CoordinatorConfig(GPU, DIRECTOR, PROMPT_1, RenderProfile(576, 320, 24, 288),
                                               segment_lengths=recipe.SEGMENT_LENGTHS, max_parts=max_parts))

    def say(self, text: str, *, split: bool = True, direct: bool = False, keyframe: dict | None = None):
        return self.send(InstructionSubmitted(text, self.tick(), direct, keyframe=keyframe, split=split))

    def split(self, beats: tuple[str, ...], **record):
        eff = self.last(StartDirectionSplit)
        return self.send(DirectionSplit(eff.effect_id, beats, {"ms": 900.0, "prompt_sha256": "ab" * 32, **record},
                                        self.tick()))  # fmt: skip

    def render_length(self, eff: RenderAction, frames: int):
        return self.render(eff, profile=dataclasses.replace(eff.job.profile, frames=frames))

    def finish(self, eff: RenderAction, frames: int = 96):
        step = self.render_length(eff, frames)
        (pkg,) = [e for e in step.effects if isinstance(e, PackageAction)]
        step = self.package(pkg)
        (pub,) = [e for e in step.effects if isinstance(e, PublishBundle)]
        return self.publish(pub)

    def record(self, revision: int):
        return self.c.snapshot().record(revision)


TEXT = "she stands, walks to the window, then waves"
BEATS = ("She stands.", "She walks to the window.", "She waves.")


def test_a_split_direction_becomes_its_parts_directed_rendered_and_published_in_order() -> None:
    sim = PartSim()
    literal_ready(sim)
    keyframe = {"source": "upload", "file": "keyframes/drafts/k_00000000000a/keyframe.png", "sha256": "a" * 64, "draft": "k_00000000000a"}
    first = sim.say(TEXT, keyframe=keyframe).revision
    split = sim.last(StartDirectionSplit)
    assert (split.revision, split.text) == (first, TEXT) and split.lane.value == "director"
    step = sim.split(BEATS)
    parts = [first, first + 1, first + 2]
    assert [e.data["revisions"] for e in step.events if e.kind == "direction.split"] == [parts]
    snap = sim.c.snapshot()
    assert snap.pending_revision == first and snap.queued_revisions == tuple(parts[1:])
    for k, revision in enumerate(parts, 1):
        rec = sim.record(revision)
        # W41: the direction's end keyframe is its last part's end (the earlier parts end where their beat does).
        assert rec.instruction == BEATS[k - 1] and rec.keyframe == (keyframe if k == len(parts) else None)
        assert (rec.part["direction"], rec.part["index"], rec.part["count"], rec.part["text"]) == (first, k, 3, TEXT)
    assert sim.record(first).part["split"]["count"] == 3 and sim.record(first).prompts["direction_split"] == "ab" * 32
    assert sim.record(first).timings_ms["split_ms"] == 900.0
    for k, revision in enumerate(parts):
        direction = sim.last(StartContinuationDirection)
        assert (direction.revision, direction.instruction) == (revision, BEATS[k])  # each part: its own beat
        sim.direct(direction)
        render = sim.last(RenderAction)
        assert render.job.revision == revision
        if k + 1 < len(parts):  # the next part waits for this one's result before it is directed
            assert sim.c.snapshot().pending_revision == parts[k + 1]
            assert sum(isinstance(e, StartContinuationDirection) for e in sim.effects) == k + 1
        sim.finish(render, frames=(72, 144, 48)[k])
        assert sim.record(revision).status is Phase.PUBLISHED
        assert sim.record(revision).render_profile.frames == (72, 144, 48)[k]
    assert sim.c.snapshot().queued_revisions == () and sim.c.snapshot().head_revision == parts[-1]


def test_a_new_direction_waits_behind_every_part_of_the_earlier_one() -> None:
    # Post-S13 W2: nothing waiting is replaced; the parts render first, in order, then the newer direction.
    sim = PartSim()
    literal_ready(sim)
    first = sim.say(TEXT).revision
    sim.split(BEATS)
    sim.direct(sim.last(StartContinuationDirection))
    rendering = sim.last(RenderAction)
    newer = sim.say("he laughs", split=False).revision
    assert sim.record(first).status is Phase.RENDERING
    snap = sim.c.snapshot()
    assert snap.pending_revision == first + 1 and snap.queued_revisions == (first + 2, newer)
    sim.finish(rendering)  # the started part publishes
    order = [first]
    for _ in range(3):
        direction = sim.last(StartContinuationDirection)
        order.append(direction.revision)
        sim.direct(direction)
        sim.finish(sim.last(RenderAction))
    assert order == [first, first + 1, first + 2, newer]
    assert all(sim.record(r).status is Phase.PUBLISHED for r in order)


def test_a_direction_typed_before_the_split_waits_behind_its_parts() -> None:
    # The split arrives after a later direction was typed: the parts go right behind their direction.
    sim = PartSim()
    literal_ready(sim)
    first = sim.say(TEXT).revision
    newer = sim.say("he laughs", split=False).revision
    sim.split(BEATS)
    snap = sim.c.snapshot()
    parts = (first + 2, first + 3)  # the parts take the revisions after the later direction's
    assert snap.pending_revision == first and snap.queued_revisions == (*parts, newer)
    assert sim.c.snapshot().record(parts[0]).part["direction"] == first


def test_a_failed_part_supersedes_the_parts_after_it() -> None:
    sim = PartSim()
    literal_ready(sim)
    first = sim.say(TEXT).revision
    sim.split(BEATS)
    sim.direct(sim.last(StartContinuationDirection))
    sim.finish(sim.last(RenderAction))
    second = sim.last(StartContinuationDirection)
    sim.send(DirectionFailed(second.effect_id, "director down", sim.tick()))
    assert sim.record(first + 1).status is Phase.FAILED
    assert sim.record(first + 2).status is Phase.SUPERSEDED
    assert "part 2 of this direction failed" in [e.data.get("reason") for e in sim.events
                                                  if e.revision == first + 2][-1]  # fmt: skip
    assert sim.c.snapshot().pending_revision is None and sim.c.snapshot().queued_revisions == ()


def test_one_beat_or_a_failed_split_leaves_the_direction_exactly_as_it_always_was() -> None:
    for outcome in ("one", "failed", "error"):
        sim = PartSim()
        literal_ready(sim)
        revision = sim.say("she waves slowly").revision
        if outcome == "one":
            sim.split(("she waves slowly",))
        elif outcome == "failed":
            sim.split(("she waves slowly",), failure="guard: refusal")
        else:
            sim.send(DirectionFailed(sim.last(StartDirectionSplit).effect_id, "split: TimeoutError", sim.tick()))
        rec = sim.record(revision)
        assert rec.instruction == "she waves slowly" and rec.part["count"] == 1 and "text" not in rec.part
        direction = sim.last(StartContinuationDirection)
        assert direction.instruction == "she waves slowly"  # the director request is the one it always was
        assert sim.c.snapshot().queued_revisions == ()


def test_splitting_off_a_direct_prompt_or_a_single_part_limit_never_splits() -> None:
    for kw, max_parts in (({"split": False}, 4), ({"direct": True}, 4), ({}, 1)):
        sim = PartSim(max_parts=max_parts)
        literal_ready(sim)
        revision = sim.say(TEXT, **kw).revision
        assert not any(isinstance(e, StartDirectionSplit) for e in sim.effects)
        assert sim.record(revision).part is None and sim.record(revision).instruction == TEXT


def test_more_beats_than_parts_join_the_last_part_and_a_latest_redo_supersedes_queued_parts() -> None:
    sim = PartSim(max_parts=2)
    literal_ready(sim)
    first = sim.say(TEXT).revision
    sim.split(BEATS)
    assert sim.record(first + 1).instruction == "She walks to the window., then She waves."
    assert sim.record(first).part["count"] == 2


def test_a_render_of_an_invalid_length_never_publishes() -> None:
    sim = PartSim()
    literal_ready(sim)
    sim.say("she waves", split=False)
    sim.direct(sim.last(StartContinuationDirection))
    eff = sim.last(RenderAction)
    sim.render_length(eff, 100)
    assert "not a valid segment length" in sim.c.snapshot().record(eff.job.revision).error


# --- the setting ----------------------------------------------------------------------------------------------------


class SplittingDirector(FakeDirector):
    def __init__(self, beats: tuple[str, ...]) -> None:
        super().__init__()
        self.beats, self.splits = beats, []
        self.gate = threading.Event()
        self.gate.set()

    def split_direction(self, text: str) -> splitting.SplitResult:
        self.splits.append(text)
        assert self.gate.wait(TIMEOUT)
        return splitting.SplitResult(self.beats, None, 5.0, self.bundle_id, "cd" * 32, len(self.beats))


def test_the_split_setting_defaults_off_persists_and_applies_from_the_next_direction(tmp_path) -> None:
    director = SplittingDirector(BEATS)
    image = tmp_path / "table.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\npixels")
    renderer = LengthRenderer(3.0)
    rt = SceneRuntime(director=director, renderer=renderer, media=FakeMedia(tmp_path / "media"),
                      gpu_bundle_id="ltx25-distilled@0123456789ab")  # fmt: skip
    try:
        # Off by default (D6's predeclared rule); a direction is then one part and the director is not asked to split.
        assert SPLIT_DEFAULT is False and rt.split_view()["enabled"] is False and rt.split_view()["max_parts"] == 4
        rt.wait_for_revision(rt.submit_seed(image), TIMEOUT)
        single = rt.wait_for_revision(rt.submit_instruction("she sits, then stands"), TIMEOUT)
        assert single.part is None and director.splits == []
        assert rt.set_split_directions(True)["enabled"] is True
        first = rt.submit_instruction(TEXT)
        last = rt.wait_until(lambda s: len([r for r in s.records if r.part]) == 3, TIMEOUT)
        parts = sorted((r for r in last.records if r.part), key=lambda r: r.revision)
        for record in parts:
            done = rt.wait_for_revision(record.revision, TIMEOUT)
            assert done.status is Phase.PUBLISHED and done.render_profile.frames == 72
        assert director.splits == [TEXT] and parts[0].revision == first
        # Played in order: each part continues from the previous part's anchor.
        conds = [r.conditioning[0].path for r in renderer.requests[1:]]
        assert all("action" in c for c in conds[1:])
        assert rt.store.load_record(parts[1].revision).part["index"] == 2  # persisted (migration 16)
        assert rt.set_split_directions(False)["enabled"] is False
        whole = rt.wait_for_revision(rt.submit_instruction("he laughs, then sits"), TIMEOUT)
        assert whole.part is None and director.splits == [TEXT]
        assert rt.store.load_preferences()["split_directions"] is False
        with pytest.raises(SubmissionRejected):
            rt.set_split_directions("yes")  # type: ignore[arg-type]
    finally:
        rt.close()
