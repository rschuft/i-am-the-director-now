"""GPU-worker protocol: strict parsing, recipe-locked conditioning, framing limits."""

import dataclasses
import json
import tomllib
from pathlib import Path

import pytest

from i_am_the_director_now.inference import protocol, recipe
from i_am_the_director_now.inference.protocol import (
    Complete,
    Conditioning,
    DeviceInfo,
    ErrorMessage,
    MotionPrefix,
    Progress,
    ProtocolError,
    Ready,
    RenderRequest,
    ShutdownRequest,
    decode_server_message,
    decode_worker_message,
    encode,
)

REPO = Path(__file__).resolve().parents[2]
BUNDLE = "ltx25-distilled@49b093a39c19"
OUT = "C:\\media\\staging\\job_0042"
ANCHOR = "C:\\media\\anchors\\anchor_0041.png"
UPLOAD = "C:\\media\\uploads\\opening.png"


def _common(**kw):
    base = {"job_id": "job_0042", "revision": 42, "model_bundle_id": BUNDLE, "prompt": "The person sets the table.",
            "seed": 7, "output_dir": OUT}  # fmt: skip
    base.update(kw)
    return base


def _complete(**kw) -> Complete:
    data = dict(
        job_id="job_0042", revision=42, mode="continuation", model_bundle_id=BUNDLE,
        media_path=OUT + "\\render.mp4", media_format=protocol.MEDIA_FORMAT_MP4, width=576, height=320,
        stage1_width=288, stage1_height=160, fps=24, frames=49, has_audio=True, audio_sample_rate=48000,
        duration_s=49 / 24, timings={k: 1.5 for k in protocol.TIMING_KEYS}, peak_vram_bytes=10,
        peak_vram_reserved_bytes=12, vram_allocated_after_bytes=1, vram_reserved_after_bytes=2,
        host_rss_bytes=3, io_read_bytes=4, worker_pid=1234, load_count=1, cuda_init_count=1, jobs_completed=2,
    )  # fmt: skip
    data.update(kw)
    return Complete(**data)


def test_recipe_matches_components_lock() -> None:
    lock = tomllib.loads((REPO / "components.lock.toml").read_text(encoding="utf-8"))["recipe"]
    assert lock["id"] == recipe.RECIPE_ID and lock["pipeline"] == recipe.PIPELINE
    assert (lock["width"], lock["height"], lock["fps"], lock["action_frames"]) == (768, 448, 24, 288)
    assert recipe.ACTION_PROFILE == (768, 448, 24, 288) == (lock["width"], lock["height"], lock["fps"], lock["action_frames"])
    assert (lock["continuation_render_frames"], lock["opening_render_frames"]) == (
        recipe.CONTINUATION_RENDER_FRAMES, recipe.OPENING_RENDER_FRAMES)  # fmt: skip
    # Upstream halves the FINAL size for stage 1; the request is never doubled.
    assert recipe.stage1_size(768, 448) == (384, 224) == (lock["stage1_width"], lock["stage1_height"])
    for frames in (recipe.CONTINUATION_RENDER_FRAMES, recipe.OPENING_RENDER_FRAMES):
        assert (frames - 1) % 8 == 0  # upstream's causal grid
    assert recipe.WIDTH % 64 == 0 and recipe.HEIGHT % 64 == 0
    # Every new segment publishes exactly 12 s: a prefix's 25 regenerated frames or the opening's last are dropped.
    assert recipe.SEGMENT_FRAMES / recipe.FPS == 12.0
    assert recipe.CONTINUATION_RENDER_FRAMES - recipe.MOTION_PREFIX_FRAMES - 1 == recipe.SEGMENT_FRAMES
    assert recipe.OPENING_RENDER_FRAMES - 1 == recipe.SEGMENT_FRAMES


def test_mode_constructors_lock_the_upstream_bindings() -> None:
    opening = RenderRequest.seeded_opening(image_path=UPLOAD, **_common())
    cont = RenderRequest.continuation(anchor_path=ANCHOR, **_common())
    # The seeded opening's upload is the literal first frame, bound exactly like an anchor.
    assert [(c.path, c.binding, c.frame_idx, c.strength) for c in opening.conditioning] == [
        (UPLOAD, "replace", 0, recipe.ANCHOR_REPLACE_STRENGTH)
    ]
    assert [(c.binding, c.frame_idx, c.strength) for c in cont.conditioning] == [
        ("replace", 0, recipe.ANCHOR_REPLACE_STRENGTH)
    ]
    for request in (opening, cont):  # without a motion prefix: the opening length, 288 frames published
        assert (request.width, request.height, request.fps, request.frames) == (768, 448, 24, 289)
        assert request.output_frames == recipe.SEGMENT_FRAMES
        assert decode_server_message(encode(request)) == request


def test_each_mode_accepts_only_a_render_that_publishes_a_valid_length() -> None:
    # Post-S13 D6: the render is the published length (48..480 in steps of 8 since W38, the pre-D6 288 among them) + 1,
    # or + 25 with a motion prefix; anything else is refused.
    assert RenderRequest.continuation(anchor_path=ANCHOR, frames=49, **_common()).output_frames == 48
    for frames in (50, 45, 41, 489, 497, 265 + 1):  # 489: 488 published frames, one step past 20 s
        with pytest.raises(ProtocolError, match="frames"):
            RenderRequest.continuation(anchor_path=ANCHOR, frames=frames, **_common())
    with pytest.raises(ProtocolError, match="489 frames"):
        RenderRequest.seeded_opening(image_path=UPLOAD, frames=489, **_common())
    assert RenderRequest.seeded_opening(image_path=UPLOAD, frames=481, **_common()).output_frames == 480  # W38: 20 s
    prefix = MotionPrefix(ACTION, 263, 24, recipe.MOTION_PREFIX_STRENGTH)
    with pytest.raises(ProtocolError, match="513 frames"):
        RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, frames=513, **_common())
    # W38c: no render above 481 frames (the model's 20 s position range): a continuation with a prefix publishes 456.
    assert RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, frames=481, **_common()).output_frames == 456
    for frames in (489, 505):
        with pytest.raises(ProtocolError, match=f"{frames} frames"):
            RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, frames=frames, **_common())
    assert RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, frames=73, **_common()).output_frames == 48


@pytest.mark.parametrize(
    ("mode", "items", "why"),
    [
        ("seeded_opening", [(UPLOAD, 0, "guide", 0.5)], "the opening replaces frame 0, never a soft guide"),
        ("seeded_opening", [(UPLOAD, 0, "replace", 0.5)], "replace strength is recipe-locked"),
        ("reference_bootstrap", [(UPLOAD, 0, "guide", 0.5)], "the soft-guide mode is gone"),
        ("continuation", [(ANCHOR, 0, "guide", 1.0)], "continuation replaces frame 0"),
        ("continuation", [(ANCHOR, 9, "replace", 1.0)], "continuation anchors frame 0"),
        ("idle", [(ANCHOR, 0, "replace", 1.0)], "the idle mode is gone"),
    ],
)
def test_mode_conditioning_shapes_are_enforced(mode, items, why) -> None:
    conditioning = tuple(Conditioning(p, f, b, s) for p, f, b, s in items)
    with pytest.raises(ProtocolError, match="conditioning must|mode must be"):
        RenderRequest(mode=mode, conditioning=conditioning, width=768, height=448, fps=24, frames=289, **_common())


def test_replace_must_start_a_causal_latent() -> None:
    Conditioning(ANCHOR, 9, "replace", 1.0)
    with pytest.raises(ProtocolError, match="1 \\+ 8k"):
        Conditioning(ANCHOR, 48, "replace", 1.0)
    assert Conditioning(ANCHOR, 48, "guide", 1.0).frame_idx == 48


@pytest.mark.parametrize(
    "path",
    [
        "media\\anchor.png",  # relative
        "C:\\media\\..\\secrets\\anchor.png",
        "C:/media/anchor.png",
        "\\\\server\\share\\anchor.png",
        "C:\\media\\anchor.png:stream",
        "C:\\media\\\\anchor.png",
        "C:\\media\\anchor.gif",
        "C:\\media\\anchor\x07.png",
    ],
)
def test_unsafe_conditioning_paths_are_rejected(path) -> None:
    with pytest.raises(ProtocolError):
        Conditioning(path, 0, "replace", 1.0)


def test_final_size_only_and_profile_locked() -> None:
    for kw in ({"width": 1152, "height": 640}, {"width": 288, "height": 160}, {"fps": 25}, {"frames": 50}):
        with pytest.raises(ProtocolError):
            RenderRequest.continuation(anchor_path=ANCHOR, **_common(**kw))


def _line(data: dict) -> bytes:
    return json.dumps(data).encode() + b"\n"


def test_strict_decoding() -> None:
    good = RenderRequest.continuation(anchor_path=ANCHOR, **_common()).to_json()
    assert isinstance(decode_server_message(_line(good)), RenderRequest)
    mutations = [
        {**good, "protocol": 2},
        {**good, "protocol": True},
        {**good, "type": "complete"},
        {**good, "extra": 1},
        {k: v for k, v in good.items() if k != "seed"},
        {**good, "seed": True},
        {**good, "seed": -1},
        {**good, "revision": 1.0},
        {**good, "job_id": "job 42"},
        {**good, "model_bundle_id": "ltx"},
        {**good, "prompt": " "},
        {**good, "prompt": "x" * (protocol.MAX_PROMPT_CHARS + 1)},
        {**good, "prompt": "a\x00b"},
        {**good, "output_dir": "relative\\dir"},
        {**good, "conditioning": []},
        {**good, "conditioning": [{**good["conditioning"][0], "strength": "1"}]},
        {**good, "conditioning": [{**good["conditioning"][0], "bytes": "AAAA"}]},
    ]
    for data in mutations:
        with pytest.raises(ProtocolError):
            decode_server_message(_line(data))
    for raw in (b"not json\n", b"[1]\n", b'{"protocol":1,"type":"render","seed":NaN}\n'):
        with pytest.raises(ProtocolError):
            decode_server_message(raw)
    with pytest.raises(ProtocolError, match="exceeds"):
        decode_server_message(b"{" + b" " * protocol.MAX_LINE_BYTES + b"}")
    assert protocol.peek_job_id(_line({"job_id": "job_9", "type": "bogus"})) == "job_9"
    assert isinstance(decode_server_message(encode(ShutdownRequest())), ShutdownRequest)


def test_the_removed_identity_hold_keys_are_unknown_keys() -> None:
    """Post-S13 W37 removed ``reference_sheet``, W49 ``reference_adapter`` (identity hold), W48a ``references`` (the
    scene's reference pictures, which the worker ignored): a request naming any is refused as an unknown key; one
    without them is the request it always was."""
    good = RenderRequest.continuation(anchor_path=ANCHOR, **_common()).to_json()
    assert set(good) == set(RenderRequest.KEYS) and RenderRequest.OPTIONAL_KEYS == ("prefix", "tail")
    picture = [{"path": UPLOAD, "role": "subject", "label": "A", "slot": 1}]
    for key, value in (("reference_sheet", {"path": UPLOAD}), ("reference_adapter", {"id": "licon-msr-v2", "sha256": "a" * 64}),
                       ("references", picture)):
        assert key not in RenderRequest.OPTIONAL_KEYS
        with pytest.raises(ProtocolError):
            decode_server_message(_line({**good, key: value}))


ACTION = "C:\\media\\published\\e0001-r000002-action\\action.mp4"


def test_a_continuation_may_carry_a_motion_prefix_that_its_output_drops() -> None:
    prefix = MotionPrefix(ACTION, 263, 24, recipe.MOTION_PREFIX_STRENGTH)
    cont = RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, **_common())
    # The anchor stays the frame-0 conditioning; the prefix only adds the frames that preceded it.
    assert protocol.expected_conditioning_shape("continuation", 313) == (("replace", 0, 1.0),)
    # 313 rendered = 24 prefix frames + the anchor + 288 published frames: the output starts on the frame after the anchor.
    assert cont.conditioning[0].path == ANCHOR and cont.frames == 313 and cont.output_frames == 288
    line = encode(cont)
    assert decode_server_message(line) == cont
    assert json.loads(line)["prefix"] == {"path": ACTION, "start_frame": 263, "frames": 24, "strength": 1.0}
    plain = RenderRequest.continuation(anchor_path=ANCHOR, **_common())
    assert "prefix" not in plain.to_json() and (plain.frames, plain.output_frames) == (289, 288)
    assert recipe.MOTION_PREFIX_FRAMES % 8 == 0 and 8 <= recipe.MOTION_PREFIX_FRAMES <= recipe.MOTION_PREFIX_MAX_FRAMES


def test_motion_prefix_shape_is_recipe_locked() -> None:
    def cont(**kw):
        fields = {"path": ACTION, "start_frame": 263, "frames": 24, "strength": 1.0, **kw}
        return RenderRequest.continuation(anchor_path=ANCHOR, prefix=MotionPrefix(**fields), **_common())

    for kw in ({"frames": 20}, {"frames": 0}, {"frames": 56}, {"strength": 0.5}, {"path": ACTION[:-4] + ".png"},
               {"path": "relative\\action.mp4"}, {"start_frame": -1}, {"frames": True}):  # fmt: skip
        with pytest.raises(ProtocolError):
            cont(**kw)
    for frames in (8, 32, 48):  # post-S13 D6: the render grows with the prefix; the published length stays 288
        assert (cont(frames=frames).frames, cont(frames=frames).output_frames) == (288 + frames + 1, 288)
    prefix = MotionPrefix(ACTION, 263, 24, 1.0)
    opening = RenderRequest.seeded_opening(image_path=UPLOAD, **_common())
    with pytest.raises(ProtocolError, match="only a continuation"):
        dataclasses.replace(opening, frames=313, prefix=prefix)
    good = cont().to_json()
    for data in (
        {**good, "prefix": None},
        {**good, "prefix": [ACTION]},
        {**good, "prefix": {**good["prefix"], "extra": 1}},
        {**good, "prefix": {k: v for k, v in good["prefix"].items() if k != "frames"}},
        {**good, "prefix": {**good["prefix"], "frames": 24.0}},
    ):
        with pytest.raises(ProtocolError):
            decode_server_message(_line(data))


def test_worker_messages_round_trip() -> None:
    ready = Ready(
        worker_pid=4321, generation=2, model_bundle_id=BUNDLE, recipe_id=recipe.RECIPE_ID, fake=False,
        device=DeviceInfo("NVIDIA GeForce RTX 5090", "12.0", 34190458880), load_ms=12.5, load_count=1,
        cuda_init_count=1,
    )  # fmt: skip
    messages = [
        ready,
        Progress("job_0042", "diffusion"),
        _complete(),
        ErrorMessage("job_0042", "OOM", "CUDA out of memory", False),
        ErrorMessage(None, "BUNDLE_UNAVAILABLE", "missing", True),
    ]
    for message in messages:
        line = encode(message)
        assert line.endswith(b"\n") and line.count(b"\n") == 1
        assert decode_worker_message(line) == message


def test_worker_message_validation() -> None:
    good = _complete().to_json()
    for data in (
        {**good, "timings": {"total_ms": 1.0}},
        {**good, "media_format": "webm"},
        {**good, "has_audio": 1},
        {**good, "jobs_completed": 0},
        {**good, "media_path": "render.mp4"},
    ):
        with pytest.raises(ProtocolError):
            decode_worker_message(_line(data))
    with pytest.raises(ProtocolError):
        decode_worker_message(_line({"protocol": 1, "type": "progress", "job_id": "j", "phase": "sleeping"}))
    with pytest.raises(ProtocolError):
        ErrorMessage("j", "SEGFAULT", "x", True)
    long = ErrorMessage("j", "INTERNAL", "x" * 5000, False)
    assert len(long.message) == protocol.MAX_MESSAGE_CHARS


def test_is_within_is_case_insensitive_and_boundary_safe() -> None:
    assert protocol.is_within("C:\\Media\\Staging\\job\\render.mp4", "c:\\media\\staging")
    assert not protocol.is_within("C:\\media\\staging2\\x.mp4", "C:\\media\\staging")
    assert protocol.is_within("C:\\media", "C:\\media\\")


REFERENCE = "C:\\media\\published\\e0001-r000001-literal\\anchor.png"


def test_a_continuation_may_carry_the_scene_reference_as_an_out_of_clip_guide() -> None:
    prefix = MotionPrefix(ACTION, 263, 24, recipe.MOTION_PREFIX_STRENGTH)
    cont = RenderRequest.continuation(anchor_path=ANCHOR, prefix=prefix, reference_path=REFERENCE, **_common())
    assert cont.conditioning[0] == Conditioning(ANCHOR, 0, "replace", recipe.ANCHOR_REPLACE_STRENGTH)
    assert cont.reference == Conditioning(REFERENCE, recipe.REFERENCE_GUIDE_FRAME_IDX, "guide",
                                          recipe.REFERENCE_GUIDE_STRENGTH)  # fmt: skip
    assert recipe.REFERENCE_GUIDE_FRAME_IDX < 0 and cont.output_frames == 288  # never an output frame
    assert decode_server_message(encode(cont)) == cont
    assert protocol.expected_conditioning_shape("continuation", 313, reference=True) == (
        ("replace", 0, 1.0), ("guide", recipe.REFERENCE_GUIDE_FRAME_IDX, recipe.REFERENCE_GUIDE_STRENGTH))
    plain = RenderRequest.continuation(anchor_path=ANCHOR, **_common())
    assert plain.reference is None and len(plain.to_json()["conditioning"]) == 1  # without it: as before
    assert decode_server_message(encode(plain)) == plain


def test_the_reference_guide_is_recipe_locked_and_continuation_only() -> None:
    def data(mode: str, items: list[dict]) -> dict:
        return {"protocol": protocol.PROTOCOL_VERSION, "type": "render", "mode": mode, "conditioning": items,
                "width": 768, "height": 448, "fps": 24, "frames": 289, **_common()}  # fmt: skip

    first = {"path": ANCHOR, "frame_idx": 0, "binding": "replace", "strength": 1.0}
    guide = {"path": REFERENCE, "frame_idx": recipe.REFERENCE_GUIDE_FRAME_IDX, "binding": "guide",
             "strength": recipe.REFERENCE_GUIDE_STRENGTH}  # fmt: skip
    assert RenderRequest.from_json(data("continuation", [first, guide])).reference is not None
    bad = [
        ("continuation", [first, {**guide, "frame_idx": recipe.REFERENCE_GUIDE_FRAME_IDX - 8}]),
        ("continuation", [first, {**guide, "strength": 0.37}]),
        ("continuation", [first, {**guide, "binding": "replace"}]),  # a replace never sits before the clip
        ("continuation", [guide, first]),
        ("continuation", [first, guide, guide]),
        ("seeded_opening", [first, guide]),
    ]
    for mode, items in bad:
        with pytest.raises(ProtocolError):
            RenderRequest.from_json(data(mode, items))
    with pytest.raises(ProtocolError, match="only a guide"):
        Conditioning(REFERENCE, -1, "replace", 1.0)
    with pytest.raises(ProtocolError):
        protocol.expected_conditioning_shape("idle", 289)  # the idle mode is gone


# --- post-S13 D-ui: selectable sizes and per-step diffusion progress ---------------------------


@pytest.mark.parametrize("size", recipe.SIZES)
def test_every_selectable_size_is_a_two_stage_size_for_every_mode(size) -> None:
    width, height = size
    assert width % 64 == 0 and height % 64 == 0 and recipe.stage1_size(width, height) == (width // 2, height // 2)
    kw = _common(width=width, height=height)
    for request in (RenderRequest.seeded_opening(image_path=UPLOAD, **kw), RenderRequest.continuation(anchor_path=ANCHOR, **kw)):
        assert (request.width, request.height, request.fps, request.frames) == (width, height, 24, 289)
        assert decode_server_message(encode(request)) == request
    assert recipe.MEASURED_ACTION_S[size] > 0


def test_unsupported_sizes_are_rejected() -> None:
    for width, height in ((640, 360), (1280, 720), (800, 448), (448, 256)):
        with pytest.raises(ProtocolError):
            RenderRequest.continuation(anchor_path=ANCHOR, **_common(width=width, height=height))
        with pytest.raises(ValueError):
            recipe.check_size(width, height)
    assert recipe.DEFAULT_SIZE == (recipe.WIDTH, recipe.HEIGHT) == (768, 448) and recipe.DEFAULT_SIZE in recipe.SIZES
    # Post-S13 R1: the two larger sizes measured on the target PC, in ascending order, each with its time.
    assert recipe.SIZES == ((576, 320), (768, 448), (1024, 576), (1280, 704), (1536, 896))
    assert list(recipe.MEASURED_ACTION_S) == list(recipe.SIZES)


def test_diffusion_progress_may_count_steps() -> None:
    plain, stepped = Progress("job_1", "diffusion"), Progress("job_1", "diffusion", 4, 11)
    assert encode(plain) == b'{"protocol":1,"type":"progress","job_id":"job_1","phase":"diffusion"}\n'  # protocol-1 line
    assert decode_worker_message(encode(stepped)) == stepped
    assert json.loads(encode(stepped))["step"] == 4
    for bad in (dict(phase="decode", step=1, steps=11), dict(phase="diffusion", step=1), dict(phase="diffusion", step=12,
                steps=11), dict(phase="diffusion", step=-1, steps=11), dict(phase="diffusion", step=1, steps=0)):  # fmt: skip
        with pytest.raises(ProtocolError):
            Progress("job_1", **bad)
    with pytest.raises(ProtocolError):
        decode_worker_message(_line({"protocol": 1, "type": "progress", "job_id": "j", "phase": "diffusion", "step": 2}))
    with pytest.raises(ProtocolError):
        decode_worker_message(_line({"protocol": 1, "type": "progress", "job_id": "j", "phase": "diffusion", "step": True,
                                     "steps": 11}))  # fmt: skip


def test_a_cancel_names_one_job_and_is_answered_by_a_cancelled_error() -> None:
    """W47: ``cancel`` is a server message of its own (only its job id); the worker's answer to the stopped render is
    the non-fatal error code CANCELLED."""
    from i_am_the_director_now.inference.protocol import CancelRequest

    line = encode(CancelRequest("job_0042"))
    assert line == b'{"protocol":1,"type":"cancel","job_id":"job_0042"}\n'
    assert decode_server_message(line) == CancelRequest("job_0042")
    for bad in ({"protocol": 1, "type": "cancel"}, {"protocol": 1, "type": "cancel", "job_id": "job_1", "x": 1},
                {"protocol": 1, "type": "cancel", "job_id": "no spaces allowed"}):  # fmt: skip
        with pytest.raises(ProtocolError):
            decode_server_message(_line(bad))
    answer = decode_worker_message(encode(ErrorMessage("job_0042", "CANCELLED", "job job_0042 was cancelled", False)))
    assert answer == ErrorMessage("job_0042", "CANCELLED", "job job_0042 was cancelled", False)
