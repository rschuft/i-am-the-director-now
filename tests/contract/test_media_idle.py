"""S05 FFmpeg contract: canonical animated idle loops (A -> motion -> A), decoded seam and motion checks.

Everything is synthetic and generated at test time with the bootstrap-resolved FFmpeg: a
textured 576x320 anchor and fake "LTX idle" renders (49 frames, H.264 + AAC like upstream's
``encode_video``) returned by an in-process fake renderer in place of the GPU worker. A
16x16 marker in the top-left corner carries the source frame index (grey ``60 + 3k``), so a
decoded frame tells which source frame it is.
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from i_am_the_director_now.inference import protocol, recipe
from i_am_the_director_now.inference.client import WorkerTimeout
from i_am_the_director_now.inference.protocol import Complete, RenderRequest
from i_am_the_director_now.media import idle
from i_am_the_director_now.media.anchors import sha256_file
from i_am_the_director_now.media.bundle import (
    BundleError,
    publish_bundle,
    read_part_manifest,
    read_published_bundle,
    stage_file_record,
    write_part_manifest,
)
from i_am_the_director_now.media.ffmpeg import FFmpegError, FFmpegTools, ffmpeg_args, probe, run_tool
from i_am_the_director_now.settings import load_settings

BUNDLE = "ltx-2.5@0123456789ab"
W, H, FPS = recipe.WIDTH, recipe.HEIGHT, recipe.FPS
IMAGES = Path(__file__).resolve().parents[1] / "fixtures" / "images"
MARK = 16

try:
    TOOLS = FFmpegTools.from_settings(load_settings())
    SKIP = None
except FFmpegError as exc:
    TOOLS, SKIP = None, str(exc)

pytestmark = [
    pytest.mark.skipif(sys.platform != "win32", reason="Windows FFmpeg build and job objects"),
    pytest.mark.skipif(SKIP is not None, reason=SKIP or ""),
]


def marker(k: int) -> int:
    return 60 + 3 * k


def textured_anchor() -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    r = 128 + 60 * np.sin(x / 23.0) * np.cos(y / 17.0) + 30 * np.sin((x + y) / 7.0)
    g = 110 + 50 * np.cos(x / 31.0) + 40 * np.sin(y / 11.0)
    b = 90 + 70 * np.sin(np.hypot(x - W / 2, y - H / 2) / 19.0)
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def write_anchor(path: Path) -> Path:
    Image.fromarray(textured_anchor(), "RGB").save(path)
    return path


def with_marker(frame: np.ndarray, k: int) -> np.ndarray:
    out = frame.copy()
    out[:MARK, :MARK] = marker(k)
    return out


def encode_source(frames: list[np.ndarray], path: Path) -> Path:
    """Upstream-like source: libx264 High yuv420p crf 19 + AAC sine, BT.709 tags, 24 FPS."""
    raw = path.with_suffix(".rgb")
    raw.write_bytes(b"".join(f.tobytes() for f in frames))
    run_tool(
        ffmpeg_args(
            TOOLS, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(raw),
            "-f", "lavfi", "-t", f"{len(frames) / FPS:.6f}", "-i", "sine=frequency=440:sample_rate=48000",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-ac", "2", str(path),
        ),
        cwd=path.parent,
    )  # fmt: skip
    raw.unlink()
    return path


def returning_source(anchor: np.ndarray) -> list[np.ndarray]:
    """A calm loop that returns: zoom ping-pong over 48 frames; frame 48 equals frame 0."""
    image = Image.fromarray(anchor, "RGB")
    body = [np.frombuffer(b, np.uint8).reshape(H, W, 3) for b in idle.micromotion_frames(image, 48, 0.02)]
    frames = [with_marker(f, k) for k, f in enumerate(body)]
    return [*frames, with_marker(body[0], 0)]


def drifting_source(anchor: np.ndarray) -> list[np.ndarray]:
    """Never comes back: the picture slides one pixel per frame."""
    return [with_marker(np.roll(anchor, k, axis=1), k) for k in range(recipe.IDLE_FRAMES)]


def static_source(anchor: np.ndarray) -> list[np.ndarray]:
    return [anchor.copy() for _ in range(recipe.IDLE_FRAMES)]


class FakeRenderer:
    """Stands in for ``GpuWorkerClient.render``: validates the request, writes a source MP4."""

    def __init__(self, make_frames, *, fail: Exception | None = None) -> None:
        self.make_frames, self.fail, self.requests = make_frames, fail, []

    def __call__(self, request: RenderRequest) -> Complete:
        RenderRequest.from_json(request.to_json())  # the worker parses exactly this
        self.requests.append(request)
        if self.fail is not None:
            raise self.fail
        with Image.open(request.conditioning[0].path) as image:
            anchor = np.asarray(image.convert("RGB"))
        media = encode_source(self.make_frames(anchor), Path(request.output_dir) / "render.mp4")
        return Complete(
            job_id=request.job_id, revision=request.revision, mode=request.mode,
            model_bundle_id=request.model_bundle_id, media_path=str(media), media_format=protocol.MEDIA_FORMAT_MP4,
            width=W, height=H, stage1_width=W // 2, stage1_height=H // 2, fps=FPS, frames=request.frames,
            has_audio=True, audio_sample_rate=48000, duration_s=request.frames / FPS,
            timings={k: 1.0 for k in protocol.TIMING_KEYS}, peak_vram_bytes=1, peak_vram_reserved_bytes=1,
            vram_allocated_after_bytes=0, vram_reserved_after_bytes=0, host_rss_bytes=1, io_read_bytes=0,
            worker_pid=4321, load_count=1, cuda_init_count=1, jobs_completed=len(self.requests),
        )  # fmt: skip


def renderer(fake: FakeRenderer, output_dir: Path) -> idle.IdleRenderer:
    return idle.IdleRenderer(render=fake, model_bundle_id=BUNDLE, output_dir=output_dir)


def decoded(path: Path) -> np.ndarray:
    return idle.decode_rgb_frames(TOOLS, path, probe(TOOLS, path), timeout_s=60)


def stage_action(staging: Path) -> Path:
    """A packaged action part (S04 shape): action.mp4 + anchor.png owned by the action."""
    staging.mkdir(parents=True)
    anchor = write_anchor(staging / "anchor.png")
    encode_source([textured_anchor()] * recipe.ACTION_FRAMES, staging / "action.mp4")
    files = (stage_file_record(staging / "action.mp4", "action_video"), stage_file_record(anchor, "next_anchor"))
    ref = {"file": "anchor.png", "sha256": sha256_file(anchor), "width": W, "height": H, "format": "png/rgb24"}
    write_part_manifest(staging, "action", files=files, anchor=ref, body={"job_id": staging.name})
    return anchor


@pytest.fixture
def media(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "media" / "staging", tmp_path / "media" / "published"


# --- LTX path ---------------------------------------------------------------------------


def test_ltx_initial_idle_drops_the_terminal_frame_and_validates_decoded(media, tmp_path, monkeypatch) -> None:
    staging_root, published = media
    monkeypatch.setattr(recipe, "IDLE_TAIL_DISSOLVE_FRAMES", 0)  # so the last frame shows its own marker
    scene = staging_root / "scene_a0"
    upload = write_anchor(tmp_path / "upload.png")
    fake = FakeRenderer(returning_source)
    built = idle.build_initial_idle_from_anchor(
        TOOLS, upload, staging_dir=scene, renderer=renderer(fake, scene / "idle-render")
    )

    assert built.source == idle.SOURCE_LTX, built.diagnostics
    # One request, recipe-locked: same anchor replaces frame 0 and guides frame 48, fixed idle prompt.
    (request,) = fake.requests
    assert request.mode == "idle" and request.prompt == recipe.IDLE_PROMPT
    shape = [(c.binding, c.frame_idx, c.strength) for c in request.conditioning]
    assert shape == [("replace", 0, 1.0), ("guide", 48, recipe.IDLE_END_GUIDE_STRENGTH)]
    anchor_sha = sha256_file(scene / "anchor.png")
    assert anchor_sha == sha256_file(upload)
    assert {sha256_file(Path(c.path)) for c in request.conditioning} == {anchor_sha}
    assert Path(request.conditioning[0].path) == (scene / "anchor.png").resolve()

    # 49 source frames -> 48 presented; the last presented frame is source 47, not the seam copy.
    frames = decoded(built.idle_path)
    assert len(frames) == recipe.IDLE_LOOP_FRAMES == 48
    last_marker = float(frames[-1][2 : MARK - 2, 2 : MARK - 2].mean())
    assert abs(last_marker - marker(47)) < 4, last_marker
    assert abs(float(frames[0][2 : MARK - 2, 2 : MARK - 2].mean()) - marker(0)) < 4

    m = built.metrics
    assert idle.loop_problems(m, 48) == []
    assert m.source_end_psnr_db >= m.source_start_psnr_db - recipe.IDLE_SEAM_MAX_END_DROP_DB
    assert m.first_psnr_db >= recipe.IDLE_SEAM_MIN_PSNR_DB and m.last_psnr_db >= recipe.IDLE_SEAM_MIN_PSNR_DB
    assert m.motion_amplitude >= recipe.IDLE_MOTION_FLOOR
    assert m.audio_peak_dbfs == -math.inf  # digital silence: nothing to repeat

    manifest = read_part_manifest(scene, "idle")
    assert manifest == built.manifest
    assert manifest["idle_source"] == "ltx" and manifest["kind"] == "initial-idle"
    assert manifest["loop"]["duplicate_terminal_frame_dropped"] is True
    assert (manifest["loop"]["frames"], manifest["loop"]["source_frames"]) == (48, 49)
    assert manifest["anchor"]["sha256"] == manifest["conditioning_anchor"]["sha256"] == anchor_sha
    assert set(manifest["files"]) == {"idle.mp4", "anchor.png"}
    assert manifest["provenance"]["prompt"] == recipe.IDLE_PROMPT
    assert manifest["media"]["idle"]["audio"]["codec"] == "aac"
    # The worker's raw render lived inside the staging dir: removed, nothing stray remains.
    assert sorted(p.name for p in scene.iterdir()) == ["anchor.png", "idle.mp4", "idle.part.json"]

    bundle = publish_bundle(scene, published, "a0_literal")
    data = read_published_bundle(bundle.path)
    assert data["kind"] == "initial-idle" and data["anchor"]["sha256"] == anchor_sha
    # The successor's frame-0 conditioning uses that same published file.
    successor = RenderRequest.continuation(
        anchor_path=str(bundle.path / "anchor.png"), job_id="job_0001", revision=1, model_bundle_id=BUNDLE,
        prompt="The person sets the table.", seed=1, output_dir=str(tmp_path),
    )  # fmt: skip
    assert sha256_file(Path(successor.conditioning[0].path)) == anchor_sha


@pytest.mark.parametrize(
    ("make_frames", "expected"),
    [(drifting_source, "does not return to the anchor"), (static_source, "static clip")],
    ids=["does-not-return", "static"],
)
def test_ltx_idle_that_fails_validation_falls_back_to_marked_micromotion(media, tmp_path, make_frames, expected):
    staging_root, published = media
    scene = staging_root / "scene_a0"
    raw = tmp_path / "raw"  # outside staging: the worker file is kept for diagnosis
    built = idle.build_initial_idle_from_anchor(
        TOOLS, write_anchor(tmp_path / "upload.png"), staging_dir=scene, renderer=renderer(FakeRenderer(make_frames), raw)
    )
    assert built.source == idle.SOURCE_FALLBACK
    ltx, fallback = built.diagnostics
    assert ltx["source"] == "ltx" and not ltx["accepted"] and any(expected in p for p in ltx["problems"])
    assert ltx["metrics"] is not None and fallback["accepted"]
    assert (raw / "render.mp4").is_file()
    manifest = built.manifest
    assert manifest["idle_source"] == "fallback_micromotion"
    assert "not character motion" in manifest["motion"]
    assert "not character motion" in manifest["provenance"]["animates"]
    assert manifest["loop"]["frames"] == recipe.FALLBACK_LOOP_FRAMES
    assert publish_bundle(scene, published, "a0").manifest["kind"] == "initial-idle"


def test_worker_failure_falls_back(media, tmp_path) -> None:
    staging_root, _ = media
    fake = FakeRenderer(returning_source, fail=WorkerTimeout("job exceeded 1s; worker terminated"))
    built = idle.build_initial_idle_from_anchor(
        TOOLS, write_anchor(tmp_path / "u.png"), staging_dir=staging_root / "s", renderer=renderer(fake, tmp_path / "r")
    )
    assert built.source == idle.SOURCE_FALLBACK
    assert "WorkerTimeout" in built.diagnostics[0]["problems"][0]


# --- fallback ---------------------------------------------------------------------------


def test_fallback_loop_returns_to_the_anchor_without_a_duplicate_seam_frame(media, tmp_path) -> None:
    staging_root, _ = media
    anchor = textured_anchor()
    built = idle.build_initial_idle_from_anchor(TOOLS, write_anchor(tmp_path / "u.png"), staging_dir=staging_root / "s")
    assert built.source == idle.SOURCE_FALLBACK
    assert built.diagnostics[0]["problems"] == ["no GPU idle renderer available"]
    n = recipe.FALLBACK_LOOP_FRAMES
    source = [np.frombuffer(b, np.uint8).reshape(H, W, 3) for b in idle.micromotion_frames(Image.fromarray(anchor), n, 0.02)]
    assert len(source) == n and np.array_equal(source[0], anchor)  # begins at the exact anchor
    for k in range(1, n // 2):  # reversible: the way out equals the way back
        assert np.abs(source[k].astype(int) - source[n - k].astype(int)).max() <= 1
    frames = decoded(built.idle_path)
    assert len(frames) == n  # source frame n (= frame 0) is never encoded
    assert idle.loop_problems(built.metrics, n) == []
    assert built.metrics.max_anchor_mad > 1.0  # it visibly moves


def test_no_validated_loop_raises_and_stages_nothing(media, tmp_path, monkeypatch) -> None:
    staging_root, _ = media
    scene = staging_root / "s"
    monkeypatch.setattr(recipe, "IDLE_MOTION_FLOOR", 1000.0)  # nothing can move enough
    with pytest.raises(idle.IdleBuildError, match="keep the labeled still") as info:
        idle.build_initial_idle_from_anchor(
            TOOLS, write_anchor(tmp_path / "u.png"), staging_dir=scene,
            renderer=renderer(FakeRenderer(returning_source), scene / "idle-render"),
        )  # fmt: skip
    assert [d["source"] for d in info.value.diagnostics] == ["ltx", "fallback_micromotion"]
    assert all(not d["accepted"] for d in info.value.diagnostics)
    assert sorted(p.name for p in scene.iterdir()) == ["anchor.png"]  # no idle, no partial, no manifest


# --- action + idle ----------------------------------------------------------------------


def test_action_idle_references_the_action_anchor_and_publishes_as_a_bundle(media, tmp_path) -> None:
    staging_root, published = media
    job = staging_root / "job_0002"
    anchor = stage_action(job)
    fake = FakeRenderer(returning_source)
    built = idle.build_idle(TOOLS, job, anchor, renderer=renderer(fake, job / "idle-render"))
    assert built.source == idle.SOURCE_LTX
    assert fake.requests[0].conditioning[0].path == os.path.realpath(anchor)
    manifest = built.manifest
    assert manifest["kind"] == "action-idle" and set(manifest["files"]) == {"idle.mp4"}
    action = read_part_manifest(job, "action")
    assert manifest["anchor"] == action["anchor"]
    data = read_published_bundle(publish_bundle(job, published, "scene_0002").path)
    assert data["kind"] == "action+idle"
    assert set(data["files"]) == {"action.mp4", "anchor.png", "idle.mp4"}
    assert data["files"]["anchor.png"]["part"] == "action"


def test_build_idle_refuses_a_foreign_anchor_and_a_second_idle(media, tmp_path) -> None:
    staging_root, _ = media
    job = staging_root / "job_0003"
    anchor = stage_action(job)
    other = write_anchor(tmp_path / "other.png")
    with pytest.raises(BundleError, match="not the action's staged anchor"):
        idle.build_idle(TOOLS, job, other)
    with pytest.raises(BundleError, match="no packaged action"):
        idle.build_idle(TOOLS, tmp_path, other)
    idle.build_idle(TOOLS, job, anchor)
    with pytest.raises(BundleError, match="already holds an idle part"):
        idle.build_idle(TOOLS, job, anchor)


def test_tail_dissolve_returns_the_sequence_to_frame_zero() -> None:
    rng = np.random.default_rng(5)
    source = rng.integers(0, 256, size=(49, 4, 4, 3), dtype=np.uint8)
    loop = idle.ltx_loop_frames(source, 8)
    assert len(loop) == 48  # the terminal source frame is never presented
    assert np.array_equal(loop[:39], source[:39])  # untouched until the tail
    for j in range(1, 9):
        w = j / 9
        expected = np.rint((1 - w) * source[39 + j].astype(float) + w * source[0].astype(float))
        assert np.array_equal(loop[39 + j], expected.astype(np.uint8))
    assert np.array_equal(idle.ltx_loop_frames(source, 0), source[:48])


# --- metrics (pure numpy) -----------------------------------------------------------------

EXACT = {"source_start_psnr_db": math.inf, "source_end_psnr_db": math.inf, "source_end_mad": 0.0}


def test_metrics_reject_static_and_flag_a_seam_pop() -> None:
    anchor = textured_anchor()
    static = np.stack([anchor] * 48)
    m = idle.LoopMetrics(**idle.measure_frames(static, anchor), **EXACT, audio_peak_dbfs=-math.inf)
    assert m.first_psnr_db == math.inf and m.first_ssim == pytest.approx(1.0)
    assert m.step_mad_mean == 0.0 and m.motion_amplitude == pytest.approx(0.0, abs=1e-9)
    assert any("static clip" in p for p in idle.loop_problems(m, 48))
    assert any("expected 49" in p for p in idle.loop_problems(m, 49))

    # Smooth calm motion, then a jump back to the anchor at the seam: a visible pop.
    drift = np.stack([np.roll(anchor, k // 4, axis=1) for k in range(48)])
    m = idle.LoopMetrics(**idle.measure_frames(drift, anchor), **EXACT, audio_peak_dbfs=-math.inf)
    problems = idle.loop_problems(m, 48)
    assert any("visible seam" in p for p in problems) and any("last presented frame" in p for p in problems)

    loud = idle.LoopMetrics(**idle.measure_frames(static, anchor), **EXACT, audio_peak_dbfs=-6.0)
    assert any("audio" in p for p in idle.loop_problems(loud, 48))

    # Fine-texture shimmer is not motion; a moving block is.
    rng = np.random.default_rng(3)
    shimmer = np.stack([np.clip(anchor.astype(int) + rng.integers(-3, 4, anchor.shape), 0, 255) for _ in range(48)])
    assert idle.measure_frames(shimmer.astype(np.uint8), anchor)["motion_amplitude"] < recipe.IDLE_MOTION_FLOOR
    moving = np.stack([anchor.copy() for _ in range(48)])
    for k in range(48):
        x = 200 + round(30 * math.sin(2 * math.pi * k / 48))
        moving[k, 100:220, x : x + 80] = 230
    assert idle.measure_frames(moving, anchor)["motion_amplitude"] > recipe.IDLE_MOTION_FLOOR

    # A render whose terminal frame is much further from the anchor than its frame 0.
    off = idle.LoopMetrics(**idle.measure_frames(static, anchor), source_start_psnr_db=33.0, source_end_psnr_db=29.0,
                           source_end_mad=5.0, audio_peak_dbfs=-math.inf)  # fmt: skip
    assert any("does not return to the anchor" in p for p in idle.loop_problems(off, 48))


# --- scene sizes (post-S13 D-ui) -------------------------------------------------------------


def test_an_idle_renders_and_validates_at_its_scene_size(media, tmp_path) -> None:
    """A 768x448 scene: the LTX idle request carries the scene's size and the job's idle prompt, and the
    loop (here the fallback, after a worker failure) is encoded and validated at that size."""
    from i_am_the_director_now.media import anchors

    staging_root, _ = media
    upload = anchors.normalize_upload(IMAGES / "person_beside_table.jpg", tmp_path / "u.png", width=768, height=448)
    fake = FakeRenderer(returning_source, fail=WorkerTimeout("simulated"))
    out = tmp_path / "r"
    sized = idle.IdleRenderer(render=fake, model_bundle_id=BUNDLE, output_dir=out, prompt="The people breathe calmly.",
                              width=768, height=448)  # fmt: skip
    built = idle.build_initial_idle_from_anchor(TOOLS, upload, staging_dir=staging_root / "s768", renderer=sized)
    (request,) = fake.requests
    assert (request.width, request.height, request.frames) == (768, 448, recipe.IDLE_FRAMES)
    assert request.prompt == "The people breathe calmly."
    assert built.source == idle.SOURCE_FALLBACK
    info = probe(TOOLS, built.idle_path)
    assert (info.video.width, info.video.height) == (768, 448)
    assert built.manifest["metrics"]["output_bytes"] > 0
    # An anchor of another size than the scene's is refused (the bundle contract: one size per scene).
    with pytest.raises(anchors.AnchorError):
        idle.build_initial_idle_from_anchor(TOOLS, write_anchor(tmp_path / "small.png"), staging_dir=staging_root / "x",
                                            size=(768, 448))  # fmt: skip
    with pytest.raises(BundleError):
        idle.build_initial_idle_from_anchor(TOOLS, upload.path, staging_dir=staging_root / "y", renderer=sized,
                                            size=(1024, 576))  # fmt: skip
