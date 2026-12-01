"""S04 FFmpeg contract: package one action, extract its exact last-frame anchor, normalize uploads.

Synthetic A/V is generated at test time with the bootstrap-resolved FFmpeg (lavfi), never
committed: 576x320, 288 frames (a published segment), 24 FPS, stereo 48 kHz sine. Frame ``n``
is a flat grey of luma ``16 + 4 * ((20 * n) mod 49)`` - distinct levels within any 49 frames
and neighbours far apart - so a decoded frame identifies its index near the end and the start. The "upstream-like" source mirrors
``media_io.encode_video``: libx264 High yuv420p, crf 19 veryfast, BT.709 tags, AAC,
moov at the end (no faststart).
"""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.inference import protocol
from i_am_the_director_now.inference.protocol import Complete, RenderRequest
from i_am_the_director_now.media import anchors, package
from i_am_the_director_now.media.anchors import AnchorError, extract_last_frame, normalize_upload
from i_am_the_director_now.media.bundle import BundleIncomplete, publish_bundle, read_part_manifest, read_published_bundle
from i_am_the_director_now.media.ffmpeg import ffmpeg_args, is_faststart, probe, run_tool
from i_am_the_director_now.media.package import MediaValidationError, package_action

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
BUNDLE = "ltx-2.5@0123456789ab"
W, H, FPS, FRAMES = 576, 320, 24, 288  # a published segment at a supported size
LAST = FRAMES - 1
FRAME_BYTES = W * H * 3

_checkout_spec = importlib.util.spec_from_file_location("iatdn_tests_checkout", Path(__file__).parents[1] / "checkout.py")
checkout = importlib.util.module_from_spec(_checkout_spec)
_checkout_spec.loader.exec_module(checkout)
TOOLS = checkout.ffmpeg_tools()  # this checkout's FFmpeg (never PATH); without one the module is skipped, saying why

pytestmark = [
    pytest.mark.skipif(sys.platform != "win32", reason="Windows FFmpeg build and job objects"),
]


def luma(n: int) -> int:
    return 16 + 4 * ((20 * n) % 49)


def full_range_grey(n: int) -> float:
    return (luma(n) - 16) * 255 / 219


def ffmpeg(*args: str, cwd: Path) -> None:
    run_tool(ffmpeg_args(TOOLS, "-y", *args), cwd=cwd)


def make_av(
    path: Path,
    *,
    size: str = f"{W}x{H}",
    frames: int = FRAMES,
    audio: bool = True,
    video_codec: tuple[str, ...] = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"),
    audio_codec: tuple[str, ...] = ("-c:a", "aac", "-b:a", "128k"),
) -> Path:
    counter = f"color=c=gray:s={size}:r={FPS},format=yuv420p,geq=lum=16+4*mod(20*N\\,49):cb=128:cr=128"
    inputs = ["-f", "lavfi", "-i", counter]
    if audio:
        inputs += ["-f", "lavfi", "-t", f"{frames / FPS:.6f}", "-i", "sine=frequency=440:sample_rate=48000"]
    tags = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    out = [*inputs, "-frames:v", str(frames), *video_codec, *tags]
    out += [*audio_codec, "-ac", "2"] if audio else ["-an"]
    ffmpeg(*out, str(path), cwd=path.parent)
    return path


def _ffmpeg_pids() -> set[str]:
    out = subprocess.run(
        ["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, creationflags=0x08000000, check=True
    ).stdout.lower()
    rows = [line for line in out.splitlines() if line.startswith(('"ffmpeg.exe"', '"ffprobe.exe"'))]
    return {row.split(",")[1].strip('"') for row in rows}


BASELINE_FFMPEG_PIDS = _ffmpeg_pids() if sys.platform == "win32" else set()


@pytest.fixture(scope="module")
def sources(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("sources")
    upstream = make_av(root / "upstream.mp4")
    truncated = root / "truncated.mp4"
    truncated.write_bytes(upstream.read_bytes()[: upstream.stat().st_size // 2])
    return {
        "upstream": upstream,
        "non_browser": make_av(
            root / "non_browser.mov",
            video_codec=("-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv444p"),
            audio_codec=("-c:a", "pcm_s16le"),
        ),
        "no_audio": make_av(root / "no_audio.mp4", audio=False),
        "wrong_dims": make_av(root / "wrong_dims.mp4", size="640x352"),
        "wrong_frames": make_av(root / "wrong_frames.mp4", frames=41),
        "truncated": truncated,
    }


def _job(
    tmp_path: Path, source: Path, job_id: str = "job_0001", prefix: protocol.MotionPrefix | None = None,
    frames: int = FRAMES,
) -> tuple[RenderRequest, Complete, Path]:
    """A continuation request/result pair whose worker output is ``source`` (copied into the job dir)."""
    staging_root = tmp_path / "media" / "staging"
    job_dir = staging_root / job_id
    job_dir.mkdir(parents=True)
    worker_file = job_dir / ("render" + source.suffix)
    shutil.copyfile(source, worker_file)
    anchor = tmp_path / "anchor_0000.png"
    if not anchor.exists():
        Image.new("RGB", (W, H), (90, 80, 70)).save(anchor)
    request = RenderRequest.continuation(
        anchor_path=str(anchor), job_id=job_id, revision=7, model_bundle_id=BUNDLE,
        prompt="The person sets two plates on the table.", seed=42, output_dir=str(job_dir), prefix=prefix,
        width=W, height=H,
    )  # fmt: skip
    result = Complete(
        job_id=job_id, revision=7, mode="continuation", model_bundle_id=BUNDLE, media_path=str(worker_file),
        media_format=protocol.MEDIA_FORMAT_MP4, width=W, height=H, stage1_width=W // 2, stage1_height=H // 2,
        fps=FPS, frames=frames, has_audio=True, audio_sample_rate=48000, duration_s=frames / FPS,
        timings={k: 1.0 for k in protocol.TIMING_KEYS}, peak_vram_bytes=1, peak_vram_reserved_bytes=1,
        vram_allocated_after_bytes=0, vram_reserved_after_bytes=0, host_rss_bytes=1, io_read_bytes=0,
        worker_pid=4321, load_count=1, cuda_init_count=1, jobs_completed=1,
    )  # fmt: skip
    return request, result, staging_root


def streamhash(path: Path, stream: str) -> str:
    out = path.with_name(f"{path.stem}.{stream}.hash")
    ffmpeg(
        "-i", str(path), "-map", f"0:{stream}:0", "-c", "copy", "-f", "streamhash", "-hash", "sha256", str(out),
        cwd=path.parent,
    )  # fmt: skip
    text = out.read_text(encoding="ascii").strip()
    out.unlink()
    return text.split("=", 1)[1]


def decode_all_rgb(path: Path) -> bytes:
    """Independent reference: decode EVERY frame in presentation order (no select, no seek)."""
    raw = path.with_name(path.stem + ".all.rgb")
    vf = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int+bilinear,format=rgb24"
    ffmpeg(
        "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough", "-vf", vf, "-f", "rawvideo", str(raw),
        cwd=path.parent,
    )  # fmt: skip
    data = raw.read_bytes()
    raw.unlink()
    return data


def mean(pixels: bytes) -> float:
    return sum(pixels) / len(pixels)


# --- packaging ------------------------------------------------------------------------------


def test_upstream_like_output_is_remuxed_not_reencoded(tmp_path, sources) -> None:
    request, result, staging_root = _job(tmp_path, sources["upstream"])
    source = Path(result.media_path)
    source_hashes = (streamhash(source, "v"), streamhash(source, "a"))
    assert not is_faststart(source)

    packed = package_action(TOOLS, staging_root=staging_root, request=request, result=result)

    assert packed.remuxed
    pk = packed.manifest["packaging"]
    assert (pk["video"], pk["audio"], pk["encode_reasons"]) == ("copy", "copy", [])
    packaged_hashes = (streamhash(packed.action_path, "v"), streamhash(packed.action_path, "a"))
    assert packaged_hashes == source_hashes  # bit-identical H.264 and AAC packets
    assert is_faststart(packed.action_path)
    info = probe(TOOLS, packed.action_path)
    assert (info.video.codec, info.video.pix_fmt, info.video.frames, info.audio.codec) == ("h264", "yuv420p", FRAMES, "aac")
    assert not source.exists()  # the worker file inside the job dir is not part of the bundle
    assert sorted(p.name for p in packed.staging_dir.iterdir()) == ["action.mp4", "action.part.json", "anchor.png"]
    m = packed.manifest["metrics"]
    assert m["encode_ms"] > 0 and m["output_bytes"] == packed.action_path.stat().st_size + packed.anchor.bytes
    print(
        f"\nEVIDENCE remux: video/audio=copy/copy, packet sha256 "
        f"v={packaged_hashes[0][:16]} a={packaged_hashes[1][:16]} "
        f"identical to source; faststart False->{is_faststart(packed.action_path)}; "
        f"encode_ms={m['encode_ms']:.0f} package_ms={m['package_ms']:.0f}"
    )


def test_a_motion_prefix_action_is_packaged_at_its_output_length(tmp_path, sources) -> None:
    # Post-S13 E: the worker dropped the 24 prefix frames and the anchor, so the media holds 313 - 25 frames.
    tail = shutil.copyfile(sources["upstream"], tmp_path / "previous_action.mp4")
    prefix = protocol.MotionPrefix(str(tail), 263, 24, 1.0)
    request, result, staging_root = _job(tmp_path, sources["upstream"], prefix=prefix)
    packed = package_action(TOOLS, staging_root=staging_root, request=request, result=result)
    assert probe(TOOLS, packed.action_path).video.frames == FRAMES
    prov = packed.manifest["provenance"]
    assert prov["profile"]["frames"] == 313 and prov["output_frames"] == FRAMES
    assert prov["prefix"] == {**prefix.to_json(), "dropped_frames": 25, "sha256": anchors.sha256_file(tail)}
    assert prov["conditioning"][0]["frame_idx"] == 0  # the anchor: recovery's conditioning identity, unchanged
    # A worker that did not drop the prefix frames is rejected, not repaired.
    long_render = make_av(tmp_path / "long.mp4", frames=313)
    request, result, staging_root = _job(tmp_path, long_render, job_id="job_0002", prefix=prefix, frames=313)
    with pytest.raises(MediaValidationError, match="does not belong to this request"):
        package_action(TOOLS, staging_root=staging_root, request=request, result=result)


def test_non_browser_source_is_encoded_exactly_once(tmp_path, sources) -> None:
    request, result, staging_root = _job(tmp_path, sources["non_browser"])
    src = probe(TOOLS, Path(result.media_path))
    assert (src.video.pix_fmt, src.audio.codec) == ("yuv444p", "pcm_s16le")
    packed = package_action(TOOLS, staging_root=staging_root, request=request, result=result)
    pk = packed.manifest["packaging"]
    assert not packed.remuxed and (pk["video"], pk["audio"]) == ("libx264", "aac")
    assert any("yuv444p" in r for r in pk["encode_reasons"]) and any("pcm_s16le" in r for r in pk["encode_reasons"])
    info = probe(TOOLS, packed.action_path)
    v = info.video
    assert (v.codec, v.profile, v.pix_fmt, v.color_space) == ("h264", "High", "yuv420p", "bt709")
    assert (info.video.frames, info.audio.codec) == (FRAMES, "aac")
    assert is_faststart(packed.action_path)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("no_audio", "no audio stream"),
        ("wrong_dims", "expected 576x320"),
        ("wrong_frames", "expected 288"),
        ("truncated", "not readable media"),
    ],
)
def test_invalid_worker_media_is_rejected_and_nothing_is_staged(tmp_path, sources, name, message) -> None:
    request, result, staging_root = _job(tmp_path, sources[name])
    with pytest.raises(MediaValidationError, match=message):
        package_action(TOOLS, staging_root=staging_root, request=request, result=result)
    job_dir = staging_root / request.job_id
    assert [p.name for p in job_dir.iterdir()] == [Path(result.media_path).name]  # only the worker file, kept


def test_mismatched_or_fake_worker_results_are_refused(tmp_path, sources) -> None:
    request, result, staging_root = _job(tmp_path, sources["upstream"])
    from dataclasses import replace

    with pytest.raises(MediaValidationError, match="revision"):
        package_action(TOOLS, staging_root=staging_root, request=request, result=replace(result, revision=8))
    with pytest.raises(MediaValidationError, match="fake/json"):
        package_action(
            TOOLS,
            staging_root=staging_root,
            request=request,
            result=replace(result, media_format=protocol.MEDIA_FORMAT_FAKE),
        )


def test_crash_while_extracting_the_anchor_leaves_no_part(tmp_path, sources, monkeypatch) -> None:
    request, result, staging_root = _job(tmp_path, sources["upstream"])

    def crash(*_a, **_k):
        raise KeyboardInterrupt  # stands in for an abrupt stop mid-package

    monkeypatch.setattr(anchors, "extract_last_frame", crash)
    with pytest.raises(KeyboardInterrupt):
        package_action(TOOLS, staging_root=staging_root, request=request, result=result)
    job_dir = staging_root / request.job_id
    assert [p.name for p in job_dir.iterdir()] == ["render.mp4"]
    with pytest.raises(BundleIncomplete):
        publish_bundle(job_dir, tmp_path / "media" / "published", "scene_0001")
    assert not (tmp_path / "media" / "published" / "scene_0001").exists()


# --- anchor -----------------------------------------------------------------------------------


def test_anchor_is_the_exact_last_presentation_frame(tmp_path, sources) -> None:
    request, result, staging_root = _job(tmp_path, sources["upstream"])
    packed = package_action(TOOLS, staging_root=staging_root, request=request, result=result)
    anchor = packed.anchor
    assert (anchor.width, anchor.height, anchor.frame_index, anchor.source) == (W, H, LAST, "action_last_frame")
    with Image.open(anchor.path) as img:
        assert (img.format, img.mode, img.size) == ("PNG", "RGB", (W, H))
        assert not ({"exif", "icc_profile", "dpi"} & set(img.info))
        pixels = img.tobytes()
    assert hashlib.sha256(anchor.path.read_bytes()).hexdigest() == anchor.sha256

    reference = decode_all_rgb(packed.action_path)
    assert len(reference) == FRAMES * FRAME_BYTES  # all frames decoded in presentation order
    assert pixels == reference[-FRAME_BYTES:]  # byte-identical to the last decoded frame
    assert pixels != reference[-2 * FRAME_BYTES : -FRAME_BYTES]
    measured = mean(pixels)
    # The last frame's grey, not its predecessor's (off by one) nor frame 0's (wrap/seek to start).
    assert abs(measured - full_range_grey(LAST)) < 4, (measured, full_range_grey(LAST))
    assert abs(measured - full_range_grey(LAST - 1)) > 40 and abs(measured - full_range_grey(0)) > 20
    print(
        f"\nEVIDENCE last frame: anchor == decoded frame {LAST} of {FRAMES} byte-for-byte; mean {measured:.1f} "
        f"(frame {LAST} expects {full_range_grey(LAST):.1f}, frame {LAST - 1} {full_range_grey(LAST - 1):.1f})"
    )


def test_anchor_is_write_once(tmp_path, sources) -> None:
    dest = tmp_path / "a.png"
    first = extract_last_frame(TOOLS, sources["upstream"], dest)
    assert first.frame_index == LAST
    with pytest.raises(AnchorError, match="written once"):
        extract_last_frame(TOOLS, sources["upstream"], dest)


# --- manifest ---------------------------------------------------------------------------------


def test_manifest_checksums_metrics_and_provenance(tmp_path, sources) -> None:
    from i_am_the_director_now.steering.director import DirectorResult, DirectorSource, DirectorTimings

    request, result, staging_root = _job(tmp_path, sources["upstream"])
    source = DirectorSource(
        image_role="anchor", image_path=request.conditioning[0].path, image_sha256="ab" * 32, anchor_id="anchor_0000",
        anchor_revision=6, epoch=1, context_revision=6, system_prompt_sha256="cd" * 32,
        director_bundle_id="gemma@0314792d",
    )  # fmt: skip
    direction = DirectorResult(
        mode="continuation", original_text="set the table", prompt=request.prompt, enhanced=True, diagnostic=None,
        failure_reason=None, source=source, timings=DirectorTimings(total_ms=1.0), server_pid=99,
    )  # fmt: skip
    packed = package_action(TOOLS, staging_root=staging_root, request=request, result=result, direction=direction)

    on_disk = read_part_manifest(packed.staging_dir, "action")  # verifies seal + every file checksum
    assert on_disk == packed.manifest
    for name in ("action.mp4", "anchor.png"):
        data = (packed.staging_dir / name).read_bytes()
        record = on_disk["files"][name]
        assert (record["bytes"], record["sha256"]) == (len(data), hashlib.sha256(data).hexdigest())
    assert on_disk["publishable"] is False
    assert on_disk["anchor"]["sha256"] == packed.anchor.sha256 and on_disk["anchor"]["frame_index"] == LAST
    media = on_disk["media"]["action"]
    assert media["video"]["frames"] == FRAMES and media["video"]["frame_rate"] == "24/1" and media["faststart"] is True
    assert abs(media["audio"]["duration_s"] - media["video"]["duration_s"]) <= package.AUDIO_SYNC_TOLERANCE_S
    for key in ("encode_ms", "probe_ms", "anchor_ms", "package_ms", "output_bytes"):
        assert on_disk["metrics"][key] > 0

    prov = on_disk["provenance"]
    assert (prov["job_id"], prov["revision"], prov["mode"]) == ("job_0001", 7, "continuation")
    assert prov["model_bundle_id"] == BUNDLE and prov["seed"] == 42
    assert prov["conditioning"] == [
        {
            "path": request.conditioning[0].path, "frame_idx": 0, "binding": "replace", "strength": 1.0,
            "sha256": hashlib.sha256(Path(request.conditioning[0].path).read_bytes()).hexdigest(),
        }
    ]  # fmt: skip
    d = prov["director"]
    assert d["original_text"] == "set the table" and d["resolved_prompt"] == request.prompt
    assert d["system_prompt_sha256"] == "cd" * 32 and d["director_bundle_id"] == "gemma@0314792d"
    assert d["render_prompt_matches"] is True and d["source"]["anchor_id"] == "anchor_0000"
    assert prov["worker"]["worker_pid"] == 4321
    assert "does not establish semantic" in on_disk["notice"]
    print(f"\nEVIDENCE manifest: {json.dumps(on_disk['metrics'])}")


def test_packaged_action_publishes_as_action_plus_anchor(tmp_path, sources) -> None:
    request, result, staging_root = _job(tmp_path, sources["upstream"])
    packed = package_action(TOOLS, staging_root=staging_root, request=request, result=result)
    published_root = tmp_path / "media" / "published"
    published = publish_bundle(packed.staging_dir, published_root, "scene_0007")
    data = read_published_bundle(published.path)
    assert data["kind"] == "action" and data["anchor"]["sha256"] == packed.anchor.sha256
    assert set(data["files"]) == {"action.mp4", "anchor.png"}
    assert not packed.staging_dir.exists()


def test_an_opening_anchor_is_staged_alone(tmp_path) -> None:
    upload = tmp_path / "upload.png"
    Image.new("RGB", (W, H), (10, 20, 30)).save(upload)
    image = package.stage_opening_anchor(tmp_path / "staging", "job_a0", upload, width=W, height=H)
    assert image.sha256 == anchors.sha256_file(upload)
    data = read_published_bundle(publish_bundle(tmp_path / "staging" / "job_a0", tmp_path / "published", "job_a0").path)
    assert data["kind"] == "anchor" and set(data["files"]) == {"anchor.png"}
    Image.new("RGB", (64, 64), (0, 0, 0)).save(upload)
    with pytest.raises(AnchorError):
        package.stage_opening_anchor(tmp_path / "staging", "job_a1", upload, width=W, height=H)


# --- uploads ----------------------------------------------------------------------------------


def test_upload_is_normalized_like_upstream_conditioning(tmp_path) -> None:
    out = normalize_upload(IMAGES / "portrait.jpg", tmp_path / "a0.png", width=W, height=H)
    with Image.open(out.path) as img:
        assert (img.format, img.mode, img.size) == ("PNG", "RGB", (W, H))
        assert not ({"exif", "icc_profile", "dpi"} & set(img.info))
    assert out.sha256 == hashlib.sha256(out.path.read_bytes()).hexdigest() and out.source == "upload"
    anchors.verify_anchor(out.path, out.sha256, W, H)


def test_upload_cover_crop_keeps_the_center_and_never_pads(tmp_path) -> None:
    # 600x600: left third red, middle green, right third blue -> cover 576x576, crop rows 128..448.
    src = Image.new("RGB", (600, 600), (0, 200, 0))
    src.paste((200, 0, 0), (0, 0, 200, 600))
    src.paste((0, 0, 200), (400, 0, 600, 600))
    path = tmp_path / "square.png"
    src.save(path)
    out = normalize_upload(path, tmp_path / "a0.png", width=W, height=H)
    with Image.open(out.path) as img:
        assert img.getpixel((5, 160))[0] > 150 and img.getpixel((288, 160))[1] > 150
        assert img.getpixel((570, 160))[2] > 150
        assert img.getpixel((288, 0)) == img.getpixel((288, 319))  # vertical crop, no padding bars


def test_upload_exif_orientation_is_applied_and_stripped(tmp_path) -> None:
    src = Image.new("RGB", (320, 640), (0, 0, 0))
    src.paste((255, 255, 255), (0, 0, 320, 320))  # top half white (as stored)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW to display
    path = tmp_path / "rotated.jpg"
    src.save(path, exif=exif.tobytes(), quality=95)
    out = normalize_upload(path, tmp_path / "a0.png", width=W, height=H)
    with Image.open(out.path) as img:
        assert "exif" not in img.info
        # Displayed upright the stored top half is on the RIGHT.
        assert img.getpixel((500, 160))[0] > 200 and img.getpixel((76, 160))[0] < 50


def test_upload_guards(tmp_path) -> None:
    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (32, 32)).save(tiny)
    with pytest.raises(AnchorError, match="at least"):
        normalize_upload(tiny, tmp_path / "x.png")
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    with pytest.raises(AnchorError, match="could not be read as a picture"):
        normalize_upload(junk, tmp_path / "y.png")
    good = normalize_upload(IMAGES / "portrait.jpg", tmp_path / "z.png", width=W, height=H)
    with pytest.raises(AnchorError, match="written once"):
        normalize_upload(IMAGES / "portrait.jpg", good.path, width=W, height=H)


@pytest.mark.serial  # a census of every FFmpeg process on the machine: other tests' FFmpeg runs would show
def test_no_ffmpeg_children_survive(sources) -> None:
    assert _ffmpeg_pids() <= BASELINE_FFMPEG_PIDS, "an FFmpeg/ffprobe child outlived its call"
