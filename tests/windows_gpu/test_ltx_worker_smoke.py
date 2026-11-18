"""Real resident LTX worker smoke (S03 part B): one bootstrap + one continuation on one CUDA context.

The same two real renders are then packaged by S04 (media.package): browser MP4 (remux of
upstream's H.264/AAC), exact last-frame anchor and a part manifest that must retain the
Gemma direction and image-conditioning provenance. No extra GPU render is spent on S04.

Opt-in and gated on the verified LTX bundle (``bootstrap.ps1 -Models`` after Hugging Face
access). Run explicitly:
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_ltx_worker_smoke.py -s

Prompts come from the real CPU director (llama.cpp, CPU only), never hardcoded scene text.
Bootstrap identity transfer from the reference image is best-effort by design: this test
checks the render contract, not likeness.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig, ltx_bundle_probe
from i_am_the_director_now.inference.protocol import RenderRequest
from i_am_the_director_now.media.anchors import sha256_file, verify_anchor
from i_am_the_director_now.media.bundle import read_part_manifest
from i_am_the_director_now.media.ffmpeg import FFmpegTools
from i_am_the_director_now.media.package import package_action
from i_am_the_director_now.models.manifest import read_bundle_manifest
from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle
from i_am_the_director_now.settings import load_settings

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU worker")]

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
NO_WINDOW = 0x08000000
SEED_PROMPT = "use the subject from this image but place them on a space station"
INSTRUCTION = "set the table"
GiB = 2**30

SETTINGS = load_settings()
try:
    LTX = resolve_bundle(SETTINGS, "ltx")
    SKIP = None
except BundleUnavailableError as exc:
    LTX, SKIP = None, f"LTX bundle not verified ({exc}); run bootstrap -Models after Hugging Face access"


def _ffprobe(path: Path) -> dict:
    tools = json.loads((SETTINGS.config_dir / "ffmpeg.json").read_text(encoding="utf-8"))
    out = subprocess.run(
        [tools["ffprobe"], "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, creationflags=NO_WINDOW,
    ).stdout  # fmt: skip
    return json.loads(out)


def _director_prompts(media: Path):
    from i_am_the_director_now.steering.director import AnchorRef, start_director_service
    from i_am_the_director_now.steering.scene_context import SceneContext

    service = start_director_service(SETTINGS)
    try:
        sha = service.prompts.current().sha256
        boot = service.director.resolve_bootstrap(media / "reference.jpg", SEED_PROMPT, sha)
        cont = service.director.resolve_direction(
            AnchorRef("anchor_0000", media / "anchor_0000.jpg", 0), INSTRUCTION, SceneContext(), sha
        )
        assert boot.enhanced and cont.enhanced, (boot.failure_reason, cont.failure_reason)
        pid = service.server.pid
        _assert_not_on_gpu(pid)
        return boot, cont, pid
    finally:
        service.close()


def _assert_not_on_gpu(pid: int) -> None:
    smi = shutil.which("nvidia-smi")
    if smi:
        apps = subprocess.run(
            [smi, "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, creationflags=NO_WINDOW, check=False,
        ).stdout.split()  # fmt: skip
        assert str(pid) not in apps, "the CPU director must never hold a CUDA context"


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_bootstrap_then_continuation_on_one_resident_worker(tmp_path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    shutil.copy(IMAGES / "portrait.jpg", media / "reference.jpg")
    shutil.copy(IMAGES / "person_beside_table.jpg", media / "anchor_0000.jpg")
    boot_dir, cont_dir, director_pid = _director_prompts(media)

    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(media,), cwd=SETTINGS.local_dir, log_file=tmp_path / "gpu-worker.log"),
        bundle_probe=ltx_bundle_probe(SETTINGS),
    )
    pids: list[int] = []
    try:
        ready = client.start()
        assert not ready.fake and ready.model_bundle_id == LTX.bundle_id
        assert ready.load_count == 1 and ready.cuda_init_count == 1 and ready.device is not None

        def job(name: str, mode: str, prompt: str, image: str, seed: int):
            out = media / "staging" / name
            out.mkdir(parents=True)
            common = dict(job_id=name, revision=seed, model_bundle_id=LTX.bundle_id, prompt=prompt, seed=seed,
                          output_dir=os.path.realpath(out))  # fmt: skip
            path = os.path.realpath(media / image)
            request = (
                RenderRequest.reference_bootstrap(reference_path=path, **common)
                if mode == "reference_bootstrap"
                else RenderRequest.continuation(anchor_path=path, **common)
            )
            return request, client.render(request, timeout_s=3600)

        boot_req, boot = job("job_boot", "reference_bootstrap", boot_dir.prompt, "reference.jpg", 1)
        cont_req, cont = job("job_cont", "continuation", cont_dir.prompt, "anchor_0000.jpg", 2)
        status = client.status()
        pids = [p for p in (status.pid, status.worker_pid) if p]
        _assert_not_on_gpu(director_pid)

        # Same process, same CUDA context, one pipeline build, no restart.
        assert boot.worker_pid == cont.worker_pid == ready.worker_pid
        assert status.generation == 1 and status.restarts == 0
        assert (boot.load_count, cont.load_count, cont.cuda_init_count) == (1, 1, 1)
        # No checkpoint reread on the second job except the Gemma text encoder, which the recipe
        # disk-streams per job (recipe.RETENTION: everything pinned does not fit in 61.6 GiB RAM).
        files = read_bundle_manifest(SETTINGS.bundle_manifest_file)["ltx"]["files"]
        bundle_bytes = sum(f["bytes"] for f in files)
        text_encoder_bytes = next(f["bytes"] for f in files if f["path"].startswith("text_encoders/"))
        assert boot.io_read_bytes > bundle_bytes - text_encoder_bytes, (boot.io_read_bytes, bundle_bytes)
        assert cont.io_read_bytes < text_encoder_bytes + 0.02 * bundle_bytes, (
            boot.io_read_bytes, cont.io_read_bytes, text_encoder_bytes, bundle_bytes,
        )  # fmt: skip
        # VRAM does not grow from one job to the next.
        assert cont.vram_allocated_after_bytes <= boot.vram_allocated_after_bytes + GiB // 4
        assert cont.vram_reserved_after_bytes <= boot.vram_reserved_after_bytes + GiB
        for done in (boot, cont):
            assert (done.width, done.height, done.stage1_width, done.stage1_height) == (576, 320, 288, 160)
            assert done.has_audio and done.audio_sample_rate > 0
            probe = _ffprobe(Path(done.media_path))
            video = next(s for s in probe["streams"] if s["codec_type"] == "video")
            audio = next(s for s in probe["streams"] if s["codec_type"] == "audio")
            assert (video["codec_name"], video["width"], video["height"]) == ("h264", 576, 320)
            assert int(video["nb_read_frames"]) == 49 and video["avg_frame_rate"] == "24/1"
            assert audio["codec_name"] == "aac"
            assert abs(float(video["duration"]) - float(audio["duration"])) < 0.15
            print(
                f"\n{done.mode}: total {done.timings['total_ms']:.0f} ms {done.timings} "
                f"peak VRAM {done.peak_vram_bytes / GiB:.2f} GiB (reserved {done.peak_vram_reserved_bytes / GiB:.2f}) "
                f"after {done.vram_allocated_after_bytes / GiB:.2f} GiB, RSS {done.host_rss_bytes / GiB:.2f} GiB, "
                f"read {done.io_read_bytes / GiB:.2f} GiB, media {done.media_path}"
            )
        print("bootstrap identity transfer is best-effort; inspect the bootstrap media manually")
        _package_real_actions(media, ((boot_req, boot, boot_dir), (cont_req, cont, cont_dir)))
    finally:
        client.stop()
    for pid in pids:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
            capture_output=True, text=True, creationflags=NO_WINDOW, check=True,
        ).stdout  # fmt: skip
        assert f'"{pid}"' not in out, "GPU worker survived shutdown"


def _package_real_actions(media: Path, jobs) -> None:
    """S04 deferred acceptance: package the real renders; provenance survives into the manifest."""
    tools = FFmpegTools.from_settings(SETTINGS)
    for request, done, direction in jobs:
        staging = media / "staging"
        packed = package_action(tools, staging_root=staging, request=request, result=done, direction=direction)
        manifest = read_part_manifest(packed.staging_dir, "action")  # seal + file checksums verify
        assert manifest == packed.manifest and manifest["publishable"] is False
        verify_anchor(packed.anchor.path, packed.anchor.sha256, 576, 320)
        assert packed.anchor.frame_index == 48
        prov = manifest["provenance"]
        assert (prov["mode"], prov["revision"]) == (request.mode, request.revision)
        assert prov["model_bundle_id"] == LTX.bundle_id
        assert prov["prompt"] == request.prompt == direction.prompt
        (cond,) = prov["conditioning"]
        assert cond["path"] == request.conditioning[0].path and cond["sha256"] == sha256_file(Path(cond["path"]))
        assert (cond["binding"], cond["frame_idx"]) == (request.conditioning[0].binding, 0)
        d = prov["director"]
        assert d["original_text"] == direction.original_text and d["render_prompt_matches"]
        assert d["system_prompt_sha256"] == direction.source.system_prompt_sha256
        assert d["director_bundle_id"] == direction.source.director_bundle_id
        # Upstream encode_video already writes browser H.264/AAC: S04 must only remux it.
        assert packed.remuxed, manifest["packaging"]
        print(
            f"\nS04 {request.mode}: remuxed={packed.remuxed} metrics={manifest['metrics']} "
            f"anchor={packed.anchor.sha256[:16]} conditioning={cond['binding']}@{cond['strength']} "
            f"original_text={d['original_text']!r}"
        )
