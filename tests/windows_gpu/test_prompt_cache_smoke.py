"""Real S05.1 check: the resident worker encodes an identical prompt once.

Two ``idle`` renders on ONE resident worker, same literal anchor
(``normalize_upload(person_beside_table.jpg)``), same seed and the recipe idle prompt. The first
encodes the prompt (Gemma disk stream); the second must hit the prompt-encoding cache, read
almost nothing from disk, and decode to the same frames. The effective bundle (overrides
included) is what the worker loads; read volumes are checked against its text encoder file.
Opt-in and gated on the verified bundle:
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_prompt_cache_smoke.py -s
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig, ltx_bundle_probe
from i_am_the_director_now.inference.protocol import RenderRequest
from i_am_the_director_now.media.anchors import normalize_upload
from i_am_the_director_now.media.ffmpeg import FFmpegTools, probe
from i_am_the_director_now.media.idle import decode_rgb_frames
from i_am_the_director_now.models.resolver import BundleUnavailableError, select_bundle
from i_am_the_director_now.settings import load_settings

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU worker")]

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
NO_WINDOW = 0x08000000
GiB = 2**30
SEED = 7

SETTINGS = load_settings()
try:
    LTX = select_bundle(SETTINGS, "ltx")  # the effective (launch) bundle id the worker reports
    SKIP = None
except BundleUnavailableError as exc:
    LTX, SKIP = None, f"LTX bundle not verified ({exc}); run bootstrap -Models after Hugging Face access"


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_second_identical_idle_prompt_skips_the_text_encoder(tmp_path) -> None:
    tools = FFmpegTools.from_settings(SETTINGS)
    media = tmp_path / "media"
    media.mkdir()
    anchor = normalize_upload(IMAGES / "person_beside_table.jpg", media / "anchor.png")
    log_file = tmp_path / "gpu-worker.log"
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(media,), cwd=SETTINGS.local_dir, log_file=log_file),
        bundle_probe=ltx_bundle_probe(SETTINGS),
    )
    pids: list[int] = []
    done = []
    try:
        ready = client.start()
        assert not ready.fake and ready.load_count == 1
        for name in ("idle_1", "idle_2"):
            out = media / name
            out.mkdir()
            request = RenderRequest.idle(
                anchor_path=os.path.realpath(anchor.path), job_id=name, revision=1, model_bundle_id=LTX.bundle_id,
                prompt=recipe.IDLE_PROMPT, seed=SEED, output_dir=os.path.realpath(out),
            )  # fmt: skip
            done.append(client.render(request, timeout_s=3600))
        status = client.status()
        pids = [p for p in (status.pid, status.worker_pid) if p]
        assert status.generation == 1 and status.restarts == 0
    finally:
        client.stop()

    first, second = done
    assert first.worker_pid == second.worker_pid
    # The text encoder file the worker actually streams: the effective bundle's (overrides included).
    text_encoder_bytes = next(f.bytes for f in LTX.identity if f.role.startswith("text_encoders/"))
    for d in done:
        print(
            f"\n{d.job_id}: {d.timings} read {d.io_read_bytes / GiB:.3f} GiB peak VRAM "
            f"{d.peak_vram_bytes / GiB:.2f}/{d.peak_vram_reserved_bytes / GiB:.2f} GiB RSS {d.host_rss_bytes / GiB:.2f} GiB"
        )
    log = log_file.read_text(encoding="utf-8", errors="replace")
    cache_lines = [line for line in log.splitlines() if "prompt encoding cache" in line]
    print("\n" + "\n".join(cache_lines))
    assert [("miss" in line, "hit" in line) for line in cache_lines] == [(True, False), (False, True)]

    # Decoded outputs of the uncached and the cached render.
    a, b = (Path(d.media_path) for d in done)
    sha = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b)]
    fa, fb = (decode_rgb_frames(tools, p, probe(tools, p), timeout_s=120) for p in (a, b))
    assert fa.shape == fb.shape == (49, 320, 576, 3)
    diff = abs(fa.astype(int) - fb.astype(int))
    print(
        f"\nmp4 sha256 {sha[0][:16]} / {sha[1][:16]} bytes {a.stat().st_size} / {b.stat().st_size}; decoded max |diff| "
        f"{int(diff.max())}, mean {float(diff.mean()):.4f}, differing frames {int((diff.reshape(49, -1).max(1) > 0).sum())}"
    )
    # The cached idle skips the Gemma stream: nearly nothing is read from disk.
    assert first.io_read_bytes > 0.9 * text_encoder_bytes, first.io_read_bytes
    assert second.io_read_bytes < 0.01 * text_encoder_bytes, second.io_read_bytes
    assert second.timings["conditioning_ms"] < first.timings["conditioning_ms"]
    assert int(diff.max()) == 0, "cached prompt encoding changed the decoded frames"

    for pid in pids:
        listing = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
            capture_output=True, text=True, creationflags=NO_WINDOW, check=True,
        ).stdout  # fmt: skip
        assert f'"{pid}"' not in listing, "GPU worker survived shutdown"
