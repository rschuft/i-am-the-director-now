"""Real S06 vertical paths through the scene runtime: one resident CPU director, one resident LTX worker.

(a) Seeded opening: ``portrait.jpg`` + "he smiles and slowly turns his head toward the window"
    -> director (opening mode, the normalized upload) -> opening render (upload replaces frame 0)
    -> package -> A0 = canonical last frame -> A0 idle -> publish (action+idle).
(b) A new upload, ``person_beside_table.jpg`` alone, supersedes (a): literal A0 -> A0 idle ->
    publish (initial-idle); then "set the table" -> director (continuation mode, the published A0
    and the scene context) -> action render from A0 -> package -> idle -> publish -> next anchor.

Everything runs through ``SceneRuntime`` and the pure coordinator; nothing here chooses a
prompt. Media go to a scratch media root under the test's temp directory. Opt-in and gated on
the verified LTX bundle. Actions are 241 frames (about 10 s, Owner requirement R1); idles 49:
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_scene_vertical.py -s
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from i_am_the_director_now.domain.runtime import start_scene_runtime
from i_am_the_director_now.domain.types import DirectionMode, Phase
from i_am_the_director_now.inference.client import WorkerConfig
from i_am_the_director_now.media.anchors import normalize_upload, sha256_file
from i_am_the_director_now.media.bundle import read_part_manifest, read_published_bundle
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media.ffmpeg import FFmpegTools, ffmpeg_args, probe, run_tool
from i_am_the_director_now.models.resolver import BundleUnavailableError, resolve_bundle, select_bundle
from i_am_the_director_now.settings import load_settings

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU worker")]

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
NO_WINDOW = 0x08000000
SEED_PROMPT = "he smiles and slowly turns his head toward the window"
INSTRUCTION = "set the table"
CEILING_S = 1800.0  # a hang bound per revision, not an expected duration

SETTINGS = load_settings()
try:
    LTX = select_bundle(SETTINGS, "ltx")  # the effective (launch) bundle id the worker reports
    resolve_bundle(SETTINGS, "director")
    SKIP = None
except BundleUnavailableError as exc:
    LTX, SKIP = None, f"model bundle not verified ({exc}); run bootstrap -Models"


def _assert_not_on_gpu(pid: int) -> None:
    smi = shutil.which("nvidia-smi")
    if smi:
        apps = subprocess.run(
            [smi, "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, creationflags=NO_WINDOW, check=False,
        ).stdout.split()  # fmt: skip
        assert str(pid) not in apps, "the CPU director must never hold a CUDA context"


def _review(tools: FFmpegTools, bundle: Path, out: Path) -> None:
    out.mkdir(parents=True)
    shutil.copyfile(bundle / "anchor.png", out / "anchor.png")
    for name, frames in (("action", (0, 60, 120, 180, 240)), ("idle", (0, 24, 47))):
        video = bundle / f"{name}.mp4"
        if not video.exists():
            continue
        for n in frames:
            run_tool(
                ffmpeg_args(tools, "-y", "-i", str(video), "-vf", f"select=eq(n\\,{n})", "-fps_mode", "passthrough",
                            "-frames:v", "1", str(out / f"{name}_f{n:03d}.png")),
                cwd=out,
            )  # fmt: skip


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_seeded_opening_then_literal_continuation_through_the_runtime(tmp_path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    worker_cfg = WorkerConfig(allow_roots=(media,), cwd=SETTINGS.local_dir, log_file=tmp_path / "gpu-worker.log")
    started = time.perf_counter()
    runtime = start_scene_runtime(SETTINGS, media_root=media, worker_config=worker_cfg)
    director_start_s = time.perf_counter() - started
    client, service = runtime.renderer, runtime.director.service
    pids: list[int] = []
    try:
        started = time.perf_counter()
        ready = client.start()
        worker_start_s = time.perf_counter() - started
        assert not ready.fake and ready.model_bundle_id == LTX.bundle_id
        director_pid = service.server.pid

        r0 = runtime.submit_seed(IMAGES / "portrait.jpg", SEED_PROMPT)
        rec0 = runtime.wait_for_revision(r0, CEILING_S)
        assert rec0.status is Phase.PUBLISHED, rec0.error
        r1 = runtime.submit_seed(IMAGES / "person_beside_table.jpg")
        rec1 = runtime.wait_for_revision(r1, CEILING_S)
        assert rec1.status is Phase.PUBLISHED, rec1.error
        r2 = runtime.submit_instruction(INSTRUCTION)
        rec2 = runtime.wait_for_revision(r2, CEILING_S)
        assert rec2.status is Phase.PUBLISHED, rec2.error

        status = client.status()
        pids = [p for p in (status.pid, status.worker_pid, director_pid) if p]
        _assert_not_on_gpu(director_pid)
        assert status.generation == 1 and status.restarts == 0 and status.jobs_completed == 5
        snap = runtime.snapshot()
        events = runtime.events_after(0)
    finally:
        runtime.close()

    published = media / "published"
    bundles = {rec.revision: read_published_bundle(published / rec.result.bundle_id) for rec in (rec0, rec1, rec2)}
    assert [bundles[r]["kind"] for r in (r0, r1, r2)] == ["action+idle", "initial-idle", "action+idle"]

    # (a) Seeded opening: A0 is the opening's canonical last frame, never the upload.
    scratch = tmp_path / "check"
    scratch.mkdir()
    upload0 = normalize_upload(IMAGES / "portrait.jpg", scratch / "portrait.png")
    assert rec0.boundary_anchor_sha256 == upload0.sha256 and rec0.boundary_anchor_id is None
    a0_seeded = bundles[r0]["anchor"]["sha256"]
    assert a0_seeded == rec0.result.next_anchor_sha256 != upload0.sha256
    action0 = read_part_manifest(published / rec0.result.bundle_id, "action")
    assert action0["anchor"]["frame_index"] == recipe.ACTION_FRAMES - 1 == 240
    assert action0["provenance"]["mode"] == "seeded_opening"
    assert action0["provenance"]["conditioning"][0]["sha256"] == upload0.sha256
    assert action0["provenance"]["director"]["original_text"] == SEED_PROMPT
    assert rec0.direction_mode is DirectionMode.IMAGE_GROUNDED, rec0.director_failure

    # (b) Literal A0 = the normalized upload; the continuation conditions on that published anchor.
    upload1 = normalize_upload(IMAGES / "person_beside_table.jpg", scratch / "table.png")
    a0_literal = bundles[r1]["anchor"]["sha256"]
    assert a0_literal == upload1.sha256 == rec1.result.next_anchor_sha256
    assert sha256_file(published / rec1.result.bundle_id / "anchor.png") == a0_literal
    action2 = read_part_manifest(published / rec2.result.bundle_id, "action")
    cond = action2["provenance"]["conditioning"][0]
    director2 = action2["provenance"]["director"]
    assert rec2.boundary_anchor_sha256 == cond["sha256"] == a0_literal
    assert director2["source"]["image_sha256"] == a0_literal
    assert director2["source"]["anchor_id"] == rec1.result.next_anchor_id == rec2.boundary_anchor_id
    assert director2["original_text"] == INSTRUCTION and director2["render_prompt_matches"]
    assert rec2.direction_mode is DirectionMode.IMAGE_GROUNDED, rec2.director_failure
    assert rec2.result.next_anchor_sha256 not in (a0_literal, None)
    assert snap.head_anchor.sha256 == rec2.result.next_anchor_sha256 and snap.epoch == 2
    assert snap.context.recent_beats[-1].requested == INSTRUCTION
    assert [e.seq for e in events] == list(range(1, len(events) + 1))

    tools = FFmpegTools.from_settings(SETTINGS)
    for rec in (rec0, rec2):  # each action is about 10 s with aligned audio
        info = probe(tools, published / rec.result.bundle_id / "action.mp4")
        assert info.video is not None and info.audio is not None and info.video.frames == recipe.ACTION_FRAMES
        assert abs(info.video.duration_s - 241 / 24) < 0.05 and abs(info.video.duration_s - info.audio.duration_s) < 0.15
    assert read_part_manifest(published / rec2.result.bundle_id, "action")["anchor"]["frame_index"] == 240
    review = tmp_path / "review"
    for name, rec in (("a_seeded_opening", rec0), ("b0_literal_a0", rec1), ("b1_set_the_table", rec2)):
        _review(tools, published / rec.result.bundle_id, review / name)

    summary = {
        "director_start_s": round(director_start_s, 1),
        "worker_start_s": round(worker_start_s, 1),
        "worker_load_ms": ready.load_ms,
        "revisions": {},
    }
    for name, rec in (("a_seeded_opening", rec0), ("b0_literal_a0", rec1), ("b1_set_the_table", rec2)):
        parts = {p: read_part_manifest(published / rec.result.bundle_id, p) for p in ("action", "idle")}
        ltx_idle = parts["idle"]["diagnostics"][0]  # the LTX attempt, accepted or not
        summary["revisions"][name] = {
            "record": rec.to_json(),
            "worker_action_timings": parts["action"]["provenance"]["worker"]["timings"] if parts["action"] else None,
            "idle_source": parts["idle"]["idle_source"],
            "idle_ltx_attempt": {"accepted": ltx_idle["accepted"], "problems": ltx_idle["problems"],
                                 "worker_timings": ((ltx_idle["provenance"] or {}).get("worker") or {}).get("timings")},
            "idle_metrics": parts["idle"]["metrics"],
            "anchor_sha256": bundles[rec.revision]["anchor"]["sha256"],
        }  # fmt: skip
    summary["event_kinds"] = [f"{e.seq}:{e.kind}:{e.revision}:{e.data.get('phase', '')}" for e in events]
    (tmp_path / "s06-vertical.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "event_kinds"}, indent=2))
    print(f"\nreview frames: {review}\nsummary: {tmp_path / 's06-vertical.json'}")

    for pid in pids:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
            capture_output=True, text=True, creationflags=NO_WINDOW, check=True,
        ).stdout  # fmt: skip
        assert f'"{pid}"' not in out, f"process {pid} survived shutdown"
