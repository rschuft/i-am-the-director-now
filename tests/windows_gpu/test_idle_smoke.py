"""Real S05 idle smoke: LTX idle loops on the resident GPU worker for the three anchor kinds.

(a) literal anchor: A0 = ``normalize_upload(person_beside_table.jpg)``;
(b) action-derived: the S03e real continuation action (re-staged from
    ``.local/evidence/s03e/continuation_action.mp4``, no new action render), A1 = its exact
    last frame;
(c) seeded opening: A0 = the exact last frame of the S03e real seeded-opening render.

Each idle is one ``idle`` render (anchor replace@0 + guide@48, recipe idle prompt) on ONE
resident worker, then loop construction and decoded validation; a loop that fails falls back
to the marked micro-motion loop. (a) and (c) publish as idle-only A0 bundles, (b) as an
action+idle bundle, into a scratch published root. No director is needed (the idle prompt
is fixed). Opt-in and gated on the verified LTX bundle and the S03e evidence:
    .venv\\Scripts\\python.exe -I -m pytest -m windows_gpu tests/windows_gpu/test_idle_smoke.py -s
"""

import functools
import json
import subprocess
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig, ltx_bundle_probe
from i_am_the_director_now.inference.protocol import RenderRequest
from i_am_the_director_now.media import idle
from i_am_the_director_now.media.anchors import extract_last_frame, normalize_upload, sha256_file
from i_am_the_director_now.media.bundle import (
    publish_bundle,
    read_part_manifest,
    read_published_bundle,
    stage_file_record,
    write_part_manifest,
)
from i_am_the_director_now.media.ffmpeg import FFmpegTools, ffmpeg_args, probe, run_tool
from i_am_the_director_now.media.package import ACTION_FILE, ANCHOR_FILE, MediaSpec, validate_browser_mp4
from i_am_the_director_now.models.resolver import BundleUnavailableError, select_bundle
from i_am_the_director_now.settings import load_settings

pytestmark = [pytest.mark.windows_gpu, pytest.mark.skipif(sys.platform != "win32", reason="Windows GPU worker")]

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
S03E = REPO / ".local" / "evidence" / "s03e"
NO_WINDOW = 0x08000000

SETTINGS = load_settings()
try:
    LTX = select_bundle(SETTINGS, "ltx")  # the effective (launch) bundle id the worker reports
    SKIP = None
except BundleUnavailableError as exc:
    LTX, SKIP = None, f"LTX bundle not verified ({exc}); run bootstrap -Models after Hugging Face access"
if SKIP is None and not (S03E / "continuation_action.mp4").is_file():
    SKIP = f"S03e real action evidence missing under {S03E}"


def _restage_action(tools: FFmpegTools, source: Path, staging: Path) -> Path:
    """Stage an already packaged real action (S04 layout) without rendering it again."""
    staging.mkdir(parents=True)
    action = staging / ACTION_FILE
    action.write_bytes(source.read_bytes())
    info = probe(tools, action)
    validate_browser_mp4(info, MediaSpec(576, 320, 24, 49))  # S03e evidence predates R1 (49-frame action)
    anchor = extract_last_frame(tools, action, staging / ANCHOR_FILE)
    files = (stage_file_record(action, "action_video"), stage_file_record(anchor.path, "next_anchor"))
    write_part_manifest(
        staging, "action", files=files, anchor={**anchor.to_json(), "file": ANCHOR_FILE},
        body={"job_id": staging.name, "provenance": {"restaged_from": f"S03e evidence {source.name}"},
              "media": {"action": info.to_json()}},
    )  # fmt: skip
    return anchor.path


def _frames(tools: FFmpegTools, video: Path, out: Path, prefix: str, last: int) -> None:
    for n in (0, 24, last):
        run_tool(
            ffmpeg_args(tools, "-y", "-i", str(video), "-vf", f"select=eq(n\\,{n})", "-fps_mode", "passthrough",
                        "-frames:v", "1", str(out / f"{prefix}_f{n:02d}.png")),
            cwd=out,
        )  # fmt: skip


def _three_loops(tools: FFmpegTools, video: Path, out: Path) -> Path:
    listing = out / f"{video.parent.name}.concat.txt"
    listing.write_text("".join(f"file '{video.as_posix()}'\n" for _ in range(3)), encoding="utf-8")
    target = out / f"{video.parent.name}_3loops.mp4"
    run_tool(ffmpeg_args(tools, "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(target)),
             cwd=out)  # fmt: skip
    listing.unlink()
    return target


@pytest.mark.skipif(SKIP is not None, reason=SKIP or "")
def test_real_idles_for_literal_action_and_seeded_anchors(tmp_path) -> None:
    tools = FFmpegTools.from_settings(SETTINGS)
    media = tmp_path / "media"
    staging, published, raw = media / "staging", media / "published", media / "raw"
    review = tmp_path / "review"
    review.mkdir()

    a_dir = staging / "scene_literal_a0"
    a_dir.mkdir(parents=True)
    a0 = normalize_upload(IMAGES / "person_beside_table.jpg", a_dir / ANCHOR_FILE)
    b_dir = staging / "job_cont"
    b_anchor = _restage_action(tools, S03E / "continuation_action.mp4", b_dir)
    c_dir = staging / "scene_seeded_a0"
    c_dir.mkdir(parents=True)
    c0 = extract_last_frame(tools, S03E / "opening_action.mp4", c_dir / ANCHOR_FILE)

    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(media,), cwd=SETTINGS.local_dir, log_file=tmp_path / "gpu-worker.log"),
        bundle_probe=ltx_bundle_probe(SETTINGS),
    )

    def renderer(name: str) -> idle.IdleRenderer:
        # Raw renders go outside the staging dirs, so they are kept as evidence.
        return idle.IdleRenderer(functools.partial(client.render, timeout_s=3600), LTX.bundle_id, raw / name)

    pids: list[int] = []
    try:
        ready = client.start()
        assert not ready.fake and ready.load_count == 1
        built = {
            "literal_a0": idle.build_initial_idle_from_anchor(tools, a0, staging_dir=a_dir, renderer=renderer("a")),
            "action_a1": idle.build_idle(tools, b_dir, b_anchor, renderer=renderer("b")),
            "seeded_a0": idle.build_initial_idle_from_anchor(tools, c0, staging_dir=c_dir, renderer=renderer("c")),
        }
        status = client.status()
        pids = [p for p in (status.pid, status.worker_pid) if p]
        assert status.generation == 1 and status.restarts == 0
    finally:
        client.stop()

    workers = set()
    for name, b in built.items():
        ltx = b.diagnostics[0]
        worker = (ltx["provenance"] or {}).get("worker")
        assert worker is not None, f"{name}: the LTX idle never rendered: {ltx['problems']}"
        workers.add(worker["worker_pid"])
        # The idle was conditioned on exactly the bundle's anchor file (replace@0 + guide@48).
        cond = ltx["provenance"]["conditioning"]
        assert [(c["binding"], c["frame_idx"]) for c in cond] == [("replace", 0), ("guide", 48)]
        assert {c["sha256"] for c in cond} == {b.anchor["sha256"]} == {sha256_file(Path(cond[0]["path"]))}
        assert idle.loop_problems(b.metrics, b.metrics.frames) == []
        assert read_part_manifest(b.staging_dir, "idle") == b.manifest
        print(
            f"\n{name}: source={b.source} render={worker['timings']['total_ms']:.0f} ms "
            f"build={b.manifest['metrics']['build_ms']:.0f} ms\n  chosen metrics {json.dumps(b.metrics.to_json())}"
            f"\n  ltx attempt accepted={ltx['accepted']} problems={ltx['problems']}"
            f"\n  ltx metrics {json.dumps(ltx['metrics'])}"
        )
        _frames(tools, b.idle_path, review, name, b.metrics.frames - 1)
        print(f"  3-loop review: {_three_loops(tools, b.idle_path, review)}")
    assert len(workers) == 1, workers  # one resident worker for all three idles

    published_a = read_published_bundle(publish_bundle(a_dir, published, "a0_literal").path)
    published_b = read_published_bundle(publish_bundle(b_dir, published, "scene_cont").path)
    published_c = read_published_bundle(publish_bundle(c_dir, published, "a0_seeded").path)
    assert published_a["kind"] == published_c["kind"] == "initial-idle"
    assert published_b["kind"] == "action+idle" and published_b["files"][ANCHOR_FILE]["part"] == "action"
    # The next action's frame-0 conditioning takes the published anchor: the idle's own anchor.
    for bundle_id, data, b in (("a0_literal", published_a, built["literal_a0"]),
                               ("scene_cont", published_b, built["action_a1"]),
                               ("a0_seeded", published_c, built["seeded_a0"])):  # fmt: skip
        successor = RenderRequest.continuation(
            anchor_path=str(published / bundle_id / ANCHOR_FILE), job_id="next", revision=1,
            model_bundle_id=LTX.bundle_id, prompt="next", seed=1, output_dir=str(tmp_path),
        )  # fmt: skip
        assert sha256_file(Path(successor.conditioning[0].path)) == data["anchor"]["sha256"] == b.anchor["sha256"]
    print(f"\npublished: {sorted(p.name for p in published.iterdir())}; raw renders kept in {raw}; review {review}")

    for pid in pids:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
            capture_output=True, text=True, creationflags=NO_WINDOW, check=True,
        ).stdout  # fmt: skip
        assert f'"{pid}"' not in out, "GPU worker survived shutdown"
