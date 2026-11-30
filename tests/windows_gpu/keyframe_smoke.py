"""W41 real smoke: keyframe directions through the app's own runtime, worker, director and image model (not a test
module).

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\keyframe_smoke.py --root <scratch state root> --out <out> --image <fixture png>

The app's real path on a scratch ``IATDN_STATE_ROOT`` (``scratch_roots.scratch_settings``): ``start_scene_runtime``
(the resident CPU director on llama.cpp, the LTX GPU worker process with the model selection the clone's junctioned
``.local\\models`` gives, ``imagegen.still.KleinStills`` with the installed FLUX.2 [klein]), driven through
:class:`SceneRuntime` exactly as the API drives it. The plain LoRAs ``driftwood`` and ``sunbeam-2-base`` are switched
off through the app's picks (they break scenes, W38c); identity hold off, directions not split, 10 s segments (the
longest 10 s, no length prediction), the director on:

1. a seeded opening of the fictional Wren sitting on a rock;
2. (i) an image-model edit of the last frame so far into her standing (``start_keyframe_edit``, the product's
   pose-following prompt), then a direction sent with it;
3. (ii) a video-model preview of the next action from the real start (``start_keyframe_preview``: unheld, never
   published), its last frame picked as the keyframe (``keyframe_from_preview``), then that direction sent with it.

Per step: the submit-to-published wall time, the director, edit, preview and worker times, the request's last item
(the keyframe's guide), the keyframe record, the device-memory peak (``nvidia-smi -lms 250``; less than 1.5 GiB free
ends the run, exit 98). Writes ``<out>/run.json``, the published actions, the start frame and the keyframes.
``guard.py`` (W40) refuses protected paths in this process; the retired-file deletion is refused here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLONE = HERE.parents[1]
MAIN = Path(r"C:\src\i-am-the-director-now")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CLONE / "dev" / "w40_hold_region"))

import guard  # noqa: E402

guard.install()

SEED_PROMPT = "She sits on the rock and looks calmly at the camera."
EDIT = "she stands up beside the rock, facing the camera"
# W41b: a direction that describes the movement to its keyframe, as the Owner would type it. W41's first smoke typed
# only "She stands up from the rock and faces the camera."; the director kept it one beat long, the render stayed
# seated and the last second dissolved onto the keyframe (W41b: the prompt, not the request, decided it).
DIRECTION_1 = ("She stands up from the rock, takes a step to the right beside it, turns to face the camera and then stands "
               "still with her hands at her sides.")  # fmt: skip
DIRECTION_2 = "She walks a few steps along the path toward the camera."
LORAS_OFF = ("lora-on:ltx-2.5:driftwood", "lora-on:ltx-2.5:sunbeam-2-base")
LONGEST_S = 10
TIMEOUT_S = 1800.0  # a hang bound, not an expected duration
NO_WINDOW = 0x08000000
PORT = 8765


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def port_listeners(port: int) -> list[str]:
    """Listening TCP sockets on ``port`` from ``netstat -ano`` (no connection is made)."""
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, check=True,
                         creationflags=NO_WINDOW).stdout  # fmt: skip
    return [line.strip() for line in out.splitlines()
            if (p := line.split()) and len(p) >= 4 and p[0] == "TCP" and p[1].endswith(f":{port}") and p[3] == "LISTENING"]


def junctions() -> dict[str, str]:
    found = {}
    for name in ("models", "tools", "upstream"):
        link = CLONE / ".local" / name
        if not os.path.isjunction(link):
            raise SystemExit(f"W41: {link} is not a junction")
        target = os.path.normcase(os.readlink(link)).removeprefix("\\\\?\\")
        if target != os.path.normcase(str(MAIN / ".local" / name)):
            raise SystemExit(f"W41: {link} points at {target}")
        found[name] = target
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()
    listening = port_listeners(PORT)
    if listening:
        print(f"W41 STOP: port {PORT} is listening: {listening}", flush=True)
        return 4
    links = junctions()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = args.root.resolve()

    import i_am_the_director_now

    assert Path(i_am_the_director_now.__file__).resolve().is_relative_to(CLONE / "src"), i_am_the_director_now.__file__
    from i_am_the_director_now.models import retired

    def refused(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("the retired-file deletion never runs in this smoke")

    retired.remove_retired = refused
    from hold_smoke import GpuSampler, mark
    from scratch_roots import scratch_settings

    from i_am_the_director_now.application.runtime import start_scene_runtime
    from i_am_the_director_now.inference.client import GpuWorkerClient

    settings = scratch_settings(root)
    assert Path(settings.trained_models_root).is_relative_to(root), settings.trained_models_root
    image = settings.scratch / "opening.png"
    shutil.copyfile(args.image, image)
    result: dict = {"image": str(args.image), "image_sha256": sha256(args.image), "junctions": links,
                    "seed_prompt": SEED_PROMPT, "edit": EDIT, "direction_1": DIRECTION_1, "direction_2": DIRECTION_2,
                    "loras_off": list(LORAS_OFF), "longest_s": LONGEST_S, "renders": [], "steps": []}  # fmt: skip
    state = {"code": 1}

    def trip(row) -> None:  # noqa: ANN001
        print(f"W41 VRAM GUARD: {row[1]} of {row[2]} MiB used", flush=True)
        os._exit(98)

    sampler = GpuSampler(out, trip)
    t0 = time.perf_counter()
    mark("start")
    runtime = start_scene_runtime(settings)
    result["startup_s"] = round(time.perf_counter() - t0, 1)
    client = runtime.renderer
    assert isinstance(client, GpuWorkerClient), type(client)
    real = client.render
    pending: dict = {}

    def render(request, **kw):  # noqa: ANN001, ANN003, ANN202
        name = pending.pop("name", None) or f"render-{len(result['renders']) + 1}"
        guide = request.end_guide
        started, t = time.time(), time.perf_counter()
        done = real(request, **kw)
        wall = round(time.perf_counter() - t, 2)
        keep = out / f"{name}.mp4"
        shutil.copyfile(done.media_path, keep)
        row = {"name": name, "job_id": request.job_id, "mode": request.mode, "prompt": request.prompt,
               "frames": request.frames, "output_frames": request.output_frames, "width": request.width,
               "height": request.height, "conditioning": [c.to_json() for c in request.conditioning],
               "end_guide": None if guide is None else guide.to_json(),
               "reference_adapter": None if request.reference_adapter is None else request.reference_adapter.id,
               "timings": done.timings, "peak_vram_bytes": done.peak_vram_bytes,
               "peak_vram_reserved_bytes": done.peak_vram_reserved_bytes, "host_rss_bytes": done.host_rss_bytes,
               "vram_device_peak_mib": sampler.peak(started, time.time()), "render_wall_s": wall,
               "copy": str(keep)}  # fmt: skip
        result["renders"].append(row)
        print(f"W41 render {name}: {done.frames} frames, guide {None if guide is None else guide.frame_idx}, wall {wall} "
              f"s, worker {done.timings.get('total_ms')} ms, VRAM peak {row['vram_device_peak_mib']} MiB", flush=True)  # fmt: skip
        return done

    client.render = render

    def published(name: str, submit) -> object:  # noqa: ANN001
        mark(name)
        pending["name"] = name
        started, wall0 = time.perf_counter(), time.time()
        revision = submit()
        record = runtime.wait_for_revision(revision, TIMEOUT_S)
        row = {"name": name, "revision": revision, "status": str(record.status), "error": record.error,
               "instruction": record.instruction, "resolved_prompt": record.resolved_prompt,
               "direction_mode": None if record.direction_mode is None else str(record.direction_mode),
               "keyframe_request": record.keyframe, "keyframe": (record.recipe or {}).get("keyframe"),
               "length": (record.recipe or {}).get("length"), "gpu_room": (record.recipe or {}).get("gpu_room"),
               "timings_ms": record.timings_ms, "job_id": record.job_id, "bundle_id": record.result.bundle_id,
               "wall_s": round(time.perf_counter() - started, 1), "vram_peak_mib": sampler.peak(wall0, time.time())}  # fmt: skip
        result["steps"].append(row)
        print(f"W41 {name}: r{revision} {row['status']} keyframe guided={(row['keyframe'] or {}).get('guided')} "
              f"wall {row['wall_s']} s", flush=True)  # fmt: skip
        if record.status != "published":
            raise RuntimeError(f"{name} did not publish: {record.error}")
        bundle = settings.media_dir / "published" / record.result.bundle_id
        shutil.copyfile(bundle / "action.mp4", out / f"{name}-action.mp4")
        shutil.copyfile(bundle / "anchor.png", out / f"{name}-anchor.png")
        return record

    def job(name: str, start) -> dict:  # noqa: ANN001
        mark(name)
        started, wall0 = time.perf_counter(), time.time()
        view = start()
        done = runtime.wait_keyframe_job(view["id"], TIMEOUT_S)
        row = {"name": name, "job": done, "wall_s": round(time.perf_counter() - started, 1),
               "vram_peak_mib": sampler.peak(wall0, time.time()), "klein": runtime.stills.view() if runtime.stills else None}  # fmt: skip
        result["steps"].append(row)
        print(f"W41 {name}: {done['state']} {done.get('error') or ''} wall {row['wall_s']} s", flush=True)
        if done["state"] != "done":
            raise RuntimeError(f"{name} failed: {done.get('error')}")
        return done

    try:
        result["identity_hold"] = runtime.identity_hold_view()
        if result["identity_hold"].get("enabled"):
            runtime.set_identity_hold(False)
        result["split"] = runtime.set_split_directions(False)
        result["segment_length"] = runtime.set_segment_length(longest_s=LONGEST_S, predict=False)
        for key in LORAS_OFF:
            runtime.set_model_pick(key, "off")
        result["models_in_use"] = runtime.models_in_use()
        result["model_picks"] = runtime.model_picks()
        result["keyframes_view"] = runtime.keyframes_view()

        opening = published("opening", lambda: runtime.submit_seed(image, SEED_PROMPT))
        shutil.copyfile(runtime.snapshot().preview.path, out / "start_frame.png")

        # (i) an image-model edit of the last frame so far into her standing, sent with the direction.
        edit = job("edit", lambda: runtime.start_keyframe_edit("last", EDIT))
        k1 = edit["result"]
        shutil.copyfile(runtime.keyframe_file(k1["id"]), out / "keyframe-edit.png")
        result["keyframe_edit"] = k1
        first = published("cont1", lambda: runtime.submit_instruction(DIRECTION_1, keyframe=k1["id"]))

        # (ii) a preview of the next action from the real start; its last frame is the keyframe.
        pending["name"] = "preview"
        preview = job("preview", lambda: runtime.start_keyframe_preview(DIRECTION_2))
        p = preview["result"]
        shutil.copyfile(runtime.preview_file(p["id"]), out / "preview.mp4")
        k2 = runtime.keyframe_from_preview(p["id"], int(p["frames"]) - 1)
        shutil.copyfile(runtime.keyframe_file(k2["id"]), out / "keyframe-preview.png")
        result["preview"] = p
        result["keyframe_preview"] = k2
        published("cont2", lambda: runtime.submit_instruction(DIRECTION_2, keyframe=k2["id"]))
        result["records"] = [{"revision": r.revision, "status": str(r.status), "job_id": r.job_id}
                             for r in runtime.snapshot().records]  # fmt: skip
        assert opening.status == "published" and first.status == "published"
        state["code"] = 0
    finally:
        mark("close")
        runtime.close()
        sampler.stop()
        result["total_s"] = round(time.perf_counter() - t0, 1)
        result["code"] = state["code"]
        (out / "run.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"W41 RUN EXIT {state['code']}", flush=True)
    return state["code"]


if __name__ == "__main__":
    sys.exit(main())
