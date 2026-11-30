"""W42 real smoke: a storyboard through the app's own runtime, worker, director and image model (not a test module).

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\storyboard_smoke.py --phase board|hold --root <scratch state root> --out <out>
        --image <fixture png>

The app's real path on a scratch ``IATDN_STATE_ROOT`` (``scratch_roots.scratch_settings``), as W41's keyframe smoke:
``start_scene_runtime`` (the resident CPU director on llama.cpp, the LTX GPU worker process with the model selection
the clone's junctioned ``.local\\models`` gives, ``imagegen.still.KleinStills`` with the installed FLUX.2 [klein]),
driven through :class:`SceneRuntime` exactly as the API drives it (the new scene's Render all as ``POST /api/seed``
``storyboard=new`` does it: ``storyboard_opening``, the exact starting picture, ``storyboard_started``). The plain LoRAs
``driftwood`` and ``sunbeam-2-base`` are switched off through the app's picks (W38c); 10 s segments at most (no length
prediction), the director on, 768x448.

``board``: a new scene's storyboard of three beats, its keyframes made before anything renders:
  1. the opening: an image-model edit of the starting picture;
  2. an image-model edit of beat 1's keyframe (the default source);
  3. a frame picked from a video-model preview made from beat 2's keyframe (approximate: image-to-video);
  then Render all. The beats' states are sampled while the app renders them (the cards' states).
``hold``: identity hold on (the reference adapter, MSR) with the starting picture's Wren as the Subject reference with
  Face & hair, one beat (the opening) with an image-model keyframe, Render all.

Per step: wall times, the request's last item (the keyframe's guide), the device-memory peak (``nvidia-smi -lms 250``;
less than 1.5 GiB free ends the run, exit 98). Writes ``<out>/run.json``, the published actions, the start frame and
the keyframes. ``guard.py`` (W40) refuses protected paths in this process; the retired-file deletion is refused here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLONE = HERE.parents[1]
MAIN = Path(r"C:\src\i-am-the-director-now")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CLONE / "dev" / "w40_hold_region"))

import guard  # noqa: E402

guard.install()

SIZE = (768, 448)
LORAS_OFF = ("lora-on:ltx-2.5:driftwood", "lora-on:ltx-2.5:sunbeam-2-base")
LONGEST_S = 10
TIMEOUT_S = 1800.0  # a hang bound, not an expected duration
NO_WINDOW = 0x08000000
PORT = 8765
# The beats: each beat's words describe the movement that leads to its keyframe (W41b), and the edits ask for a
# framing close enough for the face (the tip: the image model keeps a small face less faithfully).
EDIT_1 = "she stands beside the rock with her hands resting at her sides, looking directly at the camera with a slight smile"
BEAT_1 = ("She stands up from the rock, takes a step to the side and turns to face the camera, then stands still with "
          "her hands at her sides and smiles.")  # fmt: skip
EDIT_2 = "she raises her right hand and waves at the camera with a warm smile, a medium shot from the waist up"
BEAT_2 = "She lifts her right hand and waves at the camera with a warm smile while the camera moves a little closer."
BEAT_3 = ("She lowers her hand, turns to her right and walks a few steps along the path, then looks back over her "
          "shoulder at the camera.")  # fmt: skip
HOLD_EDIT = "she stands beside the rock, looking at the camera with a slight smile, a medium shot from the waist up"
HOLD_BEAT = "She stands up from the rock, turns to face the camera and smiles, standing still with her hands at her sides."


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
            raise SystemExit(f"W42: {link} is not a junction")
        target = os.path.normcase(os.readlink(link)).removeprefix("\\\\?\\")
        if target != os.path.normcase(str(MAIN / ".local" / name)):
            raise SystemExit(f"W42: {link} points at {target}")
        found[name] = target
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("board", "hold"), required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()
    listening = port_listeners(PORT)
    if listening:
        print(f"W42 STOP: port {PORT} is listening: {listening}", flush=True)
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
    from i_am_the_director_now.application.runtime_ports import ReferenceUpload
    from i_am_the_director_now.inference.client import GpuWorkerClient

    settings = scratch_settings(root)
    assert Path(settings.trained_models_root).is_relative_to(root), settings.trained_models_root
    image = settings.scratch / "start.png"
    shutil.copyfile(args.image, image)
    result: dict = {"phase": args.phase, "image": str(args.image), "image_sha256": sha256(args.image),
                    "junctions": links, "loras_off": list(LORAS_OFF), "longest_s": LONGEST_S, "renders": [],
                    "steps": [], "states": []}  # fmt: skip
    state = {"code": 1}

    def trip(row) -> None:  # noqa: ANN001
        print(f"W42 VRAM GUARD: {row[1]} of {row[2]} MiB used", flush=True)
        os._exit(98)

    sampler = GpuSampler(out, trip)
    t0 = time.perf_counter()
    mark("start")
    runtime = start_scene_runtime(settings)
    result["startup_s"] = round(time.perf_counter() - t0, 1)
    client = runtime.renderer
    assert isinstance(client, GpuWorkerClient), type(client)
    real = client.render
    names: list[str] = []

    def render(request, **kw):  # noqa: ANN001, ANN003, ANN202
        name = names.pop(0) if names else f"render-{len(result['renders']) + 1}"
        guide = request.end_guide
        started, t = time.time(), time.perf_counter()
        done = real(request, **kw)
        wall = round(time.perf_counter() - t, 2)
        keep = out / f"{name}.mp4"
        shutil.copyfile(done.media_path, keep)
        row = {"name": name, "job_id": request.job_id, "revision": request.revision, "mode": request.mode,
               "model_bundle_id": request.model_bundle_id,
               "prompt": request.prompt, "frames": request.frames, "output_frames": request.output_frames,
               "width": request.width, "height": request.height,
               "conditioning": [c.to_json() for c in request.conditioning],
               "end_guide": None if guide is None else guide.to_json(),
               "reference_adapter": None if request.reference_adapter is None else request.reference_adapter.id,
               "references": [getattr(r, "to_json", lambda r=r: str(r))() for r in (request.references or ())],
               "timings": done.timings, "peak_vram_bytes": done.peak_vram_bytes,
               "peak_vram_reserved_bytes": done.peak_vram_reserved_bytes, "host_rss_bytes": done.host_rss_bytes,
               "vram_device_peak_mib": sampler.peak(started, time.time()), "render_wall_s": wall,
               "copy": str(keep)}  # fmt: skip
        result["renders"].append(row)
        print(f"W42 render {name}: {done.frames} frames, guide {None if guide is None else guide.frame_idx}, wall {wall} "
              f"s, worker {done.timings.get('total_ms')} ms, VRAM peak {row['vram_device_peak_mib']} MiB", flush=True)  # fmt: skip
        return done

    client.render = render

    def job(name: str, start) -> dict:  # noqa: ANN001
        mark(name)
        started, wall0 = time.perf_counter(), time.time()
        view = start()
        done = runtime.wait_keyframe_job(view["id"], TIMEOUT_S)
        row = {"name": name, "job": done, "wall_s": round(time.perf_counter() - started, 1),
               "vram_peak_mib": sampler.peak(wall0, time.time()), "klein": runtime.stills.view() if runtime.stills else None}  # fmt: skip
        result["steps"].append(row)
        print(f"W42 {name}: {done['state']} {done.get('error') or ''} wall {row['wall_s']} s", flush=True)
        if done["state"] != "done":
            raise RuntimeError(f"{name} failed: {done.get('error')}")
        return done

    def keep_draft(draft_id: str, name: str) -> None:
        shutil.copyfile(runtime.keyframe_file(draft_id), out / f"{name}.png")

    def sample_states(stop: threading.Event) -> None:
        """The cards' states while the app renders (what the panel shows on each refresh)."""
        last = None
        while not stop.is_set():
            try:
                view = runtime.storyboard_view("scene")
                states = [b["state"] for b in view["beats"]]
            except Exception as exc:  # noqa: BLE001 - recorded, not fatal
                states = [f"error: {type(exc).__name__}"]
            if states != last:
                result["states"].append({"t": round(time.perf_counter() - t0, 1), "states": states})
                print(f"W42 cards {states}", flush=True)
                last = states
            stop.wait(0.5)

    def render_all(direct: bool = False, references: tuple = ()) -> list:  # noqa: ANN001
        """The new scene's Render all, as routes_seed.start_seed runs it."""
        mark("render_all")
        started = time.perf_counter()
        inputs = runtime.storyboard_opening(SIZE)
        extra = {"references": list(references)} if references else {}
        revision = runtime.submit_seed(Path(inputs["path"]), inputs["text"], size=SIZE, direct=direct, exact=True,
                                       start=inputs["start"], keyframe=inputs["keyframe"], **extra)  # fmt: skip
        view = runtime.storyboard_started(runtime.snapshot().epoch, revision, direct=direct)
        queued = list(view["queued"])
        names.extend(f"beat{i + 1}" for i in range(len(queued)))
        stop = threading.Event()
        sampler_thread = threading.Thread(target=sample_states, args=(stop,), daemon=True)
        sampler_thread.start()
        records = []
        try:
            for i, rev in enumerate(queued):
                wall0 = time.time()
                record = runtime.wait_for_revision(rev, TIMEOUT_S)
                row = {"name": f"beat{i + 1}", "revision": rev, "status": str(record.status), "error": record.error,
                       "instruction": record.instruction, "resolved_prompt": record.resolved_prompt,
                       "direction_mode": None if record.direction_mode is None else str(record.direction_mode),
                       "keyframe_request": record.keyframe, "keyframe": (record.recipe or {}).get("keyframe"),
                       "length": (record.recipe or {}).get("length"), "timings_ms": record.timings_ms,
                       "job_id": record.job_id, "bundle_id": record.result.bundle_id,
                       "published_at_s": round(time.perf_counter() - started, 1),
                       "vram_peak_mib": sampler.peak(wall0, time.time()),
                       "reference": (record.recipe or {}).get("reference_mode")}  # fmt: skip
                result["steps"].append(row)
                print(f"W42 beat{i + 1}: r{rev} {row['status']} guided={(row['keyframe'] or {}).get('guided')} "
                      f"at {row['published_at_s']} s", flush=True)  # fmt: skip
                if record.status != "published":
                    raise RuntimeError(f"beat {i + 1} did not publish: {record.error}")
                bundle = settings.media_dir / "published" / record.result.bundle_id
                shutil.copyfile(bundle / "action.mp4", out / f"beat{i + 1}-action.mp4")
                shutil.copyfile(bundle / "anchor.png", out / f"beat{i + 1}-anchor.png")
                records.append(record)
            stop.wait(1.0)  # one more sample of the done cards
        finally:
            stop.set()
            sampler_thread.join(5)
        result["render_all_s"] = round(time.perf_counter() - started, 1)
        result["storyboard_after"] = runtime.storyboard_view("scene")
        return records

    try:
        result["identity_hold"] = runtime.identity_hold_view()
        result["split"] = runtime.set_split_directions(False)
        result["segment_length"] = runtime.set_segment_length(longest_s=LONGEST_S, predict=False)
        for key in LORAS_OFF:
            runtime.set_model_pick(key, "off")
        if args.phase == "hold":
            result["identity_hold"] = runtime.set_identity_hold(True)
        elif result["identity_hold"].get("enabled"):
            runtime.set_identity_hold(False)
        result["models_in_use"] = runtime.models_in_use()
        result["model_picks"] = runtime.model_picks()

        view = runtime.set_storyboard_start(size=SIZE, image=image)
        start_id = view["start"]["id"]
        keep_draft(start_id, "start_frame")
        if args.phase == "board":
            # Beat 1, the opening: an image-model edit of the starting picture.
            k1 = job("edit1", lambda: runtime.start_keyframe_edit("keyframe", EDIT_1, keyframe=start_id, opening=True,
                                                                   size=SIZE))["result"]  # fmt: skip
            keep_draft(k1["id"], "keyframe1")
            view = runtime.add_beat("new", text=BEAT_1, keyframe=k1["id"], size=SIZE)
            # Beat 2: the default edit source is beat 1's keyframe.
            view = runtime.add_beat("new", text=BEAT_2, size=SIZE)
            default = view["beats"][1]["edit_sources"][0]
            assert default["keyframe"] == k1["id"], default
            k2 = job("edit2", lambda: runtime.start_keyframe_edit(default["base"], EDIT_2, keyframe=default["keyframe"],
                                                                   opening=True, size=SIZE))["result"]  # fmt: skip
            keep_draft(k2["id"], "keyframe2")
            view = runtime.update_beat("new", view["beats"][1]["id"], keyframe=k2["id"], size=SIZE)
            # Beat 3: a frame of a preview made from beat 2's keyframe (approximate).
            view = runtime.add_beat("new", text=BEAT_3, size=SIZE)
            origin = view["beats"][2]["preview_from"]
            assert origin["from_keyframe"] == k2["id"] and origin["approximate"], origin
            names.append("preview")
            preview = job("preview", lambda: runtime.start_keyframe_preview(
                BEAT_3, opening=True, size=SIZE, from_keyframe=origin["from_keyframe"], from_label=origin["label"]))
            p = preview["result"]
            shutil.copyfile(runtime.preview_file(p["id"]), out / "preview.mp4")
            k3 = runtime.keyframe_from_preview(p["id"], int(p["frames"]) - 1)
            keep_draft(k3["id"], "keyframe3")
            view = runtime.update_beat("new", view["beats"][2]["id"], keyframe=k3["id"], size=SIZE)
            result["preview"] = p
            result["keyframes"] = {"beat1": k1, "beat2": k2, "beat3": k3}
            result["storyboard_before"] = view
            # A suggestion for beat 2 (only recorded; the words stay the Owner's).
            started = time.perf_counter()
            result["suggestion_beat2"] = {**runtime.suggest_movement("new", view["beats"][1]["id"], size=SIZE),
                                          "wall_s": None}  # fmt: skip
            result["suggestion_beat2"]["wall_s"] = round(time.perf_counter() - started, 1)
            print(f"W42 suggestion beat 2: {result['suggestion_beat2']}", flush=True)
            render_all()
        else:
            k1 = job("edit1", lambda: runtime.start_keyframe_edit("keyframe", HOLD_EDIT, keyframe=start_id, opening=True,
                                                                   size=SIZE))["result"]  # fmt: skip
            keep_draft(k1["id"], "keyframe1")
            view = runtime.add_beat("new", text=HOLD_BEAT, keyframe=k1["id"], size=SIZE)
            result["keyframes"] = {"beat1": k1}
            result["storyboard_before"] = view
            wren = ReferenceUpload(image, "Wren", "subject", True)  # Face & hair
            records = render_all(references=(wren,))
            result["reference_set"] = records[0].references
        state["code"] = 0
    finally:
        mark("close")
        runtime.close()
        sampler.stop()
        result["total_s"] = round(time.perf_counter() - t0, 1)
        result["code"] = state["code"]
        (out / "run.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"W42 RUN EXIT {state['code']}", flush=True)
    return state["code"]


if __name__ == "__main__":
    sys.exit(main())
