"""W44 real smoke: storyboard end pictures through the app's own runtime, director and image model (not a test module).

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\storyboard_pictures_smoke.py --root <scratch state root> --out <out> --image <fixture png>

The app's real path on a scratch ``IATDN_STATE_ROOT`` as W42's smoke (``storyboard_smoke.py``): ``start_scene_runtime``
(the resident CPU director on llama.cpp, the LTX GPU worker, ``imagegen.still.KleinStills``), driven through
:class:`SceneRuntime` exactly as the API drives it. The Owner's REEDMix transformer and text encoder (the transformer
picked by name), the plain LoRAs ``driftwood`` and ``sunbeam-2-base`` switched off (W38c), 10 s segments at most (no
length prediction), the director on, 768x448.

1. A new scene's storyboard of three beats built only through the new flow: each beat's words (``add_beat``), then its
   end picture (``make_beat_picture``: the director's "Ends on", then the image model), one after the other; then
   Make the video (the new scene's, as ``POST /api/seed`` ``storyboard=new`` runs it).
2. For the same three beats, from the same starting pictures and with the same seeds, the picture made from the raw
   words (``start_keyframe_edit`` with the words as the description; the seed forced as W41b did): a comparison only.

Per step: wall times, the director's time, the edit's own time, the request's guide, the device-memory peak
(``nvidia-smi -lms 250``; less than 1.5 GiB free ends the run, exit 98). Writes ``<out>/run.json``, the published
actions and the pictures. ``guard.py`` (W40) refuses protected paths in this process. Measures and sheets:
``dev/w44_storyboard/analyze.py`` afterwards (CPU).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLONE = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CLONE / "dev" / "w40_hold_region"))

import guard  # noqa: E402

guard.install()

import storyboard_smoke as w42  # noqa: E402

SIZE = (768, 448)
TRANSFORMER = "REEDMix-ltx25-sunbeam2-int8-convrot-Sample.safetensors"
TIMEOUT_S = 1800.0  # a hang bound, not an expected duration
# The beats: only the movement, as the user writes it (the director turns each into the moment it ends on).
BEATS = (
    "She stands up from the rock, takes a step to the side and turns to face the camera, then stands still.",
    "She lifts her right hand and waves at the camera with a warm smile while the camera moves a little closer.",
    "She lowers her hand, turns to her right and walks a few steps along the path, then looks back over her shoulder.",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()
    listening = w42.port_listeners(w42.PORT)
    if listening:
        print(f"W44 STOP: port {w42.PORT} is listening: {listening}", flush=True)
        return 4
    links = w42.junctions()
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

    import i_am_the_director_now.application.runtime_keyframes as rk
    from i_am_the_director_now.application.runtime import start_scene_runtime
    from i_am_the_director_now.application.runtime_storyboard import words_as_end

    settings = scratch_settings(root)
    image = settings.scratch / "start.png"
    shutil.copyfile(args.image, image)
    result: dict = {"image": str(args.image), "image_sha256": w42.sha256(args.image), "junctions": links,
                    "loras_off": list(w42.LORAS_OFF), "transformer": TRANSFORMER, "longest_s": w42.LONGEST_S,
                    "beats": [], "renders": [], "raw": [], "states": []}  # fmt: skip
    state = {"code": 1}

    def trip(row) -> None:  # noqa: ANN001
        print(f"W44 VRAM GUARD: {row[1]} of {row[2]} MiB used", flush=True)
        os._exit(98)

    sampler = GpuSampler(out, trip)
    t0 = time.perf_counter()
    mark("start")
    runtime = start_scene_runtime(settings)
    result["startup_s"] = round(time.perf_counter() - t0, 1)
    client = runtime.renderer
    real = client.render

    def render(request, **kw):  # noqa: ANN001, ANN003, ANN202
        name = f"render-{len(result['renders']) + 1}"
        started, t = time.time(), time.perf_counter()
        done = real(request, **kw)
        wall = round(time.perf_counter() - t, 2)
        guide = request.end_guide
        result["renders"].append({"name": name, "job_id": request.job_id, "mode": request.mode,
                                  "model_bundle_id": request.model_bundle_id, "prompt": request.prompt,
                                  "frames": request.frames, "output_frames": request.output_frames,
                                  "end_guide": None if guide is None else guide.to_json(),
                                  "timings": done.timings, "render_wall_s": wall,
                                  "vram_device_peak_mib": sampler.peak(started, time.time())})  # fmt: skip
        print(f"W44 {name}: {done.frames} frames, guide {None if guide is None else guide.frame_idx}, wall {wall} s",
              flush=True)  # fmt: skip
        return done

    client.render = render
    director = runtime.director
    real_describe = director.describe_end_frame
    described: list[dict] = []

    def describe(start, words, *, scene=None):  # noqa: ANN001, ANN202
        t = time.perf_counter()
        answer = real_describe(start, words, scene=scene)
        described.append({"words": words, "text": answer.text, "failure": answer.failure,
                          "ms": round((time.perf_counter() - t) * 1000.0, 1)})  # fmt: skip
        print(f"W44 ends on ({described[-1]['ms']} ms): {answer.text or answer.failure}", flush=True)
        return answer

    director.describe_end_frame = describe

    def keep(draft_id: str, name: str) -> None:
        shutil.copyfile(runtime.keyframe_file(draft_id), out / f"{name}.png")

    try:
        result["split"] = runtime.set_split_directions(False)
        result["segment_length"] = runtime.set_segment_length(longest_s=w42.LONGEST_S, predict=False)
        if runtime.identity_hold_view().get("enabled"):
            runtime.set_identity_hold(False)
        runtime.set_model_pick("transformer", TRANSFORMER)
        for key in w42.LORAS_OFF:
            runtime.set_model_pick(key, "off")
        result["model_picks"] = runtime.model_picks()
        view = runtime.set_storyboard_start(size=SIZE, image=image)
        start_id = view["start"]["id"]
        keep(start_id, "start_frame")

        # 1. The words, then the automatic end picture, beat by beat.
        for i, words in enumerate(BEATS):
            mark(f"beat{i + 1}")
            view = runtime.add_beat("new", text=words, size=SIZE)
            beat_id = view["beats"][-1]["id"]
            started, wall0 = time.perf_counter(), time.time()
            runtime.make_beat_picture("new", beat_id, size=SIZE)
            task = runtime._beat_pictures[beat_id]  # noqa: SLF001 - the request's own record
            picture = runtime.wait_beat_picture(beat_id, TIMEOUT_S)
            wall = round(time.perf_counter() - started, 1)
            job = runtime.keyframe_job(task.job_id) if task.job_id else None
            view = runtime.storyboard_view("new", size=SIZE)
            beat = view["beats"][i]
            row = {"beat": i + 1, "words": words, "picture": picture, "end": beat["end"], "wall_s": wall,
                   "loading": task.loading, "director": described[-1] if described else None,
                   "edit": None if job is None else {"timings": job["timings"], "seed": job["seed"],
                                                     "made": (job["result"] or {}).get("made")},
                   "keyframe": beat["keyframe"], "starts_from": beat["starts_from"],
                   "vram_peak_mib": sampler.peak(wall0, time.time()),
                   "klein": runtime.stills.view() if runtime.stills else None}  # fmt: skip
            result["beats"].append(row)
            print(f"W44 beat {i + 1}: {picture} in {wall} s", flush=True)
            if not picture or picture["state"] != "made":
                raise RuntimeError(f"beat {i + 1}'s end picture: {picture}")
            keep(beat["keyframe"]["id"], f"keyframe{i + 1}")
        result["storyboard_before"] = view

        # Make the video: the new scene's, as routes_seed.start_seed runs it.
        mark("make_video")
        started = time.perf_counter()
        inputs = runtime.storyboard_opening(SIZE)
        revision = runtime.submit_seed(Path(inputs["path"]), inputs["text"], size=SIZE, direct=False, exact=True,
                                       start=inputs["start"], keyframe=inputs["keyframe"])  # fmt: skip
        board = runtime.storyboard_started(runtime.snapshot().epoch, revision, direct=False)
        for i, rev in enumerate(board["queued"]):
            record = runtime.wait_for_revision(rev, TIMEOUT_S)
            row = {"beat": i + 1, "revision": rev, "status": str(record.status), "error": record.error,
                   "instruction": record.instruction, "resolved_prompt": record.resolved_prompt,
                   "keyframe": (record.recipe or {}).get("keyframe"), "length": (record.recipe or {}).get("length"),
                   "timings_ms": record.timings_ms, "published_at_s": round(time.perf_counter() - started, 1)}  # fmt: skip
            result["beats"][i]["video"] = row
            print(f"W44 video beat {i + 1}: {row['status']} guided={(row['keyframe'] or {}).get('guided')}", flush=True)
            if record.status != "published":
                raise RuntimeError(f"beat {i + 1} did not publish: {record.error}")
            bundle = settings.media_dir / "published" / record.result.bundle_id
            shutil.copyfile(bundle / "action.mp4", out / f"beat{i + 1}-action.mp4")
        result["make_video_s"] = round(time.perf_counter() - started, 1)
        result["models_in_use"] = runtime.models_in_use()

        # 2. The same beats' pictures from the raw words, the same starting pictures and seeds (a comparison only).
        mark("raw")
        starts = [start_id] + [b["keyframe"]["id"] for b in result["beats"][:-1]]
        for i, words in enumerate(BEATS):
            seed = result["beats"][i]["edit"]["seed"]
            original = rk.secrets.randbits
            rk.secrets.randbits = lambda bits, seed=seed: seed
            try:
                job = runtime.start_keyframe_edit("keyframe", words_as_end(words), keyframe=starts[i], opening=True,
                                                  size=SIZE)  # fmt: skip
            finally:
                rk.secrets.randbits = original
            done = runtime.wait_keyframe_job(job["id"], TIMEOUT_S)
            if done["state"] != "done":
                raise RuntimeError(f"raw picture {i + 1}: {done.get('error')}")
            keep(done["result"]["id"], f"raw{i + 1}")
            result["raw"].append({"beat": i + 1, "seed": done["seed"], "timings": done["timings"],
                                  "description": done["description"]})  # fmt: skip
            print(f"W44 raw picture {i + 1}: seed {done['seed']}", flush=True)
        state["code"] = 0
    finally:
        mark("close")
        runtime.close()
        sampler.stop()
        result["total_s"] = round(time.perf_counter() - t0, 1)
        result["code"] = state["code"]
        (out / "run.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"W44 RUN EXIT {state['code']}", flush=True)
    return state["code"]


if __name__ == "__main__":
    sys.exit(main())
