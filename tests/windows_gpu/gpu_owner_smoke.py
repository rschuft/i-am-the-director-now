"""W46a real check: the one GPU owner through the real runtime (not a test module).

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\gpu_owner_smoke.py --root <scratch state root> --out <out> --image <fixture png>

The app's real path on a scratch state root (``scratch_roots.scratch_settings``, as W42/W44/W45's smokes): the real GPU
worker and the image model with the clone's junctioned models; the transformer picked by name and the plain LoRAs off
(a scratch root has no picks). In order:

1. an end-picture edit (FLUX.2 [klein]) of the new scene's starting picture, made on the GPU lane;
2. the scene's opening sent with that end picture, the words as typed: a render guided by it (``recipe["keyframe"]``);
3. while that render is with the worker, a starting-image job (Generate) is asked for: the GPU owner refuses it with
   the plain reason, and nothing else starts.

Writes ``<out>/run.json`` and the end picture and the render's last frame as PNGs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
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
TRANSFORMER = "REEDMix-ltx25-sunbeam2-int8-convrot-Sample.safetensors"  # as W44's and W45's smokes
END = "She sits upright in the chair, both hands resting on her knees, looking straight at the camera."
WORDS = "She straightens up in the chair, rests both hands on her knees and looks at the camera."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()
    if w42.port_listeners(w42.PORT):
        print(f"W46a STOP: port {w42.PORT} is listening", flush=True)
        return 4
    links = w42.junctions()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    import i_am_the_director_now

    assert Path(i_am_the_director_now.__file__).resolve().is_relative_to(CLONE / "src"), i_am_the_director_now.__file__
    from i_am_the_director_now.models import retired

    def refused(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("the retired-file deletion never runs in this check")

    retired.remove_retired = refused
    from scratch_roots import scratch_settings

    from i_am_the_director_now.application.runtime import start_scene_runtime
    from i_am_the_director_now.application.runtime_gpu import GpuWork
    from i_am_the_director_now.imagegen.start_jobs import StartRejected

    settings = scratch_settings(args.root.resolve())
    image = settings.scratch / "start.png"
    shutil.copyfile(args.image, image)
    result: dict = {"junctions": links, "image": str(args.image), "size": list(SIZE),
                    "picks": {"transformer": TRANSFORMER, **{k: "off" for k in w42.LORAS_OFF}}}  # fmt: skip
    t0 = time.perf_counter()
    runtime = start_scene_runtime(settings)
    client = runtime.renderer
    result["startup_s"] = round(time.perf_counter() - t0, 1)
    code = 1
    try:
        runtime.set_segment_length(longest_s=10, predict=False)
        runtime.set_model_pick("transformer", TRANSFORMER)
        for key in w42.LORAS_OFF:
            runtime.set_model_pick(key, "off")
        # 1. The end picture: an image-model edit of the new scene's starting picture.
        began = time.perf_counter()
        job = runtime.start_keyframe_edit("start", END, opening=True, size=SIZE, image=image)
        edit = runtime.wait_keyframe_job(job["id"], 1800.0)
        result["edit"] = {"state": edit["state"], "error": edit["error"], "timings": edit["timings"],
                          "seed": edit["seed"], "s": round(time.perf_counter() - began, 1)}  # fmt: skip
        print(f"W46a end picture: {edit['state']} {edit['error'] or ''}", flush=True)
        if edit["state"] != "done":
            return 2
        draft = edit["result"]["id"]
        shutil.copyfile(runtime.keyframe_file(draft), out / "end-picture.png")
        # 2. The opening, guided by it.
        revision = runtime.submit_seed(image, WORDS, size=SIZE, direct=True, keyframe=draft)
        result["revision"] = revision
        deadline = time.monotonic() + 900.0
        idle = threading.Event()
        while client.status().state != "busy":
            if time.monotonic() > deadline:
                raise RuntimeError(f"the render never reached the worker: {client.status()}")
            idle.wait(0.1)  # polling the client's own state until a deadline
        # 3. A starting image asked for while the render runs: refused with the plain reason.
        result["while_rendering"] = {"gpu_refusal_start_image": runtime.gpu_refusal(GpuWork.START_IMAGE),
                                     "training_busy_reason": runtime.training_busy_reason()}  # fmt: skip
        try:
            started = runtime.start_images.start("generate", size=SIZE, text="A lighthouse on a cliff at dusk.")
            result["while_rendering"]["start_image"] = {"refused": None, "accepted": started}
        except StartRejected as exc:
            result["while_rendering"]["start_image"] = {"refused": str(exc)}
        print(f"W46a while rendering: {result['while_rendering']}", flush=True)
        record = runtime.wait_for_revision(revision, 1800.0)
        result["render"] = {"status": str(record.status), "bundle": record.result.bundle_id,
                            "keyframe": (record.recipe or {}).get("keyframe"),
                            "gpu_room": (record.recipe or {}).get("gpu_room"),
                            "length": (record.recipe or {}).get("length"), "error": record.error}  # fmt: skip
        if record.result.bundle_id:
            published = Path(runtime.media.published_root) / record.result.bundle_id
            anchor = published / "anchor.png"
            if anchor.is_file():
                shutil.copyfile(anchor, out / "render-last-frame.png")
        result["after"] = {"training_busy_reason": runtime.training_busy_reason(), "gpu": runtime.gpu_view()}
        refusal = result["while_rendering"]["start_image"].get("refused")
        guided = bool((result["render"]["keyframe"] or {}).get("guided"))
        ok = (str(record.status).endswith("published") and guided and refusal
              == "a segment is being made; start this when it is published")  # fmt: skip
        code = 0 if ok else 3
    finally:
        runtime.close()
        result["code"] = code
        (out / "run.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"W46a RUN EXIT {code}", flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
