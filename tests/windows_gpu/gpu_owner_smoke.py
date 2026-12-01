"""Real check: the one GPU owner through the real runtime (not a test module).

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\gpu_owner_smoke.py --root <scratch state root> --out <out> --image <fixture png>

The app's real path on a scratch state root (``scratch_roots.scratch_settings``, as the other smokes): the real GPU
worker and the image model with the main checkout's downloaded models; the transformer picked by name
(``--transformer`` or ``IATDN_SMOKE_TRANSFORMER``) and the plain LoRAs off (``IATDN_SMOKE_LORAS_OFF``; a scratch
root has no picks: ``smoke_picks.py``). In order:

1. an end-picture edit (FLUX.2 [klein]) of the new scene's starting picture, made on the GPU lane;
2. the scene's opening sent with that end picture, the words as typed: a render guided by it (``recipe["keyframe"]``);
3. while that render is with the worker, a starting-image job (Generate) is asked for: the GPU owner refuses it with
   the plain reason, and nothing else starts.

Writes ``<out>/run.json`` and the end picture and the render's last frame as PNGs.

Models: the clone is inside the main checkout, its ``.local`` and ``.local\\models`` are ordinary folders,
``.local\\models\\downloaded`` and ``.local\\tools`` (the director's llama.cpp) are junctions to the main checkout's, and
``.local\\models\\bundles.json`` is a copy of its file. ``smoke_links.py`` stops the run on anything else and says how to
set the links up. ``.local\\models`` and its overrides folders are never linked: they hold the LoRAs trained from the
user's cast.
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

import guard  # noqa: E402

guard.install()

import smoke_links  # noqa: E402
import smoke_picks  # noqa: E402
import storyboard_smoke as w42  # noqa: E402

SIZE = (768, 448)
END = "She sits upright in the chair, both hands resting on her knees, looking straight at the camera."
WORDS = "She straightens up in the chair, rests both hands on her knees and looks at the camera."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--transformer", default=None,
                    help="the transformer file to pick by name (default: IATDN_SMOKE_TRANSFORMER; neither: no pick)")
    args = ap.parse_args()
    transformer = smoke_picks.transformer(args.transformer)
    if w42.port_listeners(w42.PORT):
        print(f"W46a STOP: port {w42.PORT} is listening", flush=True)
        return 4
    links = smoke_links.check("tools")  # the app's director runs from .local\tools\llama
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    import i_am_the_director_now

    assert Path(i_am_the_director_now.__file__).resolve().is_relative_to(CLONE / "src"), i_am_the_director_now.__file__
    from scratch_roots import scratch_settings

    from i_am_the_director_now.application.runtime import start_scene_runtime
    from i_am_the_director_now.application.runtime_gpu import GpuWork
    from i_am_the_director_now.imagegen.start_jobs import StartRejected

    settings = scratch_settings(args.root.resolve())
    image = settings.scratch / "start.png"
    shutil.copyfile(args.image, image)
    result: dict = {"junctions": links, "image": str(args.image), "size": list(SIZE),
                    "picks": {"transformer": transformer, **{k: "off" for k in w42.LORAS_OFF}}}  # fmt: skip
    t0 = time.perf_counter()
    runtime = start_scene_runtime(settings)
    client = runtime.renderer
    result["startup_s"] = round(time.perf_counter() - t0, 1)
    code = 1
    try:
        runtime.set_segment_length(longest_s=10, predict=False)
        smoke_picks.apply(runtime, transformer, w42.LORAS_OFF)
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
