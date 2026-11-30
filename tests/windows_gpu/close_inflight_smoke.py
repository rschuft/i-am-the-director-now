"""W45 real check: closing the app with a render in flight ends the GPU worker tree at once (not a test module).

usage (from the clone root, in the foreground, under memwatch)::

    .venv\\Scripts\\python.exe -I tests\\windows_gpu\\memwatch.py --out <out>\\mw -- <abs .venv python> -I
        tests\\windows_gpu\\close_inflight_smoke.py --root <scratch state root> --out <out> --image <fixture png>

The app's real path on a scratch state root (``scratch_roots.scratch_settings``, as W42/W44's smokes): the real GPU
worker with the clone's junctioned models. A seeded opening is sent with the words as typed (no director needed for the
prompt), and as soon as its render is with the worker (the client is ``busy``) the runtime is closed. Records how long
``close()`` took, the worker's processes (the client's child and the worker's own pid) and whether each is gone right
after, and the client's state. Before W45 ``close()`` waited for the lane (up to 60 s) and then the worker's clean
shutdown (up to 30 s). Writes ``<out>/run.json``.
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CLONE / "dev" / "w40_hold_region"))

import guard  # noqa: E402

guard.install()

import storyboard_smoke as w42  # noqa: E402

NO_WINDOW = 0x08000000
SIZE = (768, 448)
TRANSFORMER = "REEDMix-ltx25-sunbeam2-int8-convrot-Sample.safetensors"


def alive(pid: int | None) -> bool:
    if not pid:
        return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True, text=True,
                         creationflags=NO_WINDOW, check=True).stdout  # fmt: skip
    return f'"{pid}"' in out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()
    if w42.port_listeners(w42.PORT):
        print(f"W45 STOP: port {w42.PORT} is listening", flush=True)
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

    settings = scratch_settings(args.root.resolve())
    image = settings.scratch / "start.png"
    shutil.copyfile(args.image, image)
    result: dict = {"junctions": links, "image": str(args.image)}
    t0 = time.perf_counter()
    runtime = start_scene_runtime(settings)
    client = runtime.renderer
    result["startup_s"] = round(time.perf_counter() - t0, 1)
    code = 1
    try:
        runtime.set_segment_length(longest_s=10, predict=False)
        runtime.set_model_pick("transformer", TRANSFORMER)  # the Owner's REEDMix file, as W44's smoke
        for key in w42.LORAS_OFF:
            runtime.set_model_pick(key, "off")
        revision = runtime.submit_seed(image, "She stands up and turns to face the camera.", size=SIZE, direct=True)
        result["revision"] = revision
        deadline = time.monotonic() + 600.0
        idle = threading.Event()
        while client.status().state != "busy":
            if time.monotonic() > deadline:
                raise RuntimeError(f"the render never reached the worker: {client.status()}")
            idle.wait(0.1)  # polling the client's own state until a deadline
        busy = client.status()
        result["busy_after_s"] = round(time.perf_counter() - t0, 1)
        result["pids"] = {"child": busy.pid, "worker": busy.worker_pid}
        print(f"W45 render in flight (job {busy.last_job_id}); closing", flush=True)
        began = time.perf_counter()
        runtime.close()
        result["close_s"] = round(time.perf_counter() - began, 2)
        result["alive_after_close"] = {name: alive(pid) for name, pid in result["pids"].items()}
        result["client_state"] = client.status().state
        print(f"W45 close took {result['close_s']} s; alive after: {result['alive_after_close']}", flush=True)
        code = 0 if not any(result["alive_after_close"].values()) else 2
    finally:
        if not runtime.closed:
            runtime.close()
        result["code"] = code
        (out / "run.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"W45 RUN EXIT {code}", flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
