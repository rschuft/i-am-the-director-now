"""The fake trainer of the L1b tests (post-S13 L1b): driver processes that write the real driver's progress events and a
small LoRA checkpoint, a stdlib safetensors writer, and the detection the job runs. No relative imports: the browser
contract loads this file by path."""

from __future__ import annotations

import json
import struct
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

from i_am_the_director_now.models import lora as loras
from i_am_the_director_now.models.formats import read_safetensors_header

# --- a tiny safetensors writer and LoRA factors that fit a tiny "transformer" ---------------------------------

TARGETS = ("transformer_blocks.0.attn1.to_q", "transformer_blocks.0.attn1.to_k")
MODEL = {f"{t}.weight": ("BF16", (8, 8)) for t in TARGETS}


def write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...]]], metadata: dict | None = None) -> Path:
    header: dict = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        size = 2
        for d in shape:
            size *= d
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(range(256)) * (offset // 256) + b"\x01" * (offset % 256))
    return path


def lora_tensors(rank: int = 2) -> dict[str, tuple[str, tuple[int, ...]]]:
    out = {}
    for t in TARGETS:
        out[f"diffusion_model.{t}.lora_A.weight"] = ("BF16", (rank, 8))
        out[f"diffusion_model.{t}.lora_B.weight"] = ("BF16", (8, rank))
    return out


class FakeChild:
    """A driver process: writes the driver's events (and, for ``train``, a checkpoint), then exits with ``code``."""

    def __init__(self, args, *, env, cwd, log_file, script):
        self.args, self.command = list(args), args[-3]
        self.events = Path(args[-1])
        self.config = json.loads(Path(args[-2]).read_text(encoding="utf-8"))
        self.code: int | None = None
        self._done = threading.Event()
        self.killed = False
        self.output = SimpleNamespace(lines=lambda: self._lines)
        self._lines = ["Traceback (most recent call last):", "  File x", "RuntimeError: CUDA error: out of memory"]
        self._thread = threading.Thread(target=script, args=(self,), daemon=True)
        self._thread.start()

    def emit(self, kind, **data):
        with open(self.events, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": kind, **data}) + "\n")

    def exit(self, code: int) -> None:
        self.code = code
        self._done.set()

    def wait(self, timeout=None):
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired("driver", timeout)
        return self.code

    def poll(self):
        return self.code

    def terminate_tree(self):
        self.killed = True
        if self.code is None:
            self.exit(1)
        return self.code

    def drain(self, timeout):
        return True


def train_ok(child: FakeChild) -> None:
    if child.command == "preprocess":
        child.emit("phase", phase="preprocess", host_avail_gib=40.0, vram_peak_gib=30.1)
        child.emit("preprocessed")
        child.exit(0)
        return
    total = child.config["optimization"]["steps"]
    child.emit("phase", phase="load")
    child.emit("load", blocks=48, total=48, host_avail_gib=39.5)
    child.emit("phase", phase="train", total=total, vram_peak_gib=23.6)
    for step in range(1, total + 1):
        child.emit("step", step=step, total=total, loss=1.0 - step / 100, step_s=0.6)
    out = Path(child.config["output_dir"]) / "checkpoints" / f"step_{total:05d}" / "weights.safetensors"
    write_safetensors(out, lora_tensors())
    child.emit("done", checkpoint=str(out), step=total)
    child.exit(0)


def fake_detect(settings, folder):
    file = next(Path(folder).glob("*.safetensors"))
    return loras.detect(read_safetensors_header(file))
