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
        self.args = list(args)
        at = self.args.index("i_am_the_director_now.training.driver") + 1 if "i_am_the_director_now.training.driver" in             self.args else len(self.args) - 3  # fmt: skip
        self.command, self.extra = self.args[at], self.args[at + 3:]  # post-S13 C2d: train's loss masks file
        self.events = Path(self.args[at + 2])
        self.config = json.loads(Path(self.args[at + 1]).read_text(encoding="utf-8"))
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

    def gone(self) -> bool:
        return self.poll() is not None

    def terminate_tree(self):
        self.killed = True
        if self.code is None:
            self.exit(1)
        return self.code

    def drain(self, timeout):
        return True


def plenty_memory() -> dict:
    """The hand-off measurement of an idle machine (post-S13 C2a): the trainer's needs are free."""
    return {"host_avail_gib": 40.0, "vram_used_gib": 1.0, "vram_total_gib": 31.8, "vram_free_gib": 30.8}


def write_clip(path: Path, shade: int, size: tuple[int, int] = (64, 48), frames: int = 4) -> Path:
    """A tiny real H.264 MP4 (PyAV), one flat grey ``shade``: a stand-in for a result sample (post-S13 C2a)."""
    import av
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = size[0], size[1], "yuv420p"
        for _ in range(frames):
            frame = av.VideoFrame.from_ndarray(np.full((size[1], size[0], 3), shade, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def _sample(child: FakeChild, step: int) -> None:
    """The driver's result-sample events and file at ``step`` (as the trainer's validation saves it)."""
    child.emit("sampling", step=step)
    clip = write_clip(Path(child.config["output_dir"]) / "samples" / f"step_{step:06d}_1.mp4", 40 + step % 200)
    child.emit("sample", step=step, file=str(clip), media="video", s=1.5)


def fake_backgrounds(child: FakeChild, tiny: tuple[int, ...] = (), after=None) -> None:
    """The driver's ``backgrounds`` command (post-S13 C2c): each item's crop with its outer band painted in the
    item's plain colour (a stand-in cut-out at the crop's size), the step's events. Post-S13 C2d, ``mask``: the same
    ellipse as the person's probability through the real loss-mask rule (``tiny``: those items' person is a small
    dot, below the coverage guard), the overlays and the masks file (post-S13 C2e: and the person cut out for the
    describer, the real ``masked_outputs``); post-S13 W14, ``face``: the same through the real ``mask_item`` with each
    item's head region; ``after(child)`` runs before the exit."""
    import numpy as np
    from PIL import Image, ImageDraw

    from i_am_the_director_now.training import backgrounds

    items = child.config["items"]
    mode = child.config.get("mode")
    masking = mode in backgrounds.MASKING
    child.emit("backgrounds_check", vram_free_gib=30.5, vram_total_gib=31.8, need_vram_gib=6.0)
    child.emit("backgrounds_loaded", s=0.5, items=len(items))
    masks = []
    for index, item in enumerate(items):
        with Image.open(item["src"]) as opened:
            image = opened.convert("RGB")
        w, h = image.size
        mask = Image.new("L", image.size, 0)
        box = (w // 2 - 4, h // 2 - 4, w // 2 + 4, h // 2 + 4) if index in tiny else (w // 4, h // 8, 3 * w // 4, h - 1)
        ImageDraw.Draw(mask).ellipse(box, fill=255)
        Path(item["dest"]).parent.mkdir(parents=True, exist_ok=True)
        if masking:
            entry, out, person, _extra = backgrounds.mask_item(mode, item, np.asarray(image),
                                                               np.asarray(mask, np.float32) / 255.0)  # fmt: skip
            Image.fromarray(out).save(item["dest"], format="PNG")
            if item.get("person"):
                Image.fromarray(person).save(item["person"], format="PNG")
            masks.append(entry)
        else:
            cut = Image.new("RGB", image.size, tuple(item["color"]))
            cut.paste(image, (0, 0), mask)
            cut.save(item["dest"], format="PNG")
        child.emit("matte", index=index + 1, total=len(items), photo_id=item["photo_id"], s=0.2, foreground=0.4)
    if masking:
        backgrounds.write_masks(Path(child.config["masks_file"]), masks, child.config.get("rule"))
    if after is not None:
        after(child)
    child.emit("done", s=1.0, items=len(items))
    child.exit(0)


def train_ok(child: FakeChild) -> None:
    if child.command == "backgrounds":
        fake_backgrounds(child)
        return
    if child.command == "preprocess":
        child.emit("handoff", phase="preprocess", vram_free_gib=30.5, vram_total_gib=31.8, host_avail_gib=40.0,
                   need_vram_gib=28.0, need_host_gib=9.0, ok=True)  # fmt: skip
        child.emit("phase", phase="preprocess", host_avail_gib=40.0, vram_peak_gib=30.1)
        child.emit("preprocessed")
        child.exit(0)
        return
    total = child.config["optimization"]["steps"]
    every = child.config["validation"].get("interval")
    child.emit("handoff", phase="train", vram_free_gib=30.4, vram_total_gib=31.8, host_avail_gib=39.8,
               need_vram_gib=28.0, need_host_gib=9.0, ok=True)  # fmt: skip
    child.emit("phase", phase="load")
    if every:
        child.emit("validation_setup", s=12.5, prompts=1)
    child.emit("load", blocks=48, total=48, host_avail_gib=39.5)
    child.emit("phase", phase="train", total=total, vram_peak_gib=23.6)
    if every:
        _sample(child, 0)
    for step in range(1, total + 1):
        child.emit("step", step=step, total=total, loss=1.0 - step / 100, step_s=0.6)
        if every and step % every == 0:
            _sample(child, step)
    out = Path(child.config["output_dir"]) / "checkpoints" / f"step_{total:05d}" / "weights.safetensors"
    write_safetensors(out, lora_tensors())
    child.emit("done", checkpoint=str(out), step=total)
    child.exit(0)


def no_downloads(settings):
    """The training's model downloads with nothing ever missing (the rigs' trainings need no download)."""
    from i_am_the_director_now.training.downloads import ModelDownloads

    return ModelDownloads(settings, requirements=())


def fake_detect(settings, folder):
    file = next(Path(folder).glob("*.safetensors"))
    return loras.detect(read_safetensors_header(file))
