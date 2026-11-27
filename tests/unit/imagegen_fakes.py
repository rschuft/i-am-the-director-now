"""Fakes of the L1c reference-sheet tests (post-S13 L1c): image-model folders the detection reads, a driver process
that writes the real driver's events and PNG views, and a sheet host. No relative imports: the browser contract loads
this file by path."""

from __future__ import annotations

import json
import struct
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

QWEN_INDEX = {"_class_name": "QwenImageEditPlusPipeline", "_diffusers_version": "0.36.0.dev0",
              "processor": ["transformers", "Qwen2VLProcessor"], "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
              "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
              "tokenizer": ["transformers", "Qwen2Tokenizer"], "transformer": ["diffusers", "QwenImageTransformer2DModel"],
              "vae": ["diffusers", "AutoencoderKLQwenImage"]}  # fmt: skip
FLUX_INDEX = {"_class_name": "Flux2KleinPipeline", "is_distilled": True,
              "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
              "text_encoder": ["transformers", "Qwen3ForCausalLM"], "tokenizer": ["transformers", "Qwen2TokenizerFast"],
              "transformer": ["diffusers", "Flux2Transformer2DModel"], "vae": ["diffusers", "AutoencoderKLFlux2"]}  # fmt: skip
QWEN_CONFIG = {"_class_name": "QwenImageTransformer2DModel", "attention_head_dim": 4, "num_attention_heads": 2,
               "num_layers": 2, "in_channels": 64}  # fmt: skip
FLUX_CONFIG = {"_class_name": "Flux2Transformer2DModel", "attention_head_dim": 4, "num_attention_heads": 2,
               "num_layers": 1, "num_single_layers": 1}  # fmt: skip
CAMERA_README = "---\nlicense: apache-2.0\nbase_model: Qwen/Qwen-Image-Edit-2511\ntags:\n  - lora\n  - multi-angle\n  - camera-angles\n---\n# x\n"
COMMIT = "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9"
LFS_SHA = "42426ded4e25fd22879d9e198b857556445ef4ca56e8da3246d0345155bb6765"


def write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...]]], metadata: dict | None = None) -> Path:
    header: dict = {}
    offset = 0
    sizes = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1}
    for name, (dtype, shape) in tensors.items():
        size = sizes[dtype]
        for d in shape:
            size *= d
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * offset)
    return path


def qwen_transformer_keys(blocks: int = 2, width: int = 8) -> dict[str, tuple[str, tuple[int, ...]]]:
    keys = {"img_in.weight": ("BF16", (width, 64)), "txt_norm.weight": ("BF16", (16,))}
    for b in range(blocks):
        keys[f"transformer_blocks.{b}.img_mod.1.weight"] = ("BF16", (width * 6, width))
        keys[f"transformer_blocks.{b}.attn.to_q.weight"] = ("BF16", (width, width))
    return keys


def diffusers_folder(root: Path, name: str, index: dict, config: dict, *, revision: str | None = COMMIT,
                     keys: dict | None = None) -> Path:  # fmt: skip
    folder = root / name
    for part in ("transformer", "vae", "text_encoder", "scheduler", "tokenizer"):
        (folder / part).mkdir(parents=True, exist_ok=True)
    (folder / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    (folder / "transformer" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    write_safetensors(folder / "transformer" / "diffusion_pytorch_model.safetensors", keys or qwen_transformer_keys())
    if revision:
        record = folder / ".cache" / "huggingface" / "download" / "model_index.json.metadata"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(f"{revision}\nabcdef0123\n1766000000.0\n", encoding="utf-8")
    return folder


def camera_lora(root: Path, name: str = "angles-lora", *, readme: str | None = CAMERA_README, kohya: bool = False) -> Path:
    folder = root / name
    tensors = {}
    for module in ("transformer_blocks.0.img_mod.1", "transformer_blocks.0.attn.to_q"):
        if kohya:
            tensors[f"lora_unet_{module.replace('.', '_')}.lora_down.weight"] = ("BF16", (2, 8))
            tensors[f"lora_unet_{module.replace('.', '_')}.lora_up.weight"] = ("BF16", (8, 2))
        else:
            tensors[f"transformer.{module}.lora_A.weight"] = ("BF16", (2, 8))
            tensors[f"transformer.{module}.lora_B.weight"] = ("BF16", (8, 2))
    meta = {"lora_adapter_metadata": json.dumps({"transformer.lora_alpha": 2, "transformer.r": 2})}
    write_safetensors(folder / f"{name}.safetensors", tensors, meta)
    if readme is not None:
        (folder / "README.md").write_text(readme, encoding="utf-8")
    record = folder / ".cache" / "huggingface" / "download" / f"{name}.safetensors.metadata"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"e3066224ab74263f4a5b6179cd1a3b0a15577e44\n{LFS_SHA}\n1766000000.0\n", encoding="utf-8")
    return folder


def klein_lora(root: Path, name: str = "t2i", file: str = "style_klein4b") -> Path:
    """Post-S13 L6: a FLUX.2 [klein] LoRA in the original FLUX.2 naming, as ai-toolkit writes it (``diffusion_model.``
    prefix, ``double_blocks`` / ``single_blocks``, ``lora_A`` / ``lora_B``, no alpha), like the Owner's."""
    folder = root / name
    tensors = {}
    # img_mlp / txt_mlp are Qwen-Image-Edit's markers too (the L6 misdetection of the Owner's file)
    for module, out in (("double_blocks.0.img_attn.qkv", 24), ("double_blocks.0.txt_attn.proj", 8),
                        ("double_blocks.0.img_mlp.0", 16), ("double_blocks.0.txt_mlp.2", 8),
                        ("single_blocks.0.linear1", 40), ("single_blocks.0.linear2", 8)):  # fmt: skip
        tensors[f"diffusion_model.{module}.lora_A.weight"] = ("BF16", (2, 8))
        tensors[f"diffusion_model.{module}.lora_B.weight"] = ("BF16", (out, 2))
    write_safetensors(folder / f"{file}.safetensors", tensors, {"ss_base_model_version": "flux2_klein_4b"})
    return folder


OUTPAINT_LFS_SHA = "9623927f2471613e0c9d7810da3c39f0b277a448193b223ea3cee67d5750974a"


def outpaint_lora(root: Path, name: str = "outpaint", file: str = "flux-outpaint-lora", readme: str | None = None) -> Path:
    """Post-S13 F3: fal's green-border outpainting LoRA for FLUX.2 [klein] as its repository ships it (PEFT's
    ``base_model.model.`` prefix on the original FLUX.2 names, ``lora_A`` / ``lora_B``, F32, no alpha, no metadata),
    with the Hugging Face download record; no README unless ``readme`` (the system download keeps none)."""
    folder = root / name
    tensors = {}
    for module, out in (("double_blocks.0.img_attn.qkv", 24), ("single_blocks.0.linear1", 40), ("txt_in", 8)):
        tensors[f"base_model.model.{module}.lora_A.weight"] = ("F32", (2, 8))
        tensors[f"base_model.model.{module}.lora_B.weight"] = ("F32", (out, 2))
    write_safetensors(folder / f"{file}.safetensors", tensors, None)
    record = folder / ".cache" / "huggingface" / "download" / f"{file}.safetensors.metadata"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"b11770ac6a3cf9325dcf81742c12b1c4e257880f\n{OUTPAINT_LFS_SHA}\n1795639027.5\n", encoding="utf-8")
    if readme is not None:
        (folder / "README.md").write_text(readme, encoding="utf-8")
    return folder


LIGHTNING_README ="---\nlicense: apache-2.0\ntags:\n- distillation\n- LoRA\nbase_model:\n- Qwen/Qwen-Image-Edit-2511\n---\n# x\n"
LIGHTNING_FILES = ("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16", "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16")


def lightning_loras(root: Path, name: str = "qwen-lightning", files=LIGHTNING_FILES, metadata: dict | None = None) -> Path:
    """lightx2v's layout: several step-distilled LoRAs in one folder, lora_down / lora_up / alpha on module names."""
    folder = root / name
    for stem in files:
        tensors = {}
        for module in ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.img_mlp.net.2"):
            tensors[f"{module}.lora_down.weight"] = ("BF16", (4, 8))
            tensors[f"{module}.lora_up.weight"] = ("BF16", (8, 4))
            tensors[f"{module}.alpha"] = ("BF16", ())
        write_safetensors(folder / f"{stem}.safetensors", tensors, metadata)
        record = folder / ".cache" / "huggingface" / "download" / f"{stem}.safetensors.metadata"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(f"107d238d68b8387e32843d0b4a2e24ceb0d3ad86\n{'a' * 63}{len(stem) % 10}\n1795434954.3\n",
                          encoding="utf-8")  # fmt: skip
    (folder / "README.md").write_text(LIGHTNING_README, encoding="utf-8")
    return folder


def image_slot(root: Path, *, qwen: bool = True, flux: bool = True, lora: bool = True, lightning: bool = False) -> Path:
    """An image slot like the Owner's: Qwen-Image-Edit, FLUX.2 [klein], the camera-angle LoRA."""
    slot = root / "image"
    slot.mkdir(parents=True, exist_ok=True)
    if qwen:
        diffusers_folder(slot, "qwen-image-edit-2511", QWEN_INDEX, QWEN_CONFIG)
    if flux:
        keys = {"double_stream_modulation_img.linear.weight": ("BF16", (48, 8)),
                "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight": ("BF16", (24, 8)),
                "transformer_blocks.0.attn.to_q.weight": ("BF16", (8, 8))}  # fmt: skip
        diffusers_folder(slot, "flux2-klein-4b", FLUX_INDEX, FLUX_CONFIG, revision="e7b7dc27f91deacad38e78976d1f2b499d76a294",
                         keys=keys)  # fmt: skip
    if lora:
        camera_lora(slot, "qwen-angles")
    if lightning:
        lightning_loras(slot)
    return slot


def move_to_new_layout(models: Path, tree: str = "overrides") -> None:
    """Post-S13 L6: :func:`image_slot`'s LoRA folders (directly in ``<models>\\<tree>\\image``, an old layout) moved
    into their model, ``<models>\\<tree>\\image\\<base>\\lora\\<name>`` (renames)."""
    from i_am_the_director_now.imagegen import detect
    from i_am_the_director_now.models import layout

    root = models / tree / "image"
    found = detect.scan(root)
    for lora in found.loras:
        folder = Path(lora.path).parent
        if folder.exists() and folder.parent == root:
            base = layout.base_for_family(lora.family)
            dest = root / base / "lora" / layout.lora_name(folder.name, base)
            dest.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(dest)


# --- the driver process ------------------------------------------------------------------------------------


class FakeDriver:
    """A driver process: writes the real driver's events and each view's PNG, then exits with ``code``.

    ``script(self)`` decides what happens; :func:`renders_all` is the normal run. ``gate``: an Event the script may wait
    on (tests hold a job in ``rendering``).
    """

    def __init__(self, args, *, env, cwd, log_file, script, gate=None):
        self.args = list(args)
        self.env = env
        self.job = json.loads(Path(args[-2]).read_text(encoding="utf-8"))
        self.events = Path(args[-1])
        self.code: int | None = None
        self.killed = False
        self.gate = gate
        self._done = threading.Event()
        self._lines = ["Traceback (most recent call last):", "  File x", "torch.OutOfMemoryError: CUDA out of memory"]
        self.output = SimpleNamespace(lines=lambda: self._lines)
        self._thread = threading.Thread(target=script, args=(self,), daemon=True)
        self._thread.start()

    def emit(self, kind, **data):  # the signature of training.driver.Events.emit, which the real driver uses
        with open(self.events, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": kind, **data}) + "\n")

    def render_view(self, index: int) -> None:
        view = self.job["views"][index]
        self.emit("view", index=index, total=len(self.job["views"]), view_kind=view["kind"])
        for step in range(1, int(view["steps"]) + 1):
            self.emit("step", view_kind=view["kind"], step=step, total=int(view["steps"]))
        shade = 150 + 10 * index
        image = Image.new("RGB", (view["width"] // 8, view["height"] // 8), (214, 214, 214))
        image.paste((shade, 90, 60), (image.width // 3, image.height // 8, 2 * image.width // 3, image.height - 4))
        image.save(view["output"], format="PNG")
        self.emit("view_done", index=index, view_kind=view["kind"], seconds=1.5 + index, width=image.width,
                  height=image.height, vram_reserved_gib=21.5, host_avail_gib=30.0)  # fmt: skip

    def exit(self, code: int) -> None:
        self.code = code
        self._done.set()

    def wait(self, timeout=None):
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired("driver", timeout)
        return self.code

    def poll(self):
        return self.code

    def drain(self, timeout):
        return True

    def terminate_tree(self):
        self.killed = True
        if self.gate is not None:
            self.gate.set()
        self.exit(1)
        return 1


def renders_all(proc: FakeDriver) -> None:
    proc.emit("phase", phase="loading", host_avail_gib=40.0)
    proc.emit("phase", phase="rendering", load_s=12.5)
    for index in range(len(proc.job["views"])):
        if proc.gate is not None and index == 1:
            proc.gate.wait(10)
            if proc.killed:
                return
        proc.render_view(index)
    proc.emit("done", load_s=12.5, total_s=30.0)
    proc.exit(0)


def fails_after_first(proc: FakeDriver) -> None:
    proc.emit("phase", phase="rendering", load_s=3.0)
    proc.render_view(0)
    proc.exit(1)


def cuts_out(proc: FakeDriver) -> None:
    """The ``cutout`` command (post-S13 C2f) as the real one ends: each item's box on its plain colour, but for the
    "person", the middle third of the box."""
    items = proc.job["items"]
    for index, item in enumerate(items):
        with Image.open(item["src"]) as opened:
            box = opened.convert("RGB")
        out = Image.new("RGB", box.size, tuple(item["color"]))
        keep = (round(box.width / 3), 0, round(2 * box.width / 3), box.height)
        out.paste(box.crop(keep), keep[:2])
        out.save(item["dest"], format="PNG")
        proc.emit("matte", index=index + 1, total=len(items), photo_id=item["photo_id"], s=0.1, foreground=0.3,
                  vram_peak_gib=2.5, vram_reserved_gib=2.9)  # fmt: skip
    proc.emit("done", s=0.5, items=len(items))
    proc.exit(0)


def by_command(render=None, cut=None):
    """A driver script for both of the sheet driver's commands: ``cutout`` (post-S13 C2f) and ``render``."""

    def script(proc: FakeDriver) -> None:
        (cut or cuts_out)(proc) if proc.args[-3] == "cutout" else (render or renders_all)(proc)

    return script


def paints_start(proc) -> None:
    """The driver's ``render`` as a model would end it: Fit's grey margins painted (a colour that changes along the
    edge) and the photo redrawn a little brighter; Generate a picture of its own (darker with each reference)."""
    view = proc.job["views"][0]
    proc.emit("phase", phase="loading", host_avail_gib=40.0)
    proc.emit("phase", phase="rendering", load_s=2.5)
    proc.emit("view", index=0, total=1, view_kind=view["kind"])
    for step in range(1, int(view["steps"]) + 1):
        proc.emit("step", view_kind=view["kind"], step=step, total=int(view["steps"]))
    size = (view["width"], view["height"])
    if view["images"] and view["kind"] == "fit":
        with Image.open(view["images"][0]) as opened:
            arr = np.asarray(opened.convert("RGB"), dtype=np.int16).copy()
        grey = np.all(arr == (128, 128, 128), axis=2)
        rows = np.arange(arr.shape[0])[:, None].repeat(arr.shape[1], 1)
        arr[grey] = np.stack([rows[grey] % 200, np.full(grey.sum(), 90), np.full(grey.sum(), 40)], axis=1)
        arr[~grey] = np.clip(arr[~grey] + 7, 0, 255)  # the model's rendition of the photo differs a little
        image = Image.fromarray(arr.astype(np.uint8))
    else:
        image = Image.new("RGB", size, (60 + 20 * len(view["images"]), 120, 160))
    assert image.size == size
    image.save(view["output"], format="PNG")
    proc.emit("view_done", index=0, view_kind=view["kind"], seconds=1.25, width=size[0], height=size[1],
              vram_reserved_gib=20.0)  # fmt: skip
    proc.emit("done", load_s=2.5, total_s=4.0)
    proc.exit(0)


def spawner(script=renders_all, gate=None, seen: list | None = None):
    def spawn(args, *, env, cwd, log_file):
        proc = FakeDriver(args, env=env, cwd=cwd, log_file=log_file, script=script, gate=gate)
        if seen is not None:
            seen.append(proc)
        return proc

    return spawn


CUTOUT_MODEL = SimpleNamespace(path=Path("birefnet/model.safetensors"), reason=None, sha256="ab" * 32,
                                id="birefnet@abababababab")  # fmt: skip


def no_cutout_model(settings) -> bool:
    """The sheet runner's ``cutout_installed`` for rigs whose settings name no models (post-S13 C2f)."""
    return False


NO_CUTOUT_MODEL = SimpleNamespace(path=None, reason="no background-removal model in this rig", sha256=None, id=None)


def no_cutout_state(settings):
    """The sheet runner's ``cutout_model`` for those rigs: BiRefNet is not installed (since W16 the default "cutout"
    then asks to download it and a job never falls back to the original photos)."""
    return NO_CUTOUT_MODEL


def original_photos(runner):
    """A rig without BiRefNet whose Owner chose the original photos (W16: never a silent fall-back to them)."""
    runner.set_sources_mode("original")
    return runner


class Host:
    """The runtime as the sheet job sees it; records the calls."""

    def __init__(self, busy: str | None = None, restart_error: str | None = None) -> None:
        self.calls: list[str] = []
        self.busy = busy
        self.restart_error = restart_error

    def training_busy_reason(self):
        return self.busy

    def pause_renders(self, reason):
        self.calls.append("pause")

    def stop_renderer(self):
        self.calls.append("stop")

    def restart_renderer(self):
        self.calls.append("restart")
        return self.restart_error

    def resume_renders(self):
        self.calls.append("resume")
