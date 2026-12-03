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

FLUX_INDEX = {"_class_name": "Flux2KleinPipeline", "is_distilled": True,
              "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
              "text_encoder": ["transformers", "Qwen3ForCausalLM"], "tokenizer": ["transformers", "Qwen2TokenizerFast"],
              "transformer": ["diffusers", "Flux2Transformer2DModel"], "vae": ["diffusers", "AutoencoderKLFlux2"]}  # fmt: skip
FLUX_CONFIG = {"_class_name": "Flux2Transformer2DModel", "attention_head_dim": 4, "num_attention_heads": 2,
               "num_layers": 1, "num_single_layers": 1}  # fmt: skip
TEXT_ENCODER_CONFIG = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 8}
KLEIN_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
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


def klein_transformer_keys(blocks: int = 1, width: int = 8) -> dict[str, tuple[str, tuple[int, ...]]]:
    """A FLUX.2 [klein] transformer's header keys in the diffusers naming (``blocks`` double blocks, ``width``)."""
    keys = {"double_stream_modulation_img.linear.weight": ("BF16", (width * 6, width)),
            "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight": ("BF16", (width * 3, width))}  # fmt: skip
    for b in range(blocks):
        keys[f"transformer_blocks.{b}.attn.to_q.weight"] = ("BF16", (width, width))
    return keys


# ADR 0035: a tiny FLUX.2 [klein] transformer, complete (diffusers 0.43.0 builds exactly these tensors from this config:
# width 32, one double and one single block, mlp ratio 3), and the same transformer as a community GGUF stores it.
TINY_KLEIN_CONFIG = {"_class_name": "Flux2Transformer2DModel", "attention_head_dim": 16, "num_attention_heads": 2,
                     "num_layers": 1, "num_single_layers": 1, "in_channels": 32, "joint_attention_dim": 32,
                     "timestep_guidance_channels": 32, "axes_dims_rope": [4, 4, 4, 4], "mlp_ratio": 3.0,
                     "guidance_embeds": False, "patch_size": 1}  # fmt: skip
_W, _M = 32, 96
TINY_KLEIN: dict[str, tuple[int, ...]] = {
    "time_guidance_embed.timestep_embedder.linear_1.weight": (_W, 32),
    "time_guidance_embed.timestep_embedder.linear_2.weight": (_W, _W),
    "double_stream_modulation_img.linear.weight": (6 * _W, _W), "double_stream_modulation_txt.linear.weight": (6 * _W, _W),
    "single_stream_modulation.linear.weight": (3 * _W, _W), "x_embedder.weight": (_W, 32), "context_embedder.weight": (_W, 32),
    **{f"transformer_blocks.0.attn.{n}.weight": (_W, _W) for n in ("to_q", "to_k", "to_v", "to_out.0", "add_q_proj",
                                                                   "add_k_proj", "add_v_proj", "to_add_out")},
    **{f"transformer_blocks.0.attn.{n}.weight": (16,) for n in ("norm_q", "norm_k", "norm_added_q", "norm_added_k")},
    "transformer_blocks.0.ff.linear_in.weight": (2 * _M, _W), "transformer_blocks.0.ff.linear_out.weight": (_W, _M),
    "transformer_blocks.0.ff_context.linear_in.weight": (2 * _M, _W),
    "transformer_blocks.0.ff_context.linear_out.weight": (_W, _M),
    "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight": (3 * _W + 2 * _M, _W),
    "single_transformer_blocks.0.attn.norm_q.weight": (16,), "single_transformer_blocks.0.attn.norm_k.weight": (16,),
    "single_transformer_blocks.0.attn.to_out.weight": (_W, _W + _M),
    "norm_out.linear.weight": (2 * _W, _W), "proj_out.weight": (32, _W),
}  # fmt: skip
# Each GGUF tensor (the original FLUX.2 names, as unsloth/FLUX.2-klein-4B-GGUF has them): the diffusers rows it holds,
# one after the other ((name, first row, last row); the fused qkv is q, k and v; the final modulation is shift then
# scale, diffusers' scale then shift), and its type as that file stores it.
_D, _S = "transformer_blocks.0.attn.", "single_transformer_blocks.0.attn."
_ALL = None
TINY_KLEIN_GGUF: dict[str, tuple[tuple[tuple[str, int | None, int | None], ...], str]] = {
    "img_in.weight": ((("x_embedder.weight", _ALL, _ALL),), "BF16"),
    "txt_in.weight": ((("context_embedder.weight", _ALL, _ALL),), "BF16"),
    "time_in.in_layer.weight": ((("time_guidance_embed.timestep_embedder.linear_1.weight", _ALL, _ALL),), "BF16"),
    "time_in.out_layer.weight": ((("time_guidance_embed.timestep_embedder.linear_2.weight", _ALL, _ALL),), "BF16"),
    "double_stream_modulation_img.lin.weight": ((("double_stream_modulation_img.linear.weight", _ALL, _ALL),), "BF16"),
    "double_stream_modulation_txt.lin.weight": ((("double_stream_modulation_txt.linear.weight", _ALL, _ALL),), "BF16"),
    "single_stream_modulation.lin.weight": ((("single_stream_modulation.linear.weight", _ALL, _ALL),), "BF16"),
    "final_layer.adaLN_modulation.1.weight": ((("norm_out.linear.weight", _W, 2 * _W), ("norm_out.linear.weight", 0, _W)),
                                              "BF16"),
    "final_layer.linear.weight": ((("proj_out.weight", _ALL, _ALL),), "BF16"),
    "double_blocks.0.img_attn.qkv.weight": (((_D + "to_q.weight", _ALL, _ALL), (_D + "to_k.weight", _ALL, _ALL),
                                             (_D + "to_v.weight", _ALL, _ALL)), "Q8_0"),
    "double_blocks.0.txt_attn.qkv.weight": (((_D + "add_q_proj.weight", _ALL, _ALL), (_D + "add_k_proj.weight", _ALL, _ALL),
                                             (_D + "add_v_proj.weight", _ALL, _ALL)), "Q8_0"),
    "double_blocks.0.img_attn.proj.weight": (((_D + "to_out.0.weight", _ALL, _ALL),), "Q8_0"),
    "double_blocks.0.txt_attn.proj.weight": (((_D + "to_add_out.weight", _ALL, _ALL),), "Q8_0"),
    "double_blocks.0.img_attn.norm.query_norm.scale": (((_D + "norm_q.weight", _ALL, _ALL),), "F32"),
    "double_blocks.0.img_attn.norm.key_norm.scale": (((_D + "norm_k.weight", _ALL, _ALL),), "F32"),
    "double_blocks.0.txt_attn.norm.query_norm.scale": (((_D + "norm_added_q.weight", _ALL, _ALL),), "F32"),
    "double_blocks.0.txt_attn.norm.key_norm.scale": (((_D + "norm_added_k.weight", _ALL, _ALL),), "F32"),
    "double_blocks.0.img_mlp.0.weight": ((("transformer_blocks.0.ff.linear_in.weight", _ALL, _ALL),), "Q8_0"),
    "double_blocks.0.img_mlp.2.weight": ((("transformer_blocks.0.ff.linear_out.weight", _ALL, _ALL),), "Q8_0"),
    "double_blocks.0.txt_mlp.0.weight": ((("transformer_blocks.0.ff_context.linear_in.weight", _ALL, _ALL),), "Q8_0"),
    "double_blocks.0.txt_mlp.2.weight": ((("transformer_blocks.0.ff_context.linear_out.weight", _ALL, _ALL),), "Q8_0"),
    "single_blocks.0.linear1.weight": (((_S + "to_qkv_mlp_proj.weight", _ALL, _ALL),), "Q8_0"),
    "single_blocks.0.linear2.weight": (((_S + "to_out.weight", _ALL, _ALL),), "Q8_0"),
    "single_blocks.0.norm.query_norm.scale": (((_S + "norm_q.weight", _ALL, _ALL),), "F32"),
    "single_blocks.0.norm.key_norm.scale": (((_S + "norm_k.weight", _ALL, _ALL),), "F32"),
}  # fmt: skip
GGUF_TYPES = {"F32": (0, 1, 4), "BF16": (30, 1, 2), "Q8_0": (8, 32, 34), "Q4_K": (12, 256, 144), "Q2_0": (42, 64, 18),
              "IQ2_XXS": (16, 256, 66)}  # name -> (ggml type number, values per block, bytes per block)


def _gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, tensors: list[tuple[str, str, tuple[int, ...], bytes | None]], kv: dict[str, str] | None = None,
               *, cut: int = 0) -> Path:  # fmt: skip
    """A GGUF v3 file of ``tensors`` (name, type, shape outermost first, their bytes, or a byte pattern when None), each
    at an offset aligned to 32, with string key/values ``kv`` (which the app never reads); ``cut`` bytes short."""
    kv = {"general.architecture": "flux", "general.name": "a model card's words, never read"} if kv is None else kv
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, value in kv.items():
        out += _gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value)
    data = b""
    for name, kind, shape, raw in tensors:
        number, per, size = GGUF_TYPES[kind]
        count = 1
        for d in shape:
            count *= d
        nbytes = count // per * size
        raw = bytes(i * 13 % 251 for i in range(nbytes)) if raw is None else raw
        assert len(raw) == nbytes, (name, len(raw), nbytes)
        data += b"\0" * (-len(data) % 32)
        out += _gguf_string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
        out += struct.pack("<IQ", number, len(data))
        data += raw
    out += b"\0" * (-len(out) % 32)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = out + data
    path.write_bytes(blob[: len(blob) - cut])
    return path


def gguf_bytes(kind: str, values: np.ndarray) -> bytes:
    """``values`` (rows of whole blocks) stored as ``kind``: F32 as is, BF16 its top 16 bits, Q8_0 an f16 scale of each
    32 values (their largest magnitude / 127) and their rounded codes, as ggml quantizes."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    if kind == "F32":
        return values.tobytes()
    if kind == "BF16":
        return (values.view(np.uint32) >> 16).astype("<u2").tobytes()
    assert kind == "Q8_0"
    blocks = values.reshape(-1, 32)
    d = (np.abs(blocks).max(axis=1) / 127).astype(np.float16)
    scale = d.astype(np.float32)
    q = np.round(np.divide(blocks, scale[:, None], out=np.zeros_like(blocks), where=scale[:, None] != 0))
    q = np.clip(q, -127, 127).astype(np.int8)
    out = np.zeros((blocks.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def tiny_klein_gguf(path: Path, values: dict | None = None, *, extra: list | None = None, drop: tuple[str, ...] = (),
                    types: dict[str, str] | None = None, kv: dict[str, str] | None = None, cut: int = 0) -> Path:
    """:data:`TINY_KLEIN` as a community GGUF (:data:`TINY_KLEIN_GGUF`). ``values``: diffusers name -> array (else a
    byte pattern); ``extra`` more (name, type, shape, bytes) tensors; ``drop`` GGUF names left out; ``types`` another
    type for some."""
    tensors = []
    for name, (rows, kind) in TINY_KLEIN_GGUF.items():
        if name in drop:
            continue
        kind = (types or {}).get(name, kind)
        parts = []
        for source, first, last in rows:
            shape = TINY_KLEIN[source]
            first, last = first or 0, shape[0] if last is None else last
            parts.append((source, first, last, shape))
        shape = (sum(p[2] - p[1] for p in parts), *parts[0][3][1:])
        raw = None
        if values is not None:
            raw = gguf_bytes(kind, np.concatenate([np.asarray(values[s])[a:b] for s, a, b, _ in parts]))
        tensors.append((name, kind, shape, raw))
    return write_gguf(path, tensors + list(extra or []), kv, cut=cut)


def diffusers_folder(root: Path, name: str, index: dict, config: dict, *, revision: str | None = COMMIT,
                     keys: dict | None = None) -> Path:  # fmt: skip
    folder = root / name
    for part in ("transformer", "vae", "text_encoder", "scheduler", "tokenizer"):
        (folder / part).mkdir(parents=True, exist_ok=True)
    (folder / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    (folder / "transformer" / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "text_encoder" / "config.json").write_text(json.dumps(TEXT_ENCODER_CONFIG), encoding="utf-8")
    write_safetensors(folder / "transformer" / "diffusion_pytorch_model.safetensors", keys or klein_transformer_keys())
    if revision:
        record = folder / ".cache" / "huggingface" / "download" / "model_index.json.metadata"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(f"{revision}\nabcdef0123\n1766000000.0\n", encoding="utf-8")
    return folder


def klein_lora(root: Path, name: str = "t2gloss", file: str = "style_klein4b", *, readme: str | None = None,
               kohya: bool = False, record: bool = False) -> Path:
    """Post-S13 L6: a FLUX.2 [klein] LoRA in the original FLUX.2 naming, as ai-toolkit writes it (``diffusion_model.``
    prefix, ``double_blocks`` / ``single_blocks``, ``lora_A`` / ``lora_B``, no alpha), like the user's. ``kohya``: the
    same modules in kohya's flat naming (``lora_unet_..._lora_down``), a format the app does not fuse; ``record``: with
    a Hugging Face download record."""
    folder = root / name
    tensors = {}
    for module, out in (("double_blocks.0.img_attn.qkv", 24), ("double_blocks.0.txt_attn.proj", 8),
                        ("double_blocks.0.img_mlp.0", 16), ("double_blocks.0.txt_mlp.2", 8),
                        ("single_blocks.0.linear1", 40), ("single_blocks.0.linear2", 8)):  # fmt: skip
        if kohya:
            tensors[f"lora_unet_{module.replace('.', '_')}.lora_down.weight"] = ("BF16", (2, 8))
            tensors[f"lora_unet_{module.replace('.', '_')}.lora_up.weight"] = ("BF16", (out, 2))
        else:
            tensors[f"diffusion_model.{module}.lora_A.weight"] = ("BF16", (2, 8))
            tensors[f"diffusion_model.{module}.lora_B.weight"] = ("BF16", (out, 2))
    write_safetensors(folder / f"{file}.safetensors", tensors, {"ss_base_model_version": "flux2_klein_4b"})
    if readme is not None:
        (folder / "README.md").write_text(readme, encoding="utf-8")
    if record:
        meta = folder / ".cache" / "huggingface" / "download" / f"{file}.safetensors.metadata"
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(f"e3066224ab74263f4a5b6179cd1a3b0a15577e44\n{LFS_SHA}\n1766000000.0\n", encoding="utf-8")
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


def image_slot(root: Path, *, flux: bool = True, lora: bool = True) -> Path:
    """An image slot like the user's: FLUX.2 [klein] and, with ``lora``, a klein LoRA folder put directly in the slot
    (``style``, an old layout)."""
    slot = root / "image"
    slot.mkdir(parents=True, exist_ok=True)
    if flux:
        diffusers_folder(slot, "flux2-klein-4b", FLUX_INDEX, FLUX_CONFIG, revision=KLEIN_REVISION)
    if lora:
        klein_lora(slot, "style", record=True)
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

    def gone(self):
        return self.code is not None

    def terminate_tree(self):
        if self.code is not None:  # ended by itself: nothing to kill
            return self.code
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

    def __init__(self, busy: str | None = None) -> None:
        self.calls: list[str] = []
        self.busy = busy

    def training_busy_reason(self):
        return self.busy

    def pause_renders(self, reason):
        self.calls.append("pause")
        self.hold = object()
        return self.hold

    def stop_renderer(self, hold):
        assert hold is self.hold
        self.calls.append("stop")

    def resume_renders(self, hold):
        assert hold is self.hold
        self.calls.append("resume")
