"""S11 file-drop model overrides: slot rules, header validation, identity, fallback and records.

Every model file here is a tiny synthetic safetensors/GGUF written by the test; no real weights.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import sqlite3
import struct
from pathlib import Path

import pytest

from i_am_the_director_now.models import overrides as ov
from i_am_the_director_now.models.formats import FormatError, read_gguf_header, read_safetensors_header
from i_am_the_director_now.models.manifest import (
    DIRECTOR,
    LTX,
    VERIFIED,
    LockedBundle,
    LockedFile,
    resolved_entry,
    write_bundle_manifest,
)
from i_am_the_director_now.models.resolver import launch_report, select_bundle
from i_am_the_director_now.persistence.migrations import MIGRATIONS, migrate
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.settings import Settings
from i_am_the_director_now.steering.llama_server import LlamaServerError, MultimodalValidation

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{0,63}@[0-9a-f]{12}$")  # protocol._BUNDLE_ID_RE
LTX_REV = "4" * 40
ROLE = ov.LTX_SLOTS  # slot -> default repository path

# --- synthetic files -----------------------------------------------------------------------------

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "F8_E4M3": 1, "U8": 1}

STRUCTURES = {
    "transformer": {"model.diffusion_model.block.0.w": ("BF16", [4, 4]), "model.diffusion_model.scale": ("F32", [4]),
                    "model.diffusion_model.block.0.attn1.to_q.weight": ("BF16", [2, 256])},
    "text_encoder": {"model.embed_tokens.weight": ("BF16", [8, 4]), "model.layers.0.w": ("BF16", [4, 4]),
                     "model.layers.0.self_attn.q_proj.weight": ("BF16", [2, 256])},
    "video_vae": {"decoder.conv_in.conv.weight": ("BF16", [4, 2]), "encoder.conv_in.conv.weight": ("BF16", [4, 2])},
    "audio_vae": {"audio_vae.decoder.conv_in.conv.weight": ("BF16", [4, 2]), "vocoder.x": ("BF16", [2])},
    "spatial_upscaler": {"initial_conv.weight": ("BF16", [2, 2]), "final_conv.weight": ("BF16", [2, 2])},
}


def write_safetensors(path: Path, tensors: dict, fill: int = 0, metadata: dict | None = None) -> Path:
    header: dict = {"__metadata__": metadata or {"config": "{}"}}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        size = DTYPE_BYTES[dtype]
        for d in shape:
            size *= d
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes([fill]) * offset)
    return path


def _gstr(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _gval(kind: int, value) -> bytes:
    fmt = {4: "<I", 6: "<f", 7: "<?", 10: "<Q"}
    if kind in fmt:
        return struct.pack(fmt[kind], value)
    if kind == 8:
        return _gstr(value)
    if kind == 9:
        item, values = value
        return struct.pack("<IQ", item, len(values)) + b"".join(_gval(item, v) for v in values)
    raise ValueError(kind)


def write_gguf(path: Path, kv: dict, tensors: list[tuple[str, tuple[int, ...], int]], cut: int = 0) -> Path:
    """kv: key -> (gguf type, value); tensors: (name, dims, ggml type) laid out contiguously."""
    from i_am_the_director_now.models.formats import GGML_TYPES

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, (kind, value) in kv.items():
        out += _gstr(key) + struct.pack("<I", kind) + _gval(kind, value)
    offset, sizes = 0, []
    for name, dims, gtype in tensors:
        _, block, nbytes = GGML_TYPES[gtype]
        size = (dims[0] * (1 if len(dims) == 1 else dims[1])) // block * nbytes
        out += _gstr(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", gtype, offset)
        offset += (size + 31) // 32 * 32
        sizes.append(size)
    out += b"\0" * (-len(out) % 32)
    out += b"\1" * offset
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out[: len(out) - cut] if cut else out)
    return path


def model_kv(**changes) -> dict:
    kv = {
        "general.architecture": (8, "gemma4"),
        "general.type": (8, "model"),
        "gemma4.block_count": (4, 35),
        "gemma4.embedding_length": (4, 1536),
        "gemma4.attention.head_count": (4, 8),
        "gemma4.attention.head_count_kv": (4, 1),
        "gemma4.embedding_length_per_layer_input": (4, 256),
        "gemma4.attention.shared_kv_layers": (4, 20),
        "tokenizer.ggml.model": (8, "gemma4"),
        "tokenizer.ggml.tokens": (9, (8, [f"t{i}" for i in range(100)])),  # long: skipped, length kept
        "tokenizer.chat_template": (8, "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}"),
    }
    for key, value in changes.items():
        key = key.replace("__", ".")
        if value is None:
            kv.pop(key)
        else:
            kv[key] = value
    return kv


def mmproj_kv(**changes) -> dict:
    kv = {
        "general.architecture": (8, "clip"),
        "general.type": (8, "mmproj"),
        "clip.has_vision_encoder": (7, True),
        "clip.vision.projector_type": (8, "gemma4v"),
        "clip.vision.projection_dim": (4, 1536),
        "clip.vision.embedding_length": (4, 768),
        "clip.vision.block_count": (4, 16),
        "clip.vision.patch_size": (4, 16),
    }
    for key, value in changes.items():
        key = key.replace("__", ".")
        if value is None:
            kv.pop(key)
        else:
            kv[key] = value
    return kv


MODEL_TENSORS = [("token_embd.weight", (256, 2), 12), ("output_norm.weight", (8,), 0)]  # Q4_K + F32
MMPROJ_TENSORS = [("v.patch_embd.weight", (16, 2), 1)]  # F16


def write_model(path: Path, cut: int = 0, **changes) -> Path:
    return write_gguf(path, model_kv(**changes), MODEL_TENSORS, cut)


def write_mmproj(path: Path, cut: int = 0, **changes) -> Path:
    return write_gguf(path, mmproj_kv(**changes), MMPROJ_TENSORS, cut)


# --- a clone with verified default bundles ----------------------------------------------------


class Site:
    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True)
        self.settings = Settings(repo_root=root)
        (root / "components.lock.toml").write_text(
            '[ltx]\ncommit = "f0f2f8607189c78a72420b2b63cb1975b5eca179"\n[llama_cpp]\nbinary_build_tag = "b11669"\n',
            encoding="utf-8",
        )
        (root / "config").mkdir()
        shutil.copyfile(REPO_ROOT / "config" / "director.system.default.md", root / "config" / "director.system.default.md")
        downloaded = self.settings.models_downloaded_dir
        entries = {}
        d_root = downloaded / "director"
        write_model(d_root / DIRECTOR.files[0])
        write_mmproj(d_root / DIRECTOR.files[1])
        entries["director"] = self._entry("director", DIRECTOR, DIRECTOR.revision, d_root)
        l_root = downloaded / "ltx"
        for slot, role in ROLE.items():
            write_safetensors(l_root.joinpath(*role.split("/")), STRUCTURES[slot])
        entries["ltx"] = self._entry("ltx", LTX, LTX_REV, l_root)
        write_bundle_manifest(self.settings.bundle_manifest_file, entries)
        self.overrides = self.settings.models_overrides_dir

    @staticmethod
    def _entry(name, spec, revision, root):
        files = []
        for path in spec.files:
            data = root.joinpath(*path.split("/")).read_bytes()
            files.append(LockedFile(path, len(data), hashlib.sha256(data).hexdigest(), VERIFIED))
        bundle = LockedBundle(spec.label, spec.repo_id, revision, spec.gated, tuple(files))
        return resolved_entry(name, bundle, root, "t")

    def slot(self, name: str) -> Path:
        path = self.overrides / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def default(self, slot: str) -> Path:
        return self.settings.models_downloaded_dir / "ltx" / Path(*ROLE[slot].split("/"))


@pytest.fixture
def site(tmp_path, monkeypatch) -> Site:
    # The override mechanism's own tests opt into the transformer slot: since the Owner's decision of 2026-11-23 it is
    # used only on request (the default's tests: test_the_official_transformer_is_the_default_*).
    monkeypatch.setenv(ov.TRANSFORMER_OPT_IN_ENV, "1")
    return Site(tmp_path / "clone")


def _report(bundle, slot):
    return next(r for r in bundle.slots if r.slot == slot)


# --- format readers -----------------------------------------------------------------------------


def test_readers_parse_complete_files_and_refuse_truncated_ones(tmp_path) -> None:
    st = write_safetensors(tmp_path / "a.safetensors", STRUCTURES["video_vae"])
    assert read_safetensors_header(st).structure()["decoder.conv_in.conv.weight"] == ("BF16", (4, 2))
    with open(st, "ab") as f:
        f.write(b"x")
    with pytest.raises(FormatError, match="after the data"):
        read_safetensors_header(st)
    os.truncate(st, st.stat().st_size - 4)
    with pytest.raises(FormatError, match="truncated or partial"):
        read_safetensors_header(st)
    g = write_model(tmp_path / "m.gguf")
    header = read_gguf_header(g)
    assert header.get("general.architecture") == "gemma4" and header.array_length("tokenizer.ggml.tokens") == 100
    assert header.type_counts == {"Q4_K": 1, "F32": 1}
    with pytest.raises(FormatError, match="truncated or partial"):
        read_gguf_header(write_model(tmp_path / "cut.gguf", cut=40))
    (tmp_path / "head.gguf").write_bytes(g.read_bytes()[:200])
    with pytest.raises(FormatError, match="header ends early"):
        read_gguf_header(tmp_path / "head.gguf")


# --- defaults and identity ---------------------------------------------------------------------


def test_without_overrides_the_defaults_are_selected_with_stable_ids(site) -> None:
    gpu, director = select_bundle(site.settings, "ltx"), select_bundle(site.settings, "director")
    for bundle in (gpu, director):
        assert BUNDLE_ID_RE.match(bundle.bundle_id) and bundle.source == "default" and bundle.slots == ()
        assert all(f.source == "default" for f in bundle.identity)
    assert gpu.bundle_id.startswith("ltx25-distilled@") and gpu.base_bundle_id == f"ltx25-distilled@{LTX_REV[:12]}"
    assert gpu.identity_extra == {"ltx_upstream": "f0f2f8607189c78a72420b2b63cb1975b5eca179",
                                  "recipe_id": "distilled-2.5-two-stage", "quantization": "fp8-cast"}  # fmt: skip
    assert director.identity_extra == {"llama_cpp": "b11669"}
    assert select_bundle(site.settings, "ltx").bundle_id == gpu.bundle_id  # deterministic
    assert gpu.files[ROLE["video_vae"]] == site.default("video_vae")
    assert not (site.settings.cache_dir / "model-hashes.json").exists()  # defaults are never rehashed


def test_identity_covers_recipe_upstream_and_file_hashes(site, monkeypatch) -> None:
    base = select_bundle(site.settings, "ltx").bundle_id
    monkeypatch.setattr("i_am_the_director_now.inference.recipe.QUANTIZATION", "other")
    assert select_bundle(site.settings, "ltx").bundle_id != base
    monkeypatch.undo()
    lock = site.settings.components_lock_file
    lock.write_text(lock.read_text().replace("f0f2f86", "0000000"), encoding="utf-8")
    assert select_bundle(site.settings, "ltx").bundle_id != base


# --- LTX slots ------------------------------------------------------------------------------------


def test_a_valid_ltx_override_is_selected_with_a_new_bundle_id(site) -> None:
    default_id = select_bundle(site.settings, "ltx").bundle_id
    vae = write_safetensors(site.slot("video_vae") / "my-finetuned-vae.safetensors", STRUCTURES["video_vae"], fill=7)
    (site.slot("video_vae") / "manifest.toml").write_text(
        'base_model = "Lightricks/LTX-2.5"\nrecipe_id = "distilled-2.5-two-stage"\n', encoding="utf-8"
    )
    gpu = select_bundle(site.settings, "ltx")
    report = _report(gpu, "video_vae")
    assert report.status == "selected" and report.reason is None and report.manifest["base_model"] == "Lightricks/LTX-2.5"
    assert gpu.files[ROLE["video_vae"]] == vae and gpu.files[ROLE["audio_vae"]] == site.default("audio_vae")
    assert gpu.bundle_id != default_id and gpu.source == "override" and BUNDLE_ID_RE.match(gpu.bundle_id)
    over = next(f for f in gpu.identity if f.source == "override")
    assert (over.ref, over.sha256) == ("overrides/video_vae/my-finetuned-vae.safetensors", hashlib.sha256(vae.read_bytes()).hexdigest())
    assert all("path" not in f for f in gpu.to_json()["files"])  # relative refs only, no absolute paths
    shutil.rmtree(site.slot("video_vae"))  # rollback: delete the slot folder
    assert select_bundle(site.settings, "ltx").bundle_id == default_id


INT8_CONVROT = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}


def write_comfy(path: Path, structure: dict, layers: dict[str, dict]) -> Path:
    """``structure`` with each layer ``X.weight`` of ``layers`` stored as ComfyUI I8 + weight_scale + comfy_quant."""
    tensors, blobs = {}, {}
    for name, (dtype, shape) in structure.items():
        stem = name.removesuffix(".weight")
        if stem in layers:
            blob = json.dumps(layers[stem]).encode()
            tensors[name] = ("I8", shape)
            tensors[f"{stem}.weight_scale"] = ("F32", [shape[0], 1])
            tensors[f"{stem}.comfy_quant"] = ("U8", [len(blob)])
            blobs[f"{stem}.comfy_quant"] = blob
        else:
            tensors[name] = (dtype, shape)
    write_safetensors(path, tensors)
    header = read_safetensors_header(path)
    data = bytearray(path.read_bytes())
    for name, blob in blobs.items():
        start = 8 + header.header_bytes + header.tensors[name].start
        data[start : start + len(blob)] = blob
    path.write_bytes(bytes(data))
    return path


def test_comfy_int8_overrides_are_selected_and_their_format_is_part_of_the_identity(site) -> None:
    default_id = select_bundle(site.settings, "ltx").bundle_id
    write_comfy(site.slot("transformer") / "t-int8.safetensors", STRUCTURES["transformer"],
                {"model.diffusion_model.block.0.attn1.to_q": INT8_CONVROT})  # fmt: skip
    write_comfy(site.slot("text_encoder") / "te-int8.safetensors", STRUCTURES["text_encoder"],
                {"model.layers.0.self_attn.q_proj": INT8_CONVROT})  # fmt: skip
    gpu = select_bundle(site.settings, "ltx")
    for slot in ("transformer", "text_encoder"):
        report = _report(gpu, slot)
        assert report.status == "selected" and report.format == "comfy int8_tensorwise convrot g256", report.reason
        assert report.to_json()["format"] == "comfy int8_tensorwise convrot g256"
    over = {f.role: f for f in gpu.identity if f.source == "override"}
    assert set(over) == {ROLE["transformer"], ROLE["text_encoder"]}
    for f in over.values():
        assert f.decoded and set(f.weight_format.decodes) <= set(STRUCTURES["transformer"]) | set(STRUCTURES["text_encoder"])
        assert f.to_json()["format"] == "comfy int8_tensorwise convrot g256" and f.to_json()["decoder"] == "1"
        assert f.identity_entry()[-2:] == ["comfy int8_tensorwise convrot g256", "decoder 1"]
    assert gpu.bundle_id != default_id and select_bundle(site.settings, "ltx").bundle_id == gpu.bundle_id
    # The descriptor and the decoder version are inputs of the id: another decoder, another bundle.
    other = [dataclasses.replace(f, format="comfy other") if f.decoded else f for f in gpu.identity]
    assert ov.compute_bundle_id(gpu.label, gpu.revision, other, gpu.identity_extra) != gpu.bundle_id
    # Default files (and overrides read as stored) keep the five-field identity, so default ids do not move.
    assert all(f.identity_entry() == [f.role, f.source, f.ref, f.bytes, f.sha256] for f in gpu.identity if not f.decoded)
    assert {f.to_json()["format"] for f in gpu.identity if not f.decoded} == {"native"}


@pytest.mark.parametrize(
    ("slot", "make", "reason"),
    [
        ("video_vae", lambda d: [write_safetensors(d / "a.safetensors", STRUCTURES["video_vae"]),
                                 write_safetensors(d / "b.safetensors", STRUCTURES["video_vae"])], "ambiguous: 2 model files"),
        ("video_vae", lambda d: (d / "manifest.toml").write_text('base_model = "x"\n'), "ambiguous: no model file"),
        ("video_vae", lambda d: write_safetensors(d / "audio.safetensors", STRUCTURES["audio_vae"]),
         "belongs in the audio_vae slot"),
        ("transformer", lambda d: write_model(d / "gemma.gguf"), "is a GGUF file"),
        ("transformer", lambda d: write_model(d / "gemma.gguf"), "GGUF weights are not supported yet"),
        ("transformer", lambda d: write_comfy(d / "nvfp4.safetensors", STRUCTURES["transformer"], {
            "model.diffusion_model.block.0.attn1.to_q": {"format": "nvfp4"}}),
         "uses an unsupported weight format: model.diffusion_model.block.0.attn1.to_q: ComfyUI quantization format "
         "'nvfp4' is not supported"),
        ("text_encoder", lambda d: write_comfy(d / "g64.safetensors", STRUCTURES["text_encoder"], {
            "model.layers.0.self_attn.q_proj": {**INT8_CONVROT, "convrot_groupsize": 64}}), "group size 64 is not supported"),
        ("video_vae", lambda d: write_safetensors(d / "f16.safetensors", {
            name: ("F16", shape) for name, (_, shape) in STRUCTURES["video_vae"].items()}),
         "f16.safetensors is F16 cast to BF16; the video vae slot takes the default's own dtypes"),
        ("transformer", lambda d: write_safetensors(d / "int8.safetensors", {
            **STRUCTURES["transformer"], "model.diffusion_model.block.0.w": ("I8", [4, 4])}),
         "(I8 without a decoder) does not match the transformer of the locked recipe: 1 tensor(s) have dtype I8 where the recipe's checkpoint has BF16 (integer tensors without a ComfyUI comfy_quant layer config)"),
        ("transformer", lambda d: write_safetensors(d / "comfy.safetensors", {
            **STRUCTURES["transformer"], "model.diffusion_model.block.0.w_scale": ("F32", [1])}), "unsupported weight format: 1 scale/config tensor(s) of no supported format"),
        ("transformer", lambda d: write_safetensors(d / "extra.safetensors", {
            **STRUCTURES["transformer"], "model.diffusion_model.block.0.extra": ("F32", [1])}), "1 unexpected tensor(s)"),
        ("spatial_upscaler", lambda d: write_safetensors(d / "up.safetensors", {
            "initial_conv.weight": ("BF16", [2, 4]), "final_conv.weight": ("BF16", [2, 2])}), "another shape"),
        ("text_encoder", lambda d: (d / "enc.safetensors").write_bytes(b"not a checkpoint"), "is not a safetensors checkpoint"),
        ("audio_vae", lambda d: write_safetensors(d / "vae.safetensors.part", STRUCTURES["audio_vae"]), "unfinished download"),
        ("audio_vae", lambda d: (d / "sub").mkdir(), "contains folder(s) sub"),
        ("video_vae", lambda d: [write_safetensors(d / "v.safetensors", STRUCTURES["video_vae"]),
                                 (d / "manifest.toml").write_text('recipe_id = "dev-recipe"\n')], "declares recipe 'dev-recipe'"),
        ("video_vae", lambda d: [write_safetensors(d / "v.safetensors", STRUCTURES["video_vae"]),
                                 (d / "manifest.toml").write_text('base_modle = "typo"\n')], "unknown key(s) base_modle"),
        ("video_vae", lambda d: [write_safetensors(d / "v.safetensors", STRUCTURES["video_vae"]),
                                 (d / "manifest.toml").write_text("not = [toml")], "not valid TOML"),
    ],  # fmt: skip
)
def test_incompatible_partial_or_ambiguous_ltx_overrides_are_rejected(site, slot, make, reason) -> None:
    default_id = select_bundle(site.settings, "ltx").bundle_id
    make(site.slot(slot))
    gpu = select_bundle(site.settings, "ltx")
    report = _report(gpu, slot)
    assert report.status == "rejected" and reason in report.reason, report.reason
    assert gpu.bundle_id == default_id and gpu.files[ROLE[slot]] == site.default(slot)  # the default is kept


def test_a_truncated_ltx_override_is_rejected(site) -> None:
    vae = write_safetensors(site.slot("video_vae") / "v.safetensors", STRUCTURES["video_vae"])
    os.truncate(vae, vae.stat().st_size - 3)
    report = _report(select_bundle(site.settings, "ltx"), "video_vae")
    assert report.status == "rejected" and "truncated or partial" in report.reason


def test_unknown_slot_folders_and_loose_files_are_reported_never_adopted(site) -> None:
    write_safetensors(site.slot("vae") / "v.safetensors", STRUCTURES["video_vae"])
    (site.overrides / "model.gguf").write_bytes(b"GGUF")
    gpu, director = select_bundle(site.settings, "ltx"), select_bundle(site.settings, "director")
    assert gpu.source == director.source == "default"
    unassigned = launch_report(director, gpu, site.settings)["unassigned"]
    assert [(u["slot"], u["status"]) for u in unassigned] == [("model.gguf", "rejected"), ("vae", "rejected")]
    assert "unknown slot folder 'vae'" in unassigned[1]["reason"]


# --- LoRA -------------------------------------------------------------------------------------------


def test_a_loose_file_that_is_no_usable_lora_loads_nothing(site) -> None:
    """Since post-S13 L1a a .safetensors may sit directly in lora\\ (tests/unit/test_lora_detection.py); one that
    does not bind to the transformer and a loose manifest.toml are reported, never loaded."""
    default_id = select_bundle(site.settings, "ltx").bundle_id
    lora = site.slot("lora")
    write_safetensors(lora / "edit.safetensors", {"diffusion_model.block.0.lora_A.weight": ("BF16", [2, 4]),
                                                   "diffusion_model.block.0.lora_B.weight": ("BF16", [4, 2])})  # fmt: skip
    (lora / "manifest.toml").write_text('base_model = "x"\nstrength = 0.8\nkind = "identity"\n', encoding="utf-8")
    gpu = select_bundle(site.settings, "ltx")
    reports = {r.slot: r for r in gpu.slots}
    assert reports["lora/edit.safetensors"].status == "rejected"
    assert "do not bind to a transformer weight" in reports["lora/edit.safetensors"].reason
    assert "is not a LoRA" in reports["lora/manifest.toml"].reason
    assert gpu.loras == () and gpu.bundle_id == default_id and all(f.source == "default" for f in gpu.identity)


# --- director slot -------------------------------------------------------------------------------


def _director_pair(site, model=None, mmproj=None):
    d = site.slot("director")
    (model or write_model)(d / "model.gguf")
    (mmproj or write_mmproj)(d / "mmproj.gguf")
    return d


def test_a_valid_director_pair_is_selected_with_a_new_bundle_id(site) -> None:
    default_id = select_bundle(site.settings, "director").bundle_id
    d = _director_pair(site, model=lambda p: write_model(p, general__type=None, **{"general.name": (8, "my-tune")}))
    (d / "manifest.toml").write_text(
        'family = "gemma4-e2b"\nbase_model = "google/gemma-4-E2B-it"\nmodel_format = "gguf"\n'
        'modalities = ["text", "image"]\nprojector_source = "org/repo@abc"\nquantization = "Q4_K_M"\n',
        encoding="utf-8",
    )
    director = select_bundle(site.settings, "director")
    report = _report(director, "director")
    assert report.status == "selected" and report.manifest["family"] == "gemma4-e2b"
    assert director.bundle_id != default_id and director.source == "override"
    assert director.files[DIRECTOR.files[0]] == d / "model.gguf" and director.files[DIRECTOR.files[1]] == d / "mmproj.gguf"
    assert sorted(f.ref for f in director.identity) == ["overrides/director/mmproj.gguf", "overrides/director/model.gguf"]


@pytest.mark.parametrize(
    ("files", "reason"),
    [
        ({"model.gguf": lambda p: write_mmproj(p), "mmproj.gguf": write_mmproj}, "is a projector (mmproj)"),
        ({"model.gguf": write_model}, "partial: mmproj.gguf missing"),
        ({"model.gguf": write_model, "mmproj.gguf": write_mmproj, "extra.gguf": write_model}, "unexpected file(s) extra.gguf"),
        ({"model.gguf": lambda p: write_model(p, general__architecture=(8, "llama")), "mmproj.gguf": write_mmproj},
         "architecture 'llama'"),
        ({"model.gguf": lambda p: write_model(p, gemma4__block_count=(4, 42)), "mmproj.gguf": write_mmproj},
         "not E2B-compatible: gemma4.block_count is 42"),
        ({"model.gguf": lambda p: write_model(p, tokenizer__chat_template=None), "mmproj.gguf": write_mmproj},
         "no chat template"),
        ({"model.gguf": lambda p: write_model(p, **{"tokenizer.ggml.tokens": (9, (8, ["a"] * 99))}),
          "mmproj.gguf": write_mmproj}, "vocabulary of 99 tokens"),
        ({"model.gguf": write_model, "mmproj.gguf": lambda p: write_mmproj(p, clip__has_vision_encoder=(7, False))},
         "no vision encoder"),
        ({"model.gguf": write_model, "mmproj.gguf": lambda p: write_mmproj(p, clip__vision__projection_dim=(4, 2048))},
         "projector and model do not match"),
        ({"model.gguf": write_model, "mmproj.gguf": lambda p: write_mmproj(p, clip__vision__projector_type=(8, "gemma3"))},
         "clip.vision.projector_type is 'gemma3'"),
        ({"model.gguf": lambda p: write_model(p, cut=64), "mmproj.gguf": write_mmproj}, "truncated or partial"),
        ({"model.gguf": lambda p: write_safetensors(p, STRUCTURES["video_vae"]), "mmproj.gguf": write_mmproj},
         "model.gguf is not a GGUF file"),
        ({"model.gguf": write_model, "mmproj.gguf": write_mmproj,
          "manifest.toml": lambda p: p.write_text('family = "gemma3-4b"\n')}, "family 'gemma3-4b'"),
        ({"model.gguf": write_model, "mmproj.gguf": write_mmproj,
          "manifest.toml": lambda p: p.write_text('modalities = ["text"]\n')}, "must include 'text' and 'image'"),
    ],  # fmt: skip
)
def test_incompatible_partial_or_ambiguous_director_overrides_are_rejected(site, files, reason) -> None:
    default = select_bundle(site.settings, "director")
    d = site.slot("director")
    for name, make in files.items():
        make(d / name)
    director = select_bundle(site.settings, "director")
    report = _report(director, "director")
    assert report.status == "rejected" and reason in report.reason, report.reason
    assert director.bundle_id == default.bundle_id and director.files == default.files


# --- hash cache --------------------------------------------------------------------------------


def test_override_hashes_are_cached_by_path_size_and_mtime(site, monkeypatch) -> None:
    calls: list[str] = []
    real = ov.sha256_file

    def counting(path):
        calls.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(ov, "sha256_file", counting)
    vae = write_safetensors(site.slot("video_vae") / "v.safetensors", STRUCTURES["video_vae"], fill=3)
    first = select_bundle(site.settings, "ltx").bundle_id
    assert calls == ["v.safetensors"]
    cache = json.loads((site.settings.cache_dir / "model-hashes.json").read_text(encoding="utf-8"))
    (entry,) = cache["files"].values()
    assert entry["bytes"] == vae.stat().st_size and entry["sha256"] == hashlib.sha256(vae.read_bytes()).hexdigest()
    assert select_bundle(site.settings, "ltx").bundle_id == first and calls == ["v.safetensors"]  # restart: no rehash
    write_safetensors(vae, STRUCTURES["video_vae"], fill=9)  # same size, new content and mtime
    st = vae.stat()
    os.utime(vae, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    second = select_bundle(site.settings, "ltx").bundle_id
    assert calls == ["v.safetensors", "v.safetensors"] and second != first


# --- director startup validation and fallback ------------------------------------------------------


class FakeServer:
    """Stands in for LlamaServer: fails the real-image probe for the files in ``failing``."""

    started: list = []

    def __init__(self, cfg, failing=()):
        self.cfg = cfg
        self.failing = failing
        self.multimodal = None
        self.alive = False
        self.pid = None
        self.restarts = 0

    def start(self):
        FakeServer.started.append(self.cfg)
        if any(Path(self.cfg.model) == Path(f) for f in self.failing):
            raise LlamaServerError("director multimodal validation failed: image probe answered incorrectly")
        self.multimodal = MultimodalValidation(True, "image probe answered correctly", self.cfg.model_alias, "Red")
        self.alive, self.pid = True, 4242

    def stop(self):
        self.alive = False


def _start(site, failing=()):
    from i_am_the_director_now.steering.director import start_director_service

    FakeServer.started = []
    return start_director_service(
        site.settings, server_exe=site.settings.repo_root / "llama-server.exe", server_factory=lambda cfg: FakeServer(cfg, failing)
    )


def test_a_validated_director_override_runs(site) -> None:
    d = _director_pair(site)
    service = _start(site)
    assert service.selection.source == "override" and service.fallback_reason is None
    assert FakeServer.started[0].model == d / "model.gguf" and FakeServer.started[0].model_alias == service.director.bundle_id
    status = service.status()
    assert status.bundle_source == "override" and status.bundle_id == service.selection.bundle_id


def test_a_director_override_failing_its_real_validation_falls_back_to_the_default(site) -> None:
    default = select_bundle(site.settings, "director")
    d = _director_pair(site)
    service = _start(site, failing=(d / "model.gguf",))
    assert [Path(c.model) for c in FakeServer.started] == [d / "model.gguf", default.files[DIRECTOR.files[0]]]
    assert service.director.bundle_id == default.bundle_id and service.selection.source == "default"
    assert "failed its startup validation" in service.fallback_reason and "image probe" in service.fallback_reason
    (slot,) = service.selection.slots
    assert slot.slot == "director" and slot.status == "rejected" and slot.reason == service.fallback_reason
    status = service.status()
    assert status.bundle_source == "default" and status.fallback_reason == service.fallback_reason
    report = launch_report(service.selection, select_bundle(site.settings, "ltx"), site.settings,
                           director_fallback=service.fallback_reason)  # fmt: skip
    assert report["director"]["bundle_id"] == default.bundle_id
    assert report["director"]["slots"][0]["status"] == "rejected"


def test_a_failing_default_director_is_not_masked(site) -> None:
    default = select_bundle(site.settings, "director")
    with pytest.raises(LlamaServerError):
        _start(site, failing=(default.files[DIRECTOR.files[0]],))
    assert len(FakeServer.started) == 1  # no override, nothing to fall back from


# --- worker generation semantics ---------------------------------------------------------------


def test_the_worker_refuses_a_bundle_that_changed_after_launch(site, monkeypatch) -> None:
    from i_am_the_director_now.inference import worker
    from i_am_the_director_now.inference.client import pinned_bundle_probe
    from i_am_the_director_now.inference.engine import StartupFailure

    monkeypatch.setattr("i_am_the_director_now.settings.load_settings", lambda: site.settings)
    launch_id = select_bundle(site.settings, "ltx").bundle_id
    probe = pinned_bundle_probe(launch_id)  # what every worker generation of this launch is told
    assert worker.verify_ltx_bundle(probe()).bundle_id == launch_id
    write_safetensors(site.slot("video_vae") / "v.safetensors", STRUCTURES["video_vae"], fill=5)  # dropped mid-session
    assert probe() == launch_id  # the running app never re-reads overrides
    with pytest.raises(StartupFailure, match="restart the app to adopt them"):
        worker.verify_ltx_bundle(probe())
    adopted = select_bundle(site.settings, "ltx")  # the next launch adopts it deliberately
    assert adopted.bundle_id != launch_id and worker.verify_ltx_bundle(adopted.bundle_id).source == "override"


# --- records -------------------------------------------------------------------------------------


def _roots(tmp_path) -> MediaRoots:
    return MediaRoots(tmp_path / "uploads", tmp_path / "staging", tmp_path / "published")


def test_launches_are_recorded_and_the_newest_is_the_last_known_good(tmp_path) -> None:
    db = tmp_path / "state.sqlite3"
    conn = sqlite3.connect(db, isolation_level=None)
    migrate(conn, db, MIGRATIONS[:1])  # an S10 database
    conn.close()
    store = SqliteSceneStore.open(db, _roots(tmp_path))
    try:
        assert store.migration.applied == tuple(range(2, MIGRATIONS[-1].version + 1)) and store.migration.backup is not None  # upgraded with a backup
        assert store.last_model_launch() is None
        first = store.record_model_launch("director@aaaaaaaaaaaa", "ltx25-distilled@bbbbbbbbbbbb", {"gpu": {"slots": []}})
        second = store.record_model_launch("director@cccccccccccc", "ltx25-distilled@bbbbbbbbbbbb", {"x": 1})
        last = store.last_model_launch()
        assert second == first + 1 and last["launch_id"] == second
        assert (last["director_bundle_id"], last["gpu_bundle_id"], last["report"]) == (
            "director@cccccccccccc", "ltx25-distilled@bbbbbbbbbbbb", {"x": 1})  # fmt: skip
    finally:
        store.close()


# --- IATDN_DISABLE_OVERRIDES ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, set()), ("", set()), ("0", set()), (" false ", set()), ("FALSE", set()),
        ("1", set(ov.SLOTS)), ("true", set(ov.SLOTS)), ("All", set(ov.SLOTS)),
        ("director", {"director"}), ("Transformer, text_encoder", {"transformer", "text_encoder"}),
        (" lora ,video_vae", {"lora", "video_vae"}),
    ],
)  # fmt: skip
def test_disable_overrides_values_are_parsed(value, expected) -> None:
    env = {} if value is None else {ov.DISABLE_ENV: value}
    assert ov.disabled_slots(env) == expected


@pytest.mark.parametrize("value", ["directr", "yes", "director,", "director,,lora", ",", "all,director", "2"])
def test_an_unknown_disable_overrides_value_is_an_error_naming_the_slots(value) -> None:
    with pytest.raises(ov.OverrideSettingError) as err:
        ov.disabled_slots({ov.DISABLE_ENV: value})
    message = str(err.value)
    assert message.startswith(f"IATDN_DISABLE_OVERRIDES={value!r}") and ", ".join(ov.SLOTS) in message


def test_disabled_slots_select_exactly_the_default_and_report_disabled_without_reading(site, monkeypatch) -> None:
    default_gpu, default_director = select_bundle(site.settings, "ltx"), select_bundle(site.settings, "director")
    vae = write_safetensors(site.slot("video_vae") / "v.safetensors", STRUCTURES["video_vae"], fill=5)
    _director_pair(site)
    overridden_gpu = select_bundle(site.settings, "ltx")
    assert overridden_gpu.source == "override" and select_bundle(site.settings, "director").source == "override"

    opened: list[Path] = []
    monkeypatch.setattr(ov, "sha256_file", lambda p: opened.append(p) or "0" * 64)
    monkeypatch.setattr(ov, "read_gguf_header", lambda p: opened.append(p))
    monkeypatch.setattr(ov, "read_safetensors_header", lambda p: opened.append(p))
    monkeypatch.setattr(ov, "sniff", lambda p: opened.append(p))
    (site.settings.cache_dir / "model-hashes.json").unlink()  # a cached hash would hide a read
    monkeypatch.setenv(ov.DISABLE_ENV, "all")
    gpu, director = select_bundle(site.settings, "ltx"), select_bundle(site.settings, "director")
    assert opened == []  # neither hashed nor opened
    assert gpu.bundle_id == default_gpu.bundle_id and director.bundle_id == default_director.bundle_id
    assert gpu.identity == default_gpu.identity and director.source == "default"
    (vae_report,) = gpu.slots
    assert (vae_report.slot, vae_report.status, vae_report.files, vae_report.reason) == (
        "video_vae", "disabled", ("v.safetensors",), "disabled by IATDN_DISABLE_OVERRIDES")  # fmt: skip
    assert director.slots[0].to_json() == {"slot": "director", "status": "disabled",
                                           "files": ["mmproj.gguf", "model.gguf"],
                                           "reason": "disabled by IATDN_DISABLE_OVERRIDES"}  # fmt: skip
    assert vae.is_file()  # the files stay in place

    monkeypatch.undo()  # real readers again
    monkeypatch.setenv(ov.DISABLE_ENV, "director")  # one slot: the LTX override is still used
    assert select_bundle(site.settings, "ltx").slots[0].status == "selected"
    assert select_bundle(site.settings, "director").bundle_id == default_director.bundle_id
    partial = select_bundle(site.settings, "ltx", disabled=frozenset({"text_encoder"}))  # an empty slot: no report
    assert [r.slot for r in partial.slots] == ["video_vae"]
    monkeypatch.setenv(ov.DISABLE_ENV, "vae")
    with pytest.raises(ov.OverrideSettingError):
        select_bundle(site.settings, "ltx")


def test_the_worker_sees_the_slots_the_app_disabled(site, monkeypatch) -> None:
    from i_am_the_director_now.inference import worker
    from i_am_the_director_now.inference.client import WorkerConfig, worker_environment

    monkeypatch.setattr("i_am_the_director_now.settings.load_settings", lambda: site.settings)
    write_safetensors(site.slot("video_vae") / "v.safetensors", STRUCTURES["video_vae"], fill=5)
    launch = select_bundle(site.settings, "ltx", disabled=frozenset(ov.SLOTS))
    cfg = WorkerConfig(allow_roots=(site.settings.media_dir,), cwd=site.settings.local_dir,
                       extra_env=((ov.DISABLE_ENV, ov.disabled_setting(frozenset(ov.SLOTS))),))  # fmt: skip
    monkeypatch.setenv(ov.DISABLE_ENV, "0")  # whatever the app's own environment says later
    env = worker_environment(cfg)
    assert env[ov.DISABLE_ENV] == ",".join(ov.SLOTS)
    for key in [k for k in os.environ if k.upper() == ov.DISABLE_ENV]:
        monkeypatch.delenv(key)
    monkeypatch.setenv(ov.DISABLE_ENV, env[ov.DISABLE_ENV])  # the worker process's environment
    assert worker.verify_ltx_bundle(launch.bundle_id).source == "default"
    assert ov.disabled_setting(frozenset()) == "" and ov.disabled_slots({ov.DISABLE_ENV: ""}) == frozenset()


# --- the official transformer is the default (Owner decision 2026-11-23) ---------------------------------------------


def _remix_and_text_encoder(site: Site) -> None:
    write_safetensors(site.slot("transformer") / "remix.safetensors", STRUCTURES["transformer"], fill=7)
    write_safetensors(site.slot("text_encoder") / "te.safetensors", STRUCTURES["text_encoder"], fill=3)


def test_the_official_transformer_is_the_default_and_the_text_encoder_override_stays(site, monkeypatch) -> None:
    _remix_and_text_encoder(site)
    opted = select_bundle(site.settings, "ltx")  # the fixture opted in: both overrides
    assert {_report(opted, s).status for s in ("transformer", "text_encoder")} == {"selected"}
    monkeypatch.delenv(ov.TRANSFORMER_OPT_IN_ENV)
    opened: list[Path] = []
    real_sha = ov.sha256_file
    monkeypatch.setattr(ov, "sha256_file", lambda p: opened.append(Path(p)) or real_sha(p))
    (site.settings.cache_dir / "model-hashes.json").unlink()  # a cached hash would hide a read
    gpu = select_bundle(site.settings, "ltx")
    report = _report(gpu, "transformer")
    assert (report.status, report.files, report.reason) == ("disabled", ("remix.safetensors",), ov.NOT_OPTED_IN_REASON)
    assert "IATDN_USE_TRANSFORMER_OVERRIDE=1" in report.reason
    assert _report(gpu, "text_encoder").status == "selected"  # the Owner named only the transformer
    by_role = {f.role: f for f in gpu.identity}
    assert by_role[ROLE["transformer"]].source == "default" and by_role[ROLE["text_encoder"]].source == "override"
    assert all("transformer" not in p.parts for p in opened)  # the remix is neither hashed nor opened
    # Exactly the bundle of a launch whose transformer slot is empty.
    shutil.rmtree(site.slot("transformer"))
    assert select_bundle(site.settings, "ltx").bundle_id == gpu.bundle_id
    assert gpu.bundle_id != opted.bundle_id
    # Explicit arguments win over the environment.
    _remix_and_text_encoder(site)
    assert select_bundle(site.settings, "ltx", transformer_override=True).bundle_id == opted.bundle_id
    monkeypatch.setenv(ov.TRANSFORMER_OPT_IN_ENV, "1")
    assert select_bundle(site.settings, "ltx", transformer_override=False).bundle_id == gpu.bundle_id
    assert select_bundle(site.settings, "director").bundle_id  # the director bundle has no transformer slot


def test_the_official_transformer_is_the_default_so_ingredients_differs_only_by_its_lora(site, monkeypatch) -> None:
    """Post-S13 I8 on the new default: the Ingredients bundle (official transformer) and the default bundle are the
    same files; without a reference-sheet LoRA fused they are the same bundle, so an I8 switch has nothing to do."""
    _remix_and_text_encoder(site)
    monkeypatch.delenv(ov.TRANSFORMER_OPT_IN_ENV)
    default = select_bundle(site.settings, "ltx")
    official = select_bundle(site.settings, "ltx", official_transformer=True)
    assert official.bundle_id == default.bundle_id and official.identity == default.identity
    monkeypatch.setenv(ov.TRANSFORMER_OPT_IN_ENV, "1")  # opted in: the remix is the default, Ingredients is not
    remix = select_bundle(site.settings, "ltx")
    official = select_bundle(site.settings, "ltx", official_transformer=True)
    assert official.bundle_id == default.bundle_id != remix.bundle_id
    assert _report(official, "transformer").reason == ov.OFFICIAL_REASON
    monkeypatch.setenv(ov.DISABLE_ENV, "transformer")  # the test switch keeps its own reason
    official = select_bundle(site.settings, "ltx", official_transformer=True)
    assert _report(official, "transformer").reason == ov.DISABLED_REASON


@pytest.mark.parametrize("value, expected", [
    (None, False), ("", False), ("0", False), ("false", False), ("Off", False), ("no", False),
    ("1", True), ("true", True), (" ON ", True), ("yes", True)])  # fmt: skip
def test_the_transformer_override_opt_in_values(value, expected) -> None:
    env = {} if value is None else {ov.TRANSFORMER_OPT_IN_ENV: value}
    assert ov.transformer_override_opted_in(env) is expected
    assert ov.opt_in_setting(expected) == ("1" if expected else "0")


def test_a_mistyped_transformer_opt_in_stops_the_selection(site, monkeypatch) -> None:
    with pytest.raises(ov.OverrideSettingError, match="IATDN_USE_TRANSFORMER_OVERRIDE='remix'"):
        ov.transformer_override_opted_in({ov.TRANSFORMER_OPT_IN_ENV: "remix"})
    monkeypatch.setenv(ov.TRANSFORMER_OPT_IN_ENV, "remix")
    with pytest.raises(ov.OverrideSettingError):
        select_bundle(site.settings, "ltx")


def test_the_worker_sees_the_transformer_choice_the_app_made(site, monkeypatch) -> None:
    from i_am_the_director_now.inference import worker
    from i_am_the_director_now.inference.client import WorkerConfig, worker_environment

    monkeypatch.setattr("i_am_the_director_now.settings.load_settings", lambda: site.settings)
    _remix_and_text_encoder(site)
    monkeypatch.delenv(ov.TRANSFORMER_OPT_IN_ENV)
    launch = select_bundle(site.settings, "ltx")
    cfg = WorkerConfig(allow_roots=(site.settings.media_dir,), cwd=site.settings.local_dir,
                       extra_env=((ov.TRANSFORMER_OPT_IN_ENV, ov.opt_in_setting(False)),))  # fmt: skip
    monkeypatch.setenv(ov.TRANSFORMER_OPT_IN_ENV, "1")  # whatever the app's own environment says later
    env = worker_environment(cfg)
    assert env[ov.TRANSFORMER_OPT_IN_ENV] == "0"
    monkeypatch.setenv(ov.TRANSFORMER_OPT_IN_ENV, env[ov.TRANSFORMER_OPT_IN_ENV])  # the worker process's environment
    assert worker.verify_ltx_bundle(launch.bundle_id).bundle_id == launch.bundle_id


def test_the_launch_hands_its_selection_switches_to_the_worker(tmp_path) -> None:
    from i_am_the_director_now.domain.runtime import with_selection_env
    from i_am_the_director_now.inference.client import WorkerConfig

    cfg = WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path,
                       extra_env=(("A", "1"), (ov.DISABLE_ENV, "all"), (ov.TRANSFORMER_OPT_IN_ENV, "1")))  # fmt: skip
    env = dict(with_selection_env(cfg, frozenset({"director"}), False).extra_env)
    assert env == {"A": "1", ov.DISABLE_ENV: "director", ov.TRANSFORMER_OPT_IN_ENV: "0"}
    assert dict(with_selection_env(cfg, frozenset(), True).extra_env)[ov.TRANSFORMER_OPT_IN_ENV] == "1"
