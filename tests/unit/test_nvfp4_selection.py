"""S14: NVFP4 transformers in the selection: detected per candidate (plain words), adopted only when picked while
another candidate is usable, refused outside the transformer slot, and their LoRAs (actor LoRAs included) applied at
run time in the bundle identity. The FP8 default selection and its id stay as they were. Tiny synthetic headers."""

from __future__ import annotations

import json

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models import overrides as ov
from i_am_the_director_now.models.resolver import select_bundle

from . import test_lora_slot as tls
from . import test_model_overrides as tmo
from .test_lora_slot import GOOD, add_lora, site  # noqa: F401 - the fixture

TRANSFORMER = tls.TRANSFORMER
KEPT = "model.diffusion_model.transformer_blocks.0.attn1.to_q"
HEADER = {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": {KEPT: {"format": "nvfp4"}}}),
          **tls.CONNECTOR_CONFIG}  # fmt: skip


def nvfp4_transformer(path, *, comfy_blob: bool = False):
    """The default transformer with to_q of block 0 in NVFP4 (the official layout: configured in the header)."""
    tensors = dict(TRANSFORMER)
    tensors[KEPT + ".weight"] = ("U8", [64, 16])
    tensors[KEPT + ".weight_scale"] = ("F8_E4M3", [128, 4])
    tensors[KEPT + ".weight_scale_2"] = ("F32", [])
    tensors[KEPT + ".input_scale"] = ("F32", [])
    return tmo.write_safetensors(path, tensors, metadata=HEADER)


def report(bundle, slot="transformer"):
    return next(r for r in bundle.slots if r.slot == slot and r.status != ov.DISABLED)


def test_nvfp4_is_offered_but_adopted_only_when_picked_while_another_candidate_works(site) -> None:  # noqa: F811
    default = select_bundle(site.settings, "ltx")
    slot = site.slot("transformer")
    nvfp4_transformer(slot / "a-nvfp4.safetensors")  # first by name: before S14 it was refused, so b- was used
    tmo.write_safetensors(slot / "b-plain.safetensors", TRANSFORMER, fill=1, metadata=tls.CONNECTOR_CONFIG)
    unpicked = select_bundle(site.settings, "ltx")
    r = report(unpicked)
    # W39: the official file is offered too, tried after the 4-bit one (where the chain ended before)
    assert r.chosen == "b-plain.safetensors" and r.candidates[-2:] == ("a-nvfp4.safetensors",
                                                                      "ltx-2.5-22b-distilled-transformer-bf16.safetensors")
    formats = dict(r.formats)
    assert formats["a-nvfp4.safetensors"].startswith("NVFP4 4-bit (configured in the file header")
    assert formats["b-plain.safetensors"] == "read as stored (BF16/F32)"
    picked = select_bundle(site.settings, "ltx", picks={"transformer": "a-nvfp4.safetensors"})
    files = {f.role: f for f in picked.identity}
    transformer = files[ov.LTX_SLOTS["transformer"]]
    assert report(picked).chosen == "a-nvfp4.safetensors" and transformer.format == "comfy nvfp4 (header config)"
    assert transformer.weight_format.kept == (KEPT + ".weight",)
    assert picked.bundle_id not in (default.bundle_id, unpicked.bundle_id)
    assert report(picked).to_json()["formats"]["a-nvfp4.safetensors"] == formats["a-nvfp4.safetensors"]


def test_an_nvfp4_file_alone_in_the_slot_is_used_without_a_pick(site) -> None:  # noqa: F811
    nvfp4_transformer(site.slot("transformer") / "only.safetensors")
    bundle = select_bundle(site.settings, "ltx")
    assert report(bundle).format == "comfy nvfp4 (header config)" and bundle.source == "override"


def test_loras_on_an_nvfp4_transformer_are_applied_at_run_time_actor_loras_too(site) -> None:  # noqa: F811
    add_lora(site, "me", GOOD)  # an identity (actor) LoRA: fused per segment cast
    fp8 = select_bundle(site.settings, "ltx", cast_loras=["me"])
    assert [x.fuse_rule for x in fp8.loras] == [recipe.LORA_FUSE_RULE]  # today's path keeps its fuse rule
    nvfp4_transformer(site.slot("transformer") / "n.safetensors")
    bundle = select_bundle(site.settings, "ltx", cast_loras=["me"])
    assert [x.fuse_rule for x in bundle.loras] == [recipe.LORA_RUNTIME_RULE]
    assert [x.fuse_rule for x in bundle.cast_loras] == [recipe.LORA_RUNTIME_RULE]
    assert bundle.to_json()["loras"][0]["fuse_rule"] == recipe.LORA_RUNTIME_RULE


def test_nvfp4_is_refused_in_the_text_encoder_slot(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    site = tmo.Site(tmp_path / "clone")
    structure = dict(tmo.STRUCTURES["text_encoder"])
    stem = "model.layers.0.self_attn.q_proj"
    structure[stem + ".weight"] = ("U8", [2, 128])
    structure[stem + ".weight_scale"] = ("F8_E4M3", [128, 16])
    structure[stem + ".weight_scale_2"] = ("F32", [])
    tmo.write_safetensors(site.slot("text_encoder") / "te.safetensors", structure,
                          metadata={"_quantization_metadata": json.dumps({"layers": {stem: {"format": "nvfp4"}}})})  # fmt: skip
    bundle = select_bundle(site.settings, "ltx")
    r = next(x for x in bundle.slots if x.slot == "text_encoder")
    assert r.status == ov.REJECTED and "NVFP4 layers are read in the transformer slot only" in r.reason
