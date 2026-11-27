"""Launch-time LoRAs (I3): the LoRA slot, header-only validation, refusals, limits and bundle identity.

Every file is a tiny synthetic safetensors written by the test (headers matter, values do not).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models import lora as ml
from i_am_the_director_now.models import overrides as ov
from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.models.resolver import launch_report, select_bundle

from . import test_model_overrides as tmo

# The synthetic default transformer: two blocks of linears, a resident linear, a norm, a connector.
TRANSFORMER = {
    "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight": ("BF16", [64, 32]),
    "model.diffusion_model.transformer_blocks.0.attn1.to_q.bias": ("BF16", [64]),
    "model.diffusion_model.transformer_blocks.0.attn1.to_k.weight": ("BF16", [64, 32]),
    "model.diffusion_model.transformer_blocks.0.attn1.q_norm.weight": ("BF16", [64]),
    "model.diffusion_model.transformer_blocks.0.ff.net.0.proj.weight": ("BF16", [128, 32]),
    "model.diffusion_model.transformer_blocks.1.attn1.to_q.weight": ("BF16", [64, 32]),
    "model.diffusion_model.proj_out.weight": ("BF16", [16, 32]),
    "model.diffusion_model.scale_shift_table": ("F32", [2, 32]),
    "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight": ("BF16", [32, 32]),
}
CONNECTOR_CONFIG = {"config": json.dumps({"transformer": {"use_embeddings_connector": True}})}


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setitem(tmo.STRUCTURES, "transformer", TRANSFORMER)
    monkeypatch.delenv(ml.LORA_DIR_ENV, raising=False)
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    write = tmo.write_safetensors  # the default transformer carries the real checkpoint's connector config
    with monkeypatch.context() as m:
        m.setattr(tmo, "write_safetensors", lambda path, tensors, fill=0, metadata=None: write(
            path, tensors, fill, metadata or CONNECTOR_CONFIG))  # fmt: skip
        return tmo.Site(tmp_path / "clone")


def pair(module: str, rank: int = 4, out: int = 64, inp: int = 32, style: str = "A/B", prefix: str = "diffusion_model.",
         dtype: str = "BF16", alpha: bool = False) -> dict:
    a, b = ("lora_A", "lora_B") if style == "A/B" else ("lora_down", "lora_up")
    tensors = {f"{prefix}{module}.{a}.weight": (dtype, [rank, inp]), f"{prefix}{module}.{b}.weight": (dtype, [out, rank])}
    if alpha:
        tensors[f"{prefix}{module}.alpha"] = ("F32", [])
    return tensors


GOOD = {**pair("transformer_blocks.0.attn1.to_q"), **pair("transformer_blocks.1.attn1.to_q"),
        **pair("transformer_blocks.0.ff.net.0.proj", out=128), **pair("proj_out", out=16)}  # fmt: skip


def add_lora(site, name: str, tensors: dict | None = None, *, kind: str = "identity", strength=0.8, manifest: str | None = None,
             file: str = "lora.safetensors") -> Path:
    folder = site.slot("lora") / name
    tmo.write_safetensors(folder / file, GOOD if tensors is None else tensors)
    if manifest is None:
        value = strength if isinstance(strength, str) else repr(strength)
        manifest = f'base_model = "LTX-2.5 distilled"\nstrength = {value}\nkind = "{kind}"\ntrigger = "ohwx"\n'
    (folder / "manifest.toml").write_text(manifest, encoding="utf-8")
    return folder


def lora_reports(bundle) -> dict[str, ov.SlotReport]:
    return {r.slot: r for r in bundle.slots if r.slot.startswith("lora")}


def refused(site, name: str) -> str:
    report = lora_reports(select_bundle(site.settings, "ltx"))[f"lora/{name}"]
    assert report.status == ov.REJECTED, report
    return report.reason


# --- the transformer's model keys -------------------------------------------------------------


def test_model_keys_drop_the_checkpoint_prefix_and_the_embeddings_connectors(tmp_path) -> None:
    path = tmo.write_safetensors(tmp_path / "t.safetensors", TRANSFORMER, metadata=CONNECTOR_CONFIG)
    keys = ml.transformer_model_keys(read_safetensors_header(path))
    assert "transformer_blocks.0.attn1.to_q.weight" in keys and "proj_out.weight" in keys
    assert not any(k.startswith("video_embeddings_connector.") for k in keys)
    plain = tmo.write_safetensors(tmp_path / "p.safetensors", TRANSFORMER)  # no connector config: kept (as upstream)
    assert any(k.startswith("video_embeddings_connector.") for k in ml.transformer_model_keys(read_safetensors_header(plain)))


def test_key_normalization_follows_the_loader_stage() -> None:
    assert ml.normalize_key("diffusion_model.a.0.to_q.lora_down.weight") == "a.0.to_q.lora_A.weight"
    assert ml.normalize_key("a.0.to_q.lora_up.weight") == "a.0.to_q.lora_B.weight"
    assert ml.normalize_key("diffusion_model.a.alpha") == "a.alpha"


# --- a valid slot -----------------------------------------------------------------------------------


def test_an_empty_or_absent_slot_keeps_todays_bundle_id(site) -> None:
    absent = select_bundle(site.settings, "ltx")
    site.slot("lora")
    empty = select_bundle(site.settings, "ltx")
    assert absent.bundle_id == empty.bundle_id and absent.loras == empty.loras == ()
    assert not lora_reports(empty)
    canonical = ov.compute_bundle_id(absent.label, absent.revision, absent.identity, absent.identity_extra)
    assert canonical == absent.bundle_id  # no "loras" key at all in the identity of an empty slot


def test_a_valid_lora_loads_and_changes_the_bundle_id(site) -> None:
    default_id = select_bundle(site.settings, "ltx").bundle_id
    add_lora(site, "me", {**GOOD, **pair("transformer_blocks.0.attn1.to_k", style="A/B")})
    # Post-S13 L1: an identity LoRA is loaded (cast_loras) and fused only for a segment cast that carries it, so the
    # bundle without it keeps the id of a launch without LoRAs.
    plain = select_bundle(site.settings, "ltx")
    assert plain.bundle_id == default_id and plain.loras == () and [x.id for x in plain.cast_loras] == ["me"]
    gpu = select_bundle(site.settings, "ltx", cast_loras=["me"])
    assert gpu.bundle_id != default_id and len(gpu.loras) == 1
    lora = gpu.loras[0]
    assert (lora.id, lora.kind, lora.strength, lora.trigger) == ("me", "identity", 0.8, "ohwx")
    assert lora.ref == "overrides/lora/me/lora.safetensors" and lora.bytes == lora.path.stat().st_size
    assert lora.sha256 == ov.sha256_file(lora.path) and lora.fuse_rule == recipe.LORA_FUSE_RULE
    assert lora.format.descriptor == "lora_A/lora_B (diffusion_model. prefix), no alpha, rank 4, BF16, 5 targets"
    report = lora_reports(gpu)["lora/me"]
    assert report.status == ov.SELECTED and report.format == lora.format.descriptor
    data = launch_report(select_bundle(site.settings, "director"), gpu, site.settings)["gpu"]
    entry = data["loras"][0]
    assert entry["base_model"] == "LTX-2.5 distilled" and entry["base_model_verified"] is False
    assert {"ref", "bytes", "sha256", "strength", "format", "fuse_rule", "dither_seed"} <= set(entry)
    # The identity moves with the file, the strength and the order; the trigger is informational.
    (site.slot("lora") / "me" / "manifest.toml").write_text(
        'base_model = "x"\nstrength = 0.5\nkind = "identity"\n', encoding="utf-8")  # fmt: skip
    assert select_bundle(site.settings, "ltx", cast_loras=["me"]).bundle_id not in (default_id, gpu.bundle_id)


def test_both_naming_conventions_alpha_and_no_prefix_are_accepted(site) -> None:
    kohya = {**pair("transformer_blocks.0.attn1.to_q", style="down/up", alpha=True),
             **pair("proj_out", out=16, style="down/up", alpha=True)}  # fmt: skip
    add_lora(site, "a-kohya", kohya)
    add_lora(site, "b-plain", pair("transformer_blocks.1.attn1.to_q", prefix="", dtype="F32"))
    gpu = select_bundle(site.settings, "ltx")
    assert [lora.id for lora in gpu.cast_loras] == ["a-kohya", "b-plain"]
    assert gpu.cast_loras[0].format.descriptor == "lora_down/lora_up (diffusion_model. prefix), alpha folded, rank 4, BF16, 2 targets"
    assert gpu.cast_loras[1].format.descriptor == "lora_A/lora_B, no alpha, rank 4, F32, 1 target"


def test_a_reference_adapter_may_carry_extra_tensors_an_identity_lora_may_not(site) -> None:
    extra = {**GOOD, "reference_slot_embedding.weight": ("BF16", [4, 32])}
    add_lora(site, "ref", extra, kind="reference-adapter")
    add_lora(site, "who", extra)
    gpu = select_bundle(site.settings, "ltx", reference_adapter=True)
    assert [lora.id for lora in gpu.loras] == ["ref"]
    assert gpu.loras[0].format.extras == ("reference_slot_embedding.weight",)
    assert "only a reference-adapter may carry extra tensors" in lora_reports(gpu)["lora/who"].reason


def test_the_reference_adapter_is_fused_only_into_the_identity_hold_bundle(site) -> None:
    """Post-S13 I5b: with identity hold off the bundle (id and fused LoRAs) is the bundle without the adapter folder;
    post-S13 L1 identity LoRAs follow the segment cast in both (the hold bundle's own LoRA first)."""
    empty = select_bundle(site.settings, "ltx").bundle_id
    add_lora(site, "ref", {**GOOD, "reference_slot_embedding.weight": ("BF16", [4, 32])}, kind="reference-adapter")
    plain, hold = select_bundle(site.settings, "ltx"), select_bundle(site.settings, "ltx", reference_adapter=True)
    assert plain.bundle_id == empty and plain.loras == () and plain.reference_adapter.id == "ref"
    assert hold.bundle_id != empty and [lora.id for lora in hold.loras] == ["ref"] and hold.reference_adapter.id == "ref"
    assert plain.to_json()["reference_adapter"]["fused"] is False and hold.to_json()["reference_adapter"]["fused"] is True
    add_lora(site, "me")
    with_identity = select_bundle(site.settings, "ltx")
    assert with_identity.loras == () and [lora.id for lora in with_identity.cast_loras] == ["me"]
    assert [lora.id for lora in select_bundle(site.settings, "ltx", cast_loras=["me"]).loras] == ["me"]
    assert [lora.id for lora in select_bundle(site.settings, "ltx", reference_adapter=True).loras] == ["ref"]
    assert [lora.id for lora in select_bundle(site.settings, "ltx", reference_adapter=True, cast_loras=["me"]).loras] \
        == ["ref", "me"]  # fmt: skip


def test_limits_one_reference_adapter_two_identity_three_in_all(site) -> None:
    for name in ("a", "b", "c"):
        add_lora(site, name)
    add_lora(site, "r1", kind="reference-adapter")
    add_lora(site, "r2", kind="reference-adapter")
    gpu = select_bundle(site.settings, "ltx", reference_adapter=True)
    assert [lora.id for lora in gpu.loras] == ["r1"] and [lora.id for lora in gpu.cast_loras] == ["a", "b"]
    reports = lora_reports(gpu)
    assert "over the limit" in reports["lora/c"].reason and "2 of kind identity" in reports["lora/c"].reason
    assert "over the limit" in reports["lora/r2"].reason
    assert recipe.LORA_MAX == 4 and recipe.LORA_MAX_PER_KIND == {"reference-adapter": 1, "reference-sheet": 1, "identity": 2}


def test_the_reference_sheet_lora_is_fused_only_into_its_identity_hold_bundle(site) -> None:
    """Post-S13 I7: a reference-sheet IC-LoRA is recorded in every bundle and fused only into its own; it never
    shares a bundle with the reference adapter, and the plain bundle keeps the id it had without the folder."""
    empty = select_bundle(site.settings, "ltx").bundle_id
    add_lora(site, "sheet", kind="reference-sheet", strength=1.0)
    add_lora(site, "sheet2", kind="reference-sheet", strength=1.0)
    add_lora(site, "ref", {**GOOD, "reference_slot_embedding.weight": ("BF16", [4, 32])}, kind="reference-adapter")
    plain = select_bundle(site.settings, "ltx")
    sheet = select_bundle(site.settings, "ltx", reference_sheet=True)
    msr = select_bundle(site.settings, "ltx", reference_adapter=True)
    assert plain.bundle_id == empty and plain.loras == ()
    assert plain.reference_sheet.id == "sheet" and plain.reference_adapter.id == "ref"
    assert [lora.id for lora in sheet.loras] == ["sheet"] and [lora.id for lora in msr.loras] == ["ref"]
    assert len({plain.bundle_id, sheet.bundle_id, msr.bundle_id}) == 3
    assert plain.to_json()["reference_sheet"]["fused"] is False and sheet.to_json()["reference_sheet"]["fused"] is True
    assert "over the limit" in lora_reports(plain)["lora/sheet2"].reason
    with pytest.raises(ValueError, match="not both"):
        select_bundle(site.settings, "ltx", reference_adapter=True, reference_sheet=True)


def test_a_reference_sheet_lora_may_not_carry_extra_tensors(site) -> None:
    add_lora(site, "sheet", {**GOOD, "reference_slot_embedding.weight": ("BF16", [4, 32])}, kind="reference-sheet")
    gpu = select_bundle(site.settings, "ltx", reference_sheet=True)
    assert gpu.loras == () and "only a reference-adapter may carry extra tensors" in lora_reports(gpu)["lora/sheet"].reason


def test_a_disabled_slot_is_ignored_and_keeps_the_empty_slot_id(site) -> None:
    empty = select_bundle(site.settings, "ltx").bundle_id
    add_lora(site, "me")
    gpu = select_bundle(site.settings, "ltx", disabled=frozenset({"lora"}))
    assert gpu.bundle_id == empty and gpu.loras == ()
    assert [(r.slot, r.status) for r in gpu.slots] == [("lora", ov.DISABLED)]


def test_the_slot_location_test_seam(site, tmp_path, monkeypatch) -> None:
    empty = select_bundle(site.settings, "ltx").bundle_id
    elsewhere = tmp_path / "scratch-lora"
    tmo.write_safetensors(elsewhere / "me" / "lora.safetensors", GOOD)
    (elsewhere / "me" / "manifest.toml").write_text('base_model = "x"\nstrength = 1\nkind = "identity"\n', "utf-8")
    monkeypatch.setenv(ml.LORA_DIR_ENV, str(elsewhere))
    gpu = select_bundle(site.settings, "ltx", cast_loras=["me"])
    assert [lora.ref for lora in gpu.loras] == [f"{ml.LORA_DIR_ENV}/me/lora.safetensors"] and gpu.bundle_id != empty
    monkeypatch.delenv(ml.LORA_DIR_ENV)
    assert select_bundle(site.settings, "ltx").bundle_id == empty


# --- refusals (each one is refused by name, the app starts without it) ------------------------------


@pytest.mark.parametrize(
    ("tensors", "match"),
    [
        ({"diffusion_model.transformer_blocks.0.attn1.to_q.lokr_w1": ("BF16", [8, 8]),
          "diffusion_model.transformer_blocks.0.attn1.to_q.lokr_w2": ("BF16", [8, 4])}, "LoKr"),
        ({"diffusion_model.transformer_blocks.0.attn1.to_q.hada_w1_a": ("BF16", [64, 4]),
          "diffusion_model.transformer_blocks.0.attn1.to_q.hada_w1_b": ("BF16", [4, 32])}, "LoHa"),
        ({**GOOD, "diffusion_model.transformer_blocks.0.attn1.to_q.dora_scale": ("BF16", [64, 1])}, "DoRA"),
        ({**GOOD, "transformer_blocks.0.attn1.to_q.lora_magnitude_vector": ("BF16", [64])}, "DoRA"),
        ({"diffusion_model.transformer_blocks.0.attn1.to_q.diff": ("BF16", [64, 32])}, "difference patch"),
        ({"diffusion_model.transformer_blocks.0.attn1.to_q.diff_b": ("BF16", [64])}, "difference patch"),
        ({"diffusion_model.transformer_blocks.0.attn1.to_q.weight": ("BF16", [64, 32])}, "full-weight patch"),
        ({**GOOD, **pair("text_encoders.gemma.layers.0.q_proj", prefix="")}, "text-encoder"),
        ({**GOOD, "lora_te1_text_model_encoder_layers_0_q_proj.lora_down.weight": ("BF16", [4, 32])}, "text-encoder"),
        ({**GOOD, **pair("vae.decoder.conv_in", prefix="")}, "VAE"),
        ({**GOOD, **pair("first_stage_model.decoder.up.0", prefix="")}, "VAE"),
        ({"lora_unet_transformer_blocks_0_attn1_to_q.lora_down.weight": ("BF16", [4, 32]),
          "lora_unet_transformer_blocks_0_attn1_to_q.lora_up.weight": ("BF16", [64, 4])}, "kohya flattened"),
        ({"diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": ("BF16", [4, 32])}, "incomplete pair"),
        ({"diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": ("BF16", [64, 4]),
          "diffusion_model.transformer_blocks.0.attn1.to_q.alpha": ("F32", [])}, "incomplete pair"),
        ({**GOOD, **pair("transformer_blocks.7.attn1.to_q")}, r"1 of 5 targets that do not bind.*transformer_blocks\.7"),
        ({**GOOD, **pair("video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q", out=32)},
         "embeddings connectors"),
        ({**pair("transformer_blocks.0.attn1.to_q", out=32)}, "does not fit the transformer"),
        ({**pair("transformer_blocks.0.attn1.to_q", inp=16)}, "does not fit the transformer"),
        ({"diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": ("BF16", [4, 32]),
          "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": ("BF16", [64, 8])}, "does not fit"),
        ({**pair("transformer_blocks.0.attn1.q_norm", out=64, inp=1)}, "only 2-D"),
        ({**pair("transformer_blocks.0.attn1.to_q", dtype="F8_E4M3")}, "LoRA factors must be"),
        ({**pair("transformer_blocks.0.attn1.to_q"), "diffusion_model.transformer_blocks.0.attn1.to_q.alpha": ("F32", [4])},
         "an alpha must be one float value"),
        ({**pair("transformer_blocks.0.attn1.to_q"), **pair("transformer_blocks.0.attn1.to_q", style="down/up")},
         "two A factors"),
        ({**pair("transformer_blocks.0.attn1.to_q"), **pair("transformer_blocks.1.attn1.to_q", style="down/up")},
         "mixes lora_A/lora_B and lora_down/lora_up"),
        ({"something.else": ("BF16", [2, 2])}, "non-LoRA tensor"),
    ],
)
def test_a_file_outside_the_supported_lora_formats_is_refused_by_name(site, tensors, match) -> None:
    add_lora(site, "bad", tensors)
    add_lora(site, "good")
    gpu = select_bundle(site.settings, "ltx")
    assert re.search(match, lora_reports(gpu)["lora/bad"].reason), lora_reports(gpu)["lora/bad"].reason
    assert [lora.id for lora in gpu.cast_loras] == ["good"]  # the app starts with the rest


@pytest.mark.parametrize(
    ("manifest", "match"),
    [
        ('base_model = "x"\nstrength = 10.5\nkind = "identity"\n', r"outside -10\.\.10"),
        ('base_model = "x"\nstrength = -10.01\nkind = "identity"\n', r"outside -10\.\.10"),
        ('base_model = "x"\nstrength = "1"\nkind = "identity"\n', "must be a number"),
        ('base_model = "x"\nstrength = true\nkind = "identity"\n', "must be a number"),
        ('base_model = "x"\nstrength = nan\nkind = "identity"\n', "must be a number"),
        ('base_model = "x"\nstrength = 1\nkind = "style"\n', "kind 'style' is not one of identity, reference-adapter"),
        ('base_model = ""\nstrength = 1\nkind = "identity"\n', "base_model must be a non-empty string"),
        ('base_model = "x"\nstrength = 1\nkind = "identity"\nrecipe_id = "y"\n', "unknown key"),
        ('base_model = "x"\nstrength = 1\nkind = "identity"\ntrigger = 3\n', "trigger must be a string"),
        ("base_model = \n", "not valid TOML"),
    ],
)
def test_an_invalid_manifest_is_refused(site, manifest, match) -> None:
    add_lora(site, "bad", manifest=manifest)
    assert re.search(match, refused(site, "bad"))


def test_the_strength_range_ends_and_zero_are_accepted(site) -> None:
    add_lora(site, "a", strength=-10.0)
    add_lora(site, "b", strength=0)
    add_lora(site, "c", strength=10, kind="reference-adapter")
    both = select_bundle(site.settings, "ltx", reference_adapter=True, cast_loras=["a", "b"])
    assert [lora.strength for lora in both.loras] == [10.0, -10.0, 0.0]


def test_a_manifest_strength_beyond_2_is_accepted(site) -> None:
    """W12b: a slider-concept LoRA's manifest may say 7.5 (-10..10)."""
    add_lora(site, "wide", strength=7.5)
    gpu = select_bundle(site.settings, "ltx", cast_loras=["wide"])
    wide = next(x for x in (*gpu.loras, *gpu.cast_loras) if x.id == "wide")
    assert wide.strength == 7.5 and wide.file_strength == 7.5 and wide.strength_from == "file"


# --- the identity LoRAs of a segment's cast (post-S13 L1) -----------------------------------------------------------


def test_a_cast_bundle_is_derived_exactly_as_the_worker_selects_it(site) -> None:
    """``with_cast`` (the app, once per selection) and ``select_bundle(cast_loras=...)`` (the worker) agree on the id
    and the fused LoRAs, for every set of loaded identity LoRAs and every base; no set is the base itself."""
    from i_am_the_director_now.models.resolver import cast_subsets, with_cast

    empty = select_bundle(site.settings, "ltx").bundle_id
    add_lora(site, "anna")
    add_lora(site, "wren", strength=0.6)
    add_lora(site, "ref", {**GOOD, "reference_slot_embedding.weight": ("BF16", [4, 32])}, kind="reference-adapter")
    for hold in (False, True):
        base = select_bundle(site.settings, "ltx", reference_adapter=hold)
        assert (base.bundle_id == empty) is (not hold)
        assert cast_subsets(base) == [("anna",), ("wren",), ("anna", "wren")]
        ids = {base.bundle_id}
        for key in cast_subsets(base):
            derived = with_cast(base, key)
            again = select_bundle(site.settings, "ltx", reference_adapter=hold, cast_loras=list(reversed(key)))
            assert derived.bundle_id == again.bundle_id and derived.loras == again.loras
            assert [x.id for x in derived.loras] == [*(["ref"] if hold else []), *key]
            ids.add(derived.bundle_id)
        assert len(ids) == 4  # each cast its own bundle
        assert with_cast(base, ()) is base


def test_a_cast_bundle_names_only_loaded_identity_loras(site) -> None:
    from i_am_the_director_now.models.resolver import BundleUnavailableError, with_cast

    add_lora(site, "anna")
    base = select_bundle(site.settings, "ltx")
    with pytest.raises(BundleUnavailableError, match="not loaded"):
        with_cast(base, ["someone"])
    with pytest.raises(BundleUnavailableError, match="not loaded"):
        select_bundle(site.settings, "ltx", cast_loras=["someone"])
    with pytest.raises(ValueError, match="without identity LoRAs"):
        with_cast(with_cast(base, ["anna"]), ["anna"])


def test_folder_layout_refusals(site) -> None:
    lora = site.slot("lora")
    (lora / "notes.txt").write_text("hi", encoding="utf-8")
    (lora / "half.safetensors.part").write_bytes(b"x")
    add_lora(site, "two-files")
    tmo.write_safetensors(lora / "two-files" / "second.safetensors", GOOD)
    add_lora(site, "partial")
    (lora / "partial" / "lora.safetensors.part").write_bytes(b"x")
    add_lora(site, "readme")
    (lora / "readme" / "README.txt").write_text("hi", encoding="utf-8")
    add_lora(site, "nested")
    (lora / "nested" / "sub").mkdir()
    add_lora(site, "gguf", file="lora.safetensors")
    (lora / "gguf" / "lora.safetensors").write_bytes(b"GGUF" + b"\0" * 64)
    add_lora(site, "cut")
    path = lora / "cut" / "lora.safetensors"
    path.write_bytes(path.read_bytes()[:-8])
    reports = lora_reports(select_bundle(site.settings, "ltx"))
    assert "is not a LoRA" in reports["lora/notes.txt"].reason
    assert "unfinished download" in reports["lora/half.safetensors.part"].reason
    assert "exactly one .safetensors file, found 2" in reports["lora/two-files"].reason
    assert "unfinished download" in reports["lora/partial"].reason
    assert "unexpected file(s) README.txt" in reports["lora/readme"].reason
    assert "contains folder(s) sub" in reports["lora/nested"].reason
    assert "not a safetensors file" in reports["lora/gguf"].reason
    assert "truncated" in reports["lora/cut"].reason
    assert all(r.status == ov.REJECTED for r in reports.values())
