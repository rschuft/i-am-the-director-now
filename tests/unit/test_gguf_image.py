"""A hand-placed GGUF as the image model's transformer (ADR 0035, #96): recognised by its header, paired with the
installed FLUX.2 [klein] model, mapped exactly onto its transformer as diffusers converts a FLUX.2 single file, shown in
Settings, refused with a plain reason elsewhere. Tiny synthetic files (``imagegen_fakes.TINY_KLEIN``), headers only; no
torch (the load itself: ``tests/contract/test_gguf_image_transformer.py``)."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.imagegen import detect, gguf_transformer
from i_am_the_director_now.models import layout
from i_am_the_director_now.models.formats import read_gguf_header

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

KLEIN = "flux2-klein-4b"
FILE = "klein-tiny-Q8_0.gguf"
WORDS = "GGUF (Q8_0, BF16 and F32), expanded at load"
REST = "its configuration, text encoder, VAE, tokenizer and scheduler from flux2-klein-4b"


def system(models: Path) -> Path:
    """The installed klein model (``downloaded\\image\\flux2-klein-4b``) with the tiny complete transformer."""
    slot = models / "downloaded" / "image"
    keys = {name: ("BF16", shape) for name, shape in fakes.TINY_KLEIN.items()}
    return fakes.diffusers_folder(slot, KLEIN, fakes.FLUX_INDEX, fakes.TINY_KLEIN_CONFIG, revision=fakes.KLEIN_REVISION,
                                  keys=keys)  # fmt: skip


def overlay(models: Path, name: str) -> Path:
    return models / "overrides" / "image" / name


def scan(models: Path) -> detect.ImageModels:
    return detect.scan_installed(models)


def reasons(found: detect.ImageModels) -> dict[str, str]:
    return {r.id: r.reason for r in found.rejected}


# --- the plan: diffusers' FLUX.2 single-file conversion, on row runs -------------------------------------------------


def test_the_plan_names_and_cuts_each_tensor_as_diffusers_converts_a_flux2_single_file(tmp_path) -> None:
    header = read_gguf_header(fakes.tiny_klein_gguf(tmp_path / FILE))
    targets = gguf_transformer.plan(header, fakes.TINY_KLEIN)
    assert gguf_transformer.structure_diff(fakes.TINY_KLEIN, gguf_transformer.structure(targets)) == ""
    source = {t.name: t for t in header.tensors}
    qkv = source["double_blocks.0.img_attn.qkv.weight"]
    row = 32 // 32 * 34  # a row of 32 values: one Q8_0 block
    for n, name in enumerate(("to_q", "to_k", "to_v")):  # torch.chunk(qkv, 3, dim=0)
        (piece,) = targets[f"transformer_blocks.0.attn.{name}.weight"].pieces
        assert (piece.name, piece.dims, piece.offset) == (qkv.name, (32, 32), qkv.offset + n * 32 * row)
    adaln = source["final_layer.adaLN_modulation.1.weight"]
    scale, shift = targets["norm_out.linear.weight"].pieces  # swap_scale_shift: (shift, scale) -> (scale, shift)
    assert (scale.offset, shift.offset) == (adaln.offset + 32 * 32 * 2, adaln.offset) and scale.dims == shift.dims == (32, 32)
    norm = targets["transformer_blocks.0.attn.norm_added_k.weight"]  # "txt_attn.norm.key_norm.scale": scale -> weight
    assert norm.pieces == (source["double_blocks.0.txt_attn.norm.key_norm.scale"],) and norm.shape == (16,)
    assert targets["single_transformer_blocks.0.attn.to_out.weight"].shape == (32, 128)


def test_a_file_already_in_the_models_names_is_read_as_it_is(tmp_path) -> None:
    """diffusers converts only when the names are not exactly the model's (``_should_convert_state_dict_to_diffusers``):
    a GGUF in the diffusers names maps one to one (its conversion would mangle ``...modulation_img.linear``)."""
    tensors = [(name, "BF16", shape, None) for name, shape in fakes.TINY_KLEIN.items()]
    header = read_gguf_header(fakes.write_gguf(tmp_path / "d.gguf", tensors))
    targets = gguf_transformer.plan(header, fakes.TINY_KLEIN)
    assert all(t.pieces == (next(x for x in header.tensors if x.name == n),) for n, t in targets.items())
    assert "double_stream_modulation_img.linearear.weight" in gguf_transformer.plan(header, ())  # converted: mangled


@pytest.mark.parametrize(("name", "words"), [
    ("double_blocks.0.img_attn.rope.weight", "img_attn.rope is no part of a FLUX.2 double block"),
    ("single_blocks.0.modulation.lin.weight", "modulation.lin is no part of a FLUX.2 single block"),
    ("double_blocks.0.mod_attn.qkv.weight", "a fused qkv of neither the image nor the text stream"),
    ("final_layer.adaLN_modulation.0.weight", "not final_layer.adaLN_modulation.1, the one such tensor"),
])  # fmt: skip
def test_a_name_diffusers_cannot_convert_is_refused_with_the_reason(tmp_path, name, words) -> None:
    path = fakes.tiny_klein_gguf(tmp_path / FILE, extra=[(name, "F32", (96, 32), None)])
    with pytest.raises(gguf_transformer.NotConvertible, match=words):
        gguf_transformer.plan(read_gguf_header(path), fakes.TINY_KLEIN)


def test_two_tensors_diffusers_would_put_under_one_name_are_refused(tmp_path) -> None:
    path = fakes.tiny_klein_gguf(tmp_path / FILE, extra=[("x_embedder.weight", "F32", (32, 32), None)])
    with pytest.raises(gguf_transformer.NotConvertible, match="two tensors under x_embedder.weight"):
        gguf_transformer.plan(read_gguf_header(path), fakes.TINY_KLEIN)


def test_key_value_metadata_never_builds_or_chooses_anything(tmp_path) -> None:
    plain = read_gguf_header(fakes.tiny_klein_gguf(tmp_path / "a.gguf"))
    other = read_gguf_header(fakes.tiny_klein_gguf(tmp_path / "b.gguf", kv={
        "general.architecture": "ltxv", "diffusers.config": '{"num_layers": 9}', "general.alignment.note": "x"}))
    assert other.data_offset != plain.data_offset  # the key/values are there
    assert {n: (t.shape, [(p.name, p.dims, p.offset) for p in t.pieces])
            for n, t in gguf_transformer.plan(plain, fakes.TINY_KLEIN).items()} == \
        {n: (t.shape, [(p.name, p.dims, p.offset) for p in t.pieces])
         for n, t in gguf_transformer.plan(other, fakes.TINY_KLEIN).items()}  # fmt: skip


# --- detection: a single file paired with the installed klein model ----------------------------------------------


def test_a_gguf_alone_in_its_own_folder_pairs_with_the_installed_klein_model(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.tiny_klein_gguf(overlay(models, "klein-q8") / FILE)
    found = scan(models)
    assert reasons(found) == {}
    model = next(m for m in found.models if m.id == "klein-q8")
    assert (model.layout, model.pairs, model.source, model.path) == (
        detect.SINGLE_FILE, KLEIN, layout.OVERRIDE, str(overlay(models, "klein-q8") / FILE))
    assert model.components.endswith(KLEIN) and model.pipeline == "Flux2KleinPipeline"
    assert model.evidence == f"{WORDS}: the tensors of a FLUX.2 [klein] transformer (1 blocks, width 32); {REST}"
    assert detect.part_path(model, "transformer") == models / "downloaded" / "image" / KLEIN / "transformer"
    assert found.choose().model.id == "klein-q8"  # yours first
    assert model.bytes == (overlay(models, "klein-q8") / FILE).stat().st_size


def test_a_gguf_in_the_klein_models_own_overlay_folder_replaces_its_transformer_and_keeps_its_loras(tmp_path) -> None:
    """``overrides\\image\\flux2-klein-4b\\`` (where the user's klein LoRAs already are) holding the GGUF: the overlay
    replaces the system model's transformer, and everything else is the system copy's. Before, a single file there hid
    the system model of its name and was refused for want of a folder to pair with."""
    models = tmp_path / "models"
    system(models)
    folder = overlay(models, KLEIN)
    fakes.tiny_klein_gguf(folder / FILE)
    fakes.klein_lora(folder / "lora", "t2gloss")
    found = scan(models)
    assert reasons(found) == {}
    (model,) = found.models
    assert (model.id, model.layout, model.pairs, model.path) == (KLEIN, detect.SINGLE_FILE, KLEIN, str(folder / FILE))
    assert model.components == str(models / "downloaded" / "image" / KLEIN)
    assert [x.id for x in found.loras_of(model)] == ["t2gloss"]
    chosen = found.choose(use=detect.GENERATE)
    assert chosen.model == model and [x.id for x in chosen.extra] == ["t2gloss"]  # on for Generate by default
    job_model = model.to_json()
    assert set(job_model) == set(found.models[0].to_json()) and job_model["layout"] == "single-file"


def test_a_safetensors_single_file_in_the_klein_models_overlay_folder_pairs_with_its_system_copy_too(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.write_safetensors(overlay(models, KLEIN) / "klein.safetensors",
                            {name: ("BF16", shape) for name, shape in fakes.TINY_KLEIN.items()})
    found = scan(models)
    assert reasons(found) == {} and [(m.id, m.layout, m.pairs) for m in found.models] == [(KLEIN, "single-file", KLEIN)]


def test_without_an_installed_klein_model_a_gguf_is_refused_with_what_it_needs(tmp_path) -> None:
    models = tmp_path / "models"
    fakes.tiny_klein_gguf(overlay(models, "klein-q8") / FILE)
    found = scan(models)
    assert found.models == ()
    assert "needs a FLUX.2 [klein] diffusers folder in the image slot" in reasons(found)["klein-q8"]


@pytest.mark.parametrize(("change", "words"), [
    ({"drop": ("single_blocks.0.norm.key_norm.scale",)},
     "does not map onto the FLUX.2 [klein] transformer of flux2-klein-4b exactly: 1 of the transformer's tensors "
     "missing (e.g. single_transformer_blocks.0.attn.norm_k.weight)"),
    ({"extra": [("single_blocks.0.linear3.weight", "F32", (8, 32), None)]},
     "single_blocks.0.linear3.weight: linear3 is no part of a FLUX.2 single block"),
    ({"extra": [("guidance_in.in_layer.weight", "BF16", (32, 32), None)]},
     "exactly: 1 tensors the transformer does not have (e.g. time_guidance_embed.guidance_embedder.linear_1.weight)"),
])  # fmt: skip
def test_a_gguf_whose_tensors_are_not_exactly_the_transformers_is_refused_with_the_difference(tmp_path, change,
                                                                                               words) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.tiny_klein_gguf(overlay(models, "klein-q8") / FILE, **change)
    found = scan(models)
    assert [m.id for m in found.models] == [KLEIN]  # the official model is still used
    assert words in reasons(found)["klein-q8"]


def test_a_gguf_of_another_shape_is_refused_with_the_difference(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    path = fakes.tiny_klein_gguf(overlay(models, "klein-q8") / FILE, drop=("single_blocks.0.linear2.weight",),
                                 extra=[("single_blocks.0.linear2.weight", "Q8_0", (32, 160), None)])  # fmt: skip
    assert path.is_file()
    assert ("exactly: 1 tensors of another shape (e.g. single_transformer_blocks.0.attn.to_out.weight: [32, 160] "
            "instead of [32, 128])") in reasons(scan(models))["klein-q8"]


@pytest.mark.parametrize(("kind", "name"), [("Q2_0", "Q2_0"), ("IQ2_XXS", "IQ2_XXS")])
def test_a_type_the_app_cannot_decode_is_refused_by_name(tmp_path, kind, name) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.tiny_klein_gguf(overlay(models, "klein-q8") / FILE, drop=("single_blocks.0.linear1.weight",),
                          extra=[("single_blocks.0.linear1.weight", kind, (288, 256), None)])  # fmt: skip
    why = reasons(scan(models))["klein-q8"]
    assert why.startswith(f"{FILE} cannot be read as a transformer: single_blocks.0.linear1.weight is stored as "
                          f"{name}, a GGUF type this app cannot decode; it decodes F32, F16, BF16, Q8_0")  # fmt: skip


def test_a_truncated_gguf_is_refused_and_the_official_model_used(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.tiny_klein_gguf(overlay(models, "klein-q8") / FILE, cut=100)
    found = scan(models)
    assert f"{FILE} is not a complete GGUF file: truncated or partial" in reasons(found)["klein-q8"]
    assert [m.id for m in found.models] == [KLEIN]


def test_a_gguf_of_another_model_is_no_image_transformer(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.write_gguf(overlay(models, "ltx") / "ltx.gguf", [("transformer_blocks.0.attn1.to_q.weight", "F32", (32, 32), None)])
    assert "ltx.gguf is not a transformer of a family the app runs (FLUX.2 [klein])" in reasons(scan(models))["ltx"]


def test_a_gguf_anywhere_but_alone_in_a_model_folder_is_refused(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    beside = overlay(models, "beside")
    fakes.tiny_klein_gguf(beside / FILE)
    fakes.write_safetensors(beside / "other.safetensors", {"x.weight": ("BF16", (2, 2))})
    part = overlay(models, KLEIN) / "transformer"  # a part folder of the klein model's overlay
    shutil.copytree(models / "downloaded" / "image" / KLEIN / "transformer", part)
    fakes.tiny_klein_gguf(part / FILE)
    as_lora = overlay(models, "other") / "lora" / "q8"
    fakes.tiny_klein_gguf(as_lora / FILE)
    fakes.diffusers_folder(models / "overrides" / "image", "other", fakes.FLUX_INDEX, fakes.TINY_KLEIN_CONFIG,
                           keys={n: ("BF16", s) for n, s in fakes.TINY_KLEIN.items()})  # fmt: skip
    marked = overlay(models, "marked")
    fakes.tiny_klein_gguf(marked / FILE)
    (marked / detect.MANIFEST_NAME).write_text('kind = "lora"\n', encoding="utf-8")
    why = reasons(scan(models))
    place = r"a GGUF is read only as an image model's transformer, the one file of its model folder"
    assert why["beside"] == f"{FILE}: {place} ({detect.OWN_IMAGE_MODEL_PLACE}), alone there (beside it: other.safetensors)"
    assert why[KLEIN] == f"{FILE}: {place} ({detect.OWN_IMAGE_MODEL_PLACE}), not in a part folder"
    assert why["q8"] == f"{FILE}: {place} ({detect.OWN_IMAGE_MODEL_PLACE}), never as a LoRA"
    assert why["marked"] == f"image-model.toml says lora, but {FILE} is a GGUF: a GGUF is read as an image model's transformer only"


def test_the_image_overlay_switch_ignores_a_gguf_like_any_override(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.tiny_klein_gguf(overlay(models, KLEIN) / FILE)
    found = detect.scan_installed(models, disabled=("image",))
    assert [(m.id, m.layout) for m in found.models] == [(KLEIN, "diffusers")]
    assert found.note == "the image overrides are ignored (IATDN_DISABLE_OVERRIDES)"


# --- Settings > Models ---------------------------------------------------------------------------------------------


def test_settings_names_the_gguf_its_types_and_where_its_other_parts_come_from(tmp_path) -> None:
    from .test_api import BASE
    from .test_models_in_use_api import ModelsRig, _component

    rig = ModelsRig(tmp_path)
    overrides = Path(rig.site.settings.models_overrides_dir)
    shutil.rmtree(overrides / "image")
    models = layout.models_root(rig.site.settings)
    system(models)
    fakes.tiny_klein_gguf(overrides / "image" / KLEIN / FILE)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/settings/models").json()["models"]
    image = _component(view, "image", "image-model")
    assert image["path"] == r".local\models\overrides\image\flux2-klein-4b" and image["source"] == "override"
    assert f"{FILE}: {WORDS}: the tensors of a FLUX.2 [klein] transformer (1 blocks, width 32); {REST}" in image["notes"]
    parts = {p["name"]: (p["path"], p["source"]) for p in image["parts"]}
    assert parts["transformer"] == (rf".local\models\overrides\image\flux2-klein-4b\{FILE}", "override")
    assert parts["vae"] == (r".local\models\downloaded\image\flux2-klein-4b\vae", "system")
