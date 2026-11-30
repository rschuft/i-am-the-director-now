"""Post-S13 L6: the image-edit models' two trees and the overlay (the Owner's words of 2026-11-25).

"If the system loads it, it doesn't go in the overrides directory. If I load it outside of system configuration/download
it goes in overrides, otherwise the two get into contention. I want the image lora to be able to load. ... Overrides
should act like an overlay/replacement when available." and "I'm just wondering if lora belong as subfolders of the
models, if I could still override those it would keep everything for a given model contained".

``downloaded\\image\\<model>\\`` (the system) and ``overrides\\image\\<model>\\`` (by hand) have the same shape; an
override folder replaces the system's parts, ``model_index.json`` and ``lora\\<name>\\`` folders of the same name and
inherits the rest. Every model file is a tiny synthetic file (headers matter, values do not), except the driver's LoRA
fusion tests, which use real (tiny) tensors on the CPU.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.imagegen import detect, recipe
from i_am_the_director_now.models import layout

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

KLEIN, QWEN = "flux2-klein-4b", "qwen-image-edit-2511"


def system(models: Path, **kw) -> Path:
    return fakes.image_slot(models / "downloaded", lora=False, **kw)


def overlay(models: Path, model: str) -> Path:
    folder = models / "overrides" / "image" / model
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def parts(model: detect.ImageModel) -> dict[str, str]:
    return {name: source for name, _, source in model.parts}


def refused(found: detect.ImageModels) -> dict[str, tuple[str, str]]:
    return {r.where: (r.state, r.reason) for r in found.rejected}


# --- the system tree, the overlay and their merge ------------------------------------------------------------------


def test_a_lora_only_override_folder_merges_onto_the_system_model_and_its_lora_is_on(tmp_path) -> None:
    """The key case: the Owner's own LoRA in overrides\\image\\flux2-klein-4b\\lora\\t2gloss\\, the model the system's."""
    models = tmp_path / "models"
    system(models, qwen=False)
    fakes.klein_lora(overlay(models, KLEIN) / "lora")
    found = detect.scan_installed(models)
    (model,) = found.models
    assert (model.id, model.source, model.where) == (KLEIN, "system", r".local\models\downloaded\image\flux2-klein-4b")
    assert set(parts(model).values()) == {"system"} and "lora" not in parts(model)
    (lora,) = found.loras
    assert (lora.id, lora.family, lora.role, lora.source, lora.model) == ("t2gloss", "flux2-klein", "other", "override", KLEIN)
    assert lora.where == r".local\models\overrides\image\flux2-klein-4b\lora\t2gloss" and lora.move_to is None
    chosen = found.choose(["flux2-klein"], use=detect.GENERATE)
    assert [x.id for x in chosen.extra] == ["t2gloss"]  # on by default: an override LoRA is used when it is there
    off = found.choose(["flux2-klein"], picks={detect.switch_key(lora): "off"}, use=detect.GENERATE)
    assert off.extra == () and detect.switch_key(lora) == "lora-on:flux2-klein-4b:t2gloss"


def test_a_system_lora_of_no_known_role_stays_off_until_switched_on(tmp_path) -> None:
    models = tmp_path / "models"
    klein = system(models, qwen=False) / KLEIN
    fakes.klein_lora(klein / "lora")
    found = detect.scan_installed(models)
    (lora,) = found.loras
    assert lora.source == "system" and found.choose(["flux2-klein"], use=detect.GENERATE).extra == ()
    assert [x.id for x in found.choose(["flux2-klein"], picks={detect.switch_key(lora): "on"}, use=detect.GENERATE).extra] == ["t2gloss"]


def test_a_partial_override_replaces_its_parts_and_inherits_the_rest(tmp_path) -> None:
    models = tmp_path / "models"
    system(models, flux=False)
    mine = overlay(models, QWEN)
    (mine / "transformer").mkdir()
    (mine / "transformer" / "config.json").write_text('{"num_layers": 2, "num_attention_heads": 2, "attention_head_dim": 4}',
                                                      encoding="utf-8")  # fmt: skip
    fakes.write_safetensors(mine / "transformer" / "diffusion_pytorch_model.safetensors", fakes.qwen_transformer_keys())
    found = detect.scan_installed(models)
    (model,) = found.models
    assert model.source == "override" and parts(model) == {
        "model_index.json": "system", "scheduler": "system", "text_encoder": "system", "tokenizer": "system",
        "transformer": "override", "vae": "system"}  # fmt: skip
    assert detect.part_path(model, "transformer") == mine / "transformer"
    assert detect.part_path(model, "vae") == models / "downloaded" / "image" / QWEN / "vae"
    assert detect.part_path(model.to_json(), "model_index.json") == models / "downloaded" / "image" / QWEN / "model_index.json"
    assert "overlay: transformer from the override" in model.evidence and found.rejected == ()


def test_the_overlay_merges_in_either_direction(tmp_path) -> None:
    """A complete override model with its LoRAs in the system's folder of the same name: one model, both used."""
    models = tmp_path / "models"
    fakes.image_slot(models / "overrides", qwen=False, lora=False)
    fakes.klein_lora(models / "downloaded" / "image" / KLEIN / "lora", "house-style")
    found = detect.scan_installed(models)
    (model,) = found.models
    assert model.source == "override" and set(parts(model).values()) == {"override"}
    (lora,) = found.loras
    assert (lora.source, lora.model, lora.where) == ("system", KLEIN,
                                                     r".local\models\downloaded\image\flux2-klein-4b\lora\house-style")
    assert found.choose(["flux2-klein"]).extra == ()  # a system LoRA of no known role: off by default


def test_an_override_lora_replaces_the_system_lora_of_the_same_name(tmp_path) -> None:
    models = tmp_path / "models"
    system(models, flux=False)
    fakes.camera_lora(models / "downloaded" / "image" / QWEN / "lora", "angles")
    fakes.camera_lora(overlay(models, QWEN) / "lora", "angles")
    found = detect.scan_installed(models)
    assert [(x.id, x.source) for x in found.loras] == [("angles", "override")]
    assert refused(found)[r".local\models\downloaded\image\qwen-image-edit-2511\lora\angles"] == (
        detect.REPLACED, r"replaced by the override .local\models\overrides\image\qwen-image-edit-2511\lora\angles")


def test_an_incomplete_override_without_a_system_model_is_shown_and_not_used(tmp_path) -> None:
    models = tmp_path / "models"
    mine = overlay(models, QWEN)
    shutil.copytree(fakes.image_slot(tmp_path / "elsewhere", flux=False, lora=False) / QWEN / "transformer",
                    mine / "transformer")  # fmt: skip
    only_loras = overlay(models, "klein-nothing")
    fakes.klein_lora(only_loras / "lora")
    found = detect.scan_installed(models)
    assert found.models == ()
    why = refused(found)
    assert why[r".local\models\overrides\image\qwen-image-edit-2511"][1] == (
        f"incomplete: it has no model_index.json (and no system model named {QWEN} to take the missing parts from)")
    assert "holds LoRAs but no model, and no model named klein-nothing is installed" in \
        why[r".local\models\overrides\image\klein-nothing"][1]  # fmt: skip


def test_the_lora_folder_is_never_a_pipeline_component(tmp_path) -> None:
    models = tmp_path / "models"
    klein = system(models, qwen=False) / KLEIN
    fakes.klein_lora(klein / "lora")
    index = klein / "model_index.json"
    index.write_text(index.read_text(encoding="utf-8").replace('"vae":', '"lora": ["diffusers", "X"], "vae":'),
                     encoding="utf-8")  # fmt: skip  # even an index naming "lora" does not make it a part
    (model,) = detect.scan_installed(models).models
    assert "lora" not in parts(model) and model.layout == detect.DIFFUSERS


def test_override_models_come_first_so_the_first_found_prefers_an_override(tmp_path) -> None:
    models = tmp_path / "models"
    system(models, flux=False)  # the system's Qwen (the recipe's preferred family)
    fakes.image_slot(models / "overrides", qwen=False, lora=False)  # the Owner's klein
    found = detect.scan_installed(models)
    assert [(m.id, m.source) for m in found.ranked_models(detect.FAMILY_ORDER)] == [(KLEIN, "override"),
                                                                                          (QWEN, "system")]
    assert found.choose(detect.FAMILY_ORDER).model.id == KLEIN
    assert found.choose(detect.FAMILY_ORDER, picks={"image-model": QWEN}).model.id == QWEN  # a pick still wins


# --- the old layouts: read, flagged ---------------------------------------------------------------------------------


def test_the_u5_layouts_are_read_and_flagged_with_their_place_in_the_overlay(tmp_path) -> None:
    models = tmp_path / "models"
    system(models, qwen=False)
    fakes.klein_lora(models / "overrides" / "lora" / KLEIN, "t2gloss")  # the Owner's first place for it
    fakes.camera_lora(models / "lora" / QWEN, "angles")  # U5's top-level lora\<base>\<name>
    fakes.image_slot(models, flux=False, lora=False)  # U5's top-level image\<model>
    found = detect.scan_installed(models)
    assert {m.id: m.move_to for m in found.models} == {KLEIN: None, QWEN: r".local\models\overrides\image\qwen-image-edit-2511"}
    assert {x.id: x.move_to for x in found.loras} == {
        "t2gloss": r".local\models\overrides\image\flux2-klein-4b\lora\t2gloss",
        "angles": r".local\models\overrides\image\qwen-image-edit-2511\lora\angles"}  # fmt: skip
    t2gloss = next(x for x in found.loras if x.id == "t2gloss")
    assert found.choose(["flux2-klein"]).model.id == QWEN  # an override (old place) model comes first
    klein = found.choose(["flux2-klein"], picks={"image-model": KLEIN}, use=detect.GENERATE)
    assert t2gloss.source == "override" and [x.id for x in klein.extra] == ["t2gloss"]


def test_the_overlay_wins_over_an_old_layout_of_the_same_name(tmp_path) -> None:
    models = tmp_path / "models"
    system(models, qwen=False)
    fakes.klein_lora(overlay(models, KLEIN) / "lora", "t2gloss")
    fakes.klein_lora(models / "overrides" / "lora" / KLEIN, "t2gloss")
    found = detect.scan_installed(models)
    assert [(x.where, x.move_to) for x in found.loras] == [(r".local\models\overrides\image\flux2-klein-4b\lora\t2gloss", None)]
    assert refused(found)[r".local\models\overrides\lora\flux2-klein-4b\t2gloss"][0] == detect.REPLACED


def test_an_old_top_level_image_folder_adds_to_a_lora_only_override_of_its_name(tmp_path) -> None:
    """The klein model still in U5's image\\ while its LoRA already is in overrides\\image\\<model>\\lora\\."""
    models = tmp_path / "models"
    fakes.image_slot(models, qwen=False, lora=False)
    fakes.klein_lora(overlay(models, KLEIN) / "lora")
    found = detect.scan_installed(models)
    (model,) = found.models
    assert model.move_to == r".local\models\overrides\image\flux2-klein-4b" and [x.id for x in found.loras] == ["t2gloss"]
    assert [x.id for x in found.choose(["flux2-klein"], use=detect.GENERATE).extra] == ["t2gloss"]


# --- FLUX.2 [klein] takes LoRAs --------------------------------------------------------------------------------------


def test_a_klein_lora_in_the_original_flux2_naming_is_never_read_as_a_qwen_lora() -> None:
    """The Owner's file was first read as Qwen-Image-Edit's: ``double_blocks.N.img_mlp.0`` holds Qwen's marker."""
    ab = (".lora_A.weight", ".lora_B.weight")
    mlp_only = [f"diffusion_model.double_blocks.{i}.{m}{s}" for i in range(2) for m in ("img_mlp.0", "txt_mlp.2")
                for s in ab]  # fmt: skip
    assert detect.lora_family(mlp_only) == "flux2-klein"
    qwen = [f"transformer.transformer_blocks.0.{m}{s}" for m in ("img_mod.1", "img_mlp.net.2", "attn.to_q") for s in ab]
    assert detect.lora_family(qwen) == "qwen-image-edit"
    ltx = [f"diffusion_model.transformer_blocks.0.attn1.to_q{s}" for s in ab]
    assert detect.lora_family(ltx) == "ltx"


@pytest.fixture
def real_matplotlib(monkeypatch):
    """diffusers' first import fails on the matplotlib ``MagicMock`` that ``colour`` (imported with ltx_core by other
    tests in this process) leaves in ``sys.modules`` (tests/contract/test_training_imports.py); the driver child imports
    diffusers before ltx_core, so these tests drop such a mock for their own import."""
    for name in [n for n in sys.modules if n == "matplotlib" or n.startswith("matplotlib.")]:
        if getattr(sys.modules[name], "__spec__", None) is None:
            monkeypatch.delitem(sys.modules, name)


def _tiny_lora(path: Path, modules: dict[str, tuple[int, int]], rank: int = 2) -> None:
    import torch
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(1)
    tensors = {}
    for module, (out, inp) in modules.items():
        tensors[f"diffusion_model.{module}.lora_A.weight"] = torch.randn(rank, inp, generator=g).to(torch.bfloat16)
        tensors[f"diffusion_model.{module}.lora_B.weight"] = torch.randn(out, rank, generator=g).to(torch.bfloat16)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))


def test_the_driver_maps_the_original_flux2_naming_to_the_diffusers_modules(tmp_path, real_matplotlib) -> None:
    import torch

    from i_am_the_director_now.imagegen import driver

    path = tmp_path / "l.safetensors"
    _tiny_lora(path, {"double_blocks.0.img_attn.qkv": (24, 8), "double_blocks.0.txt_mlp.2": (8, 16),
                      "single_blocks.1.linear1": (40, 8), "single_blocks.1.linear2": (8, 20)})  # fmt: skip
    deltas = driver.klein_lora_deltas(str(path), 0.5, None)
    assert sorted(deltas) == ["single_transformer_blocks.1.attn.to_out.weight",
                              "single_transformer_blocks.1.attn.to_qkv_mlp_proj.weight",
                              "transformer_blocks.0.attn.to_k.weight", "transformer_blocks.0.attn.to_q.weight",
                              "transformer_blocks.0.attn.to_v.weight", "transformer_blocks.0.ff_context.linear_out.weight"]
    raw = driver.lora_deltas(str(path), 0.5, None)["double_blocks.0.img_attn.qkv.weight"]
    full = raw[2] * (raw[1].float() @ raw[0].float())
    a, b, scale = deltas["transformer_blocks.0.attn.to_k.weight"]
    assert scale == 1.0 and torch.allclose(b.float() @ a.float(), full[8:16], atol=1e-5)


class _Klein:
    """A tiny module with two of the transformer's weight names."""

    def __new__(cls):  # noqa: D102 - a torch module built lazily (torch is imported by the test only)
        import torch

        root = torch.nn.Module()
        blocks = torch.nn.ModuleList([torch.nn.Module()])
        blocks[0].attn = torch.nn.Module()
        blocks[0].attn.to_q = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
        blocks[0].attn.to_k = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
        blocks[0].attn.to_v = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
        root.transformer_blocks = blocks
        return root


def test_fuse_loras_adds_each_update_and_refuses_a_lora_for_another_model(tmp_path, real_matplotlib) -> None:
    import torch

    from i_am_the_director_now.imagegen import driver

    events = type("E", (), {"emit": lambda self, *a, **k: emitted.append((a, k))})()
    emitted: list = []
    path = tmp_path / "l.safetensors"
    _tiny_lora(path, {"double_blocks.0.img_attn.qkv": (24, 8)})
    model = _Klein()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    lora = {"id": "t2gloss", "path": str(path), "strength": 1.0, "alpha": None}
    assert driver.fuse_loras(model, [lora], events) == 3
    expected = driver.klein_lora_deltas(str(path), 1.0, None)
    for name, p in model.named_parameters():
        a, b, _ = expected[name]
        want = (before[name].float() + b.float() @ a.float()).to(torch.bfloat16)
        assert torch.equal(p.detach(), want)
    assert emitted[-1][1]["fused_lora_weights"] == 3 and emitted[-1][1]["loras"] == ["t2gloss"]
    other = tmp_path / "o.safetensors"
    _tiny_lora(other, {"single_blocks.0.linear2": (8, 20)})
    untouched = {n: p.detach().clone() for n, p in model.named_parameters()}
    with pytest.raises(ValueError, match="targets 1 weights the transformer does not have"):
        driver.fuse_loras(model, [{"id": "x", "path": str(other), "strength": 1.0}], events)
    assert all(torch.equal(p.detach(), untouched[n]) for n, p in model.named_parameters())  # nothing changed


def test_the_layout_names_the_places() -> None:
    models = Path("M")
    assert layout.image_lora_destination(models, KLEIN, "t2gloss") == r".local\models\overrides\image\flux2-klein-4b\lora\t2gloss"
    assert layout.image_lora_destination(models, QWEN, "qwen-image-edit-2511-lightning-lora", layout.SYSTEM) == \
        r".local\models\downloaded\image\qwen-image-edit-2511\lora\lightning"  # fmt: skip
    assert layout.legacy_lora_destination(models, layout.LTX_BASE, "ic-lora-ingredients") == \
        r".local\models\overrides\video\ltx-2.5\lora\ic-lora-ingredients"  # post-S13 L7: inside the video model  # fmt: skip
    assert layout.legacy_lora_destination(models, layout.LTX_BASE, "ic-lora-ingredients", layout.SYSTEM) == \
        r".local\models\downloaded\video\ltx-2.5\lora\ic-lora-ingredients"  # fmt: skip
    assert layout.trained_dir(models) == Path(r"M\overrides\video\ltx-2.5\trained")
    assert layout.video_part_destination(models, "transformer") == r".local\models\overrides\video\ltx-2.5\transformer"
    assert layout.language_destination(models) == r".local\models\overrides\language\gemma-4-E2B"
