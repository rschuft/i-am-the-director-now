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

import builtins
import importlib.util
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now.imagegen import detect
from i_am_the_director_now.models import layout
from i_am_the_director_now.models.overrides import DISABLE_ENV

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)

KLEIN = "flux2-klein-4b"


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
    system(models)
    fakes.klein_lora(overlay(models, KLEIN) / "lora")
    found = detect.scan_installed(models)
    (model,) = found.models
    assert (model.id, model.source, model.where) == (KLEIN, "system", r".local\models\downloaded\image\flux2-klein-4b")
    assert set(parts(model).values()) == {"system"} and "lora" not in parts(model)
    (lora,) = found.loras
    assert (lora.id, lora.family, lora.role, lora.source, lora.model) == ("t2gloss", "flux2-klein", "other", "override", KLEIN)
    assert lora.where == r".local\models\overrides\image\flux2-klein-4b\lora\t2gloss" and lora.move_to is None
    chosen = found.choose(use=detect.GENERATE)
    assert [x.id for x in chosen.extra] == ["t2gloss"]  # on by default: an override LoRA is used when it is there
    off = found.choose(picks={detect.switch_key(lora): "off"}, use=detect.GENERATE)
    assert off.extra == () and detect.switch_key(lora) == "lora-on:flux2-klein-4b:t2gloss"


def test_a_system_lora_of_no_known_role_stays_off_until_switched_on(tmp_path) -> None:
    models = tmp_path / "models"
    klein = system(models) / KLEIN
    fakes.klein_lora(klein / "lora")
    found = detect.scan_installed(models)
    (lora,) = found.loras
    assert lora.source == "system" and found.choose(use=detect.GENERATE).extra == ()
    assert [x.id for x in found.choose(picks={detect.switch_key(lora): "on"}, use=detect.GENERATE).extra] == ["t2gloss"]


def test_a_partial_override_replaces_its_parts_and_inherits_the_rest(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    mine = overlay(models, KLEIN)
    (mine / "transformer").mkdir()
    (mine / "transformer" / "config.json").write_text('{"num_layers": 1, "num_attention_heads": 2, "attention_head_dim": 4}',
                                                      encoding="utf-8")  # fmt: skip
    fakes.write_safetensors(mine / "transformer" / "diffusion_pytorch_model.safetensors", fakes.klein_transformer_keys())
    found = detect.scan_installed(models)
    (model,) = found.models
    assert model.source == "override" and parts(model) == {
        "model_index.json": "system", "scheduler": "system", "text_encoder": "system", "tokenizer": "system",
        "transformer": "override", "vae": "system"}  # fmt: skip
    assert detect.part_path(model, "transformer") == mine / "transformer"
    assert detect.part_path(model, "vae") == models / "downloaded" / "image" / KLEIN / "vae"
    assert detect.part_path(model.to_json(), "model_index.json") == models / "downloaded" / "image" / KLEIN / "model_index.json"
    assert "overlay: transformer from the override" in model.evidence and found.rejected == ()


def test_the_overlay_merges_in_either_direction(tmp_path) -> None:
    """A complete override model with its LoRAs in the system's folder of the same name: one model, both used."""
    models = tmp_path / "models"
    fakes.image_slot(models / "overrides", lora=False)
    fakes.klein_lora(models / "downloaded" / "image" / KLEIN / "lora", "house-style")
    found = detect.scan_installed(models)
    (model,) = found.models
    assert model.source == "override" and set(parts(model).values()) == {"override"}
    (lora,) = found.loras
    assert (lora.source, lora.model, lora.where) == ("system", KLEIN,
                                                     r".local\models\downloaded\image\flux2-klein-4b\lora\house-style")
    assert found.choose().extra == ()  # a system LoRA of no known role: off by default


def test_an_override_lora_replaces_the_system_lora_of_the_same_name(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.klein_lora(models / "downloaded" / "image" / KLEIN / "lora", "angles")
    fakes.klein_lora(overlay(models, KLEIN) / "lora", "angles")
    found = detect.scan_installed(models)
    assert [(x.id, x.source) for x in found.loras] == [("angles", "override")]
    assert refused(found)[r".local\models\downloaded\image\flux2-klein-4b\lora\angles"] == (
        detect.REPLACED, r"replaced by the override .local\models\overrides\image\flux2-klein-4b\lora\angles")


def test_an_incomplete_override_without_a_system_model_is_shown_and_not_used(tmp_path) -> None:
    models = tmp_path / "models"
    mine = overlay(models, KLEIN)
    shutil.copytree(fakes.image_slot(tmp_path / "elsewhere", lora=False) / KLEIN / "transformer",
                    mine / "transformer")  # fmt: skip
    only_loras = overlay(models, "klein-nothing")
    fakes.klein_lora(only_loras / "lora")
    found = detect.scan_installed(models)
    assert found.models == ()
    why = refused(found)
    assert why[r".local\models\overrides\image\flux2-klein-4b"][1] == (
        f"incomplete: it has no model_index.json (and no system model named {KLEIN} to take the missing parts from)")
    assert "holds LoRAs but no model, and no model named klein-nothing is installed" in \
        why[r".local\models\overrides\image\klein-nothing"][1]  # fmt: skip


def test_the_lora_folder_is_never_a_pipeline_component(tmp_path) -> None:
    models = tmp_path / "models"
    klein = system(models) / KLEIN
    fakes.klein_lora(klein / "lora")
    (model,) = detect.scan_installed(models).models
    assert "lora" not in parts(model) and model.layout == detect.DIFFUSERS
    index = klein / "model_index.json"
    index.write_text(index.read_text(encoding="utf-8").replace('"vae":', '"lora": ["diffusers", "X"], "vae":'),
                     encoding="utf-8")  # fmt: skip  # an index naming a class for "lora" names code the app never loads
    found = detect.scan_installed(models)
    assert found.models == () and "for a part FLUX.2 [klein] does not have (lora)" in found.rejected[0].reason


def test_override_models_come_first_so_the_first_found_prefers_an_override(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)  # the system's klein
    fakes.diffusers_folder(models / "overrides" / "image", "a-klein", fakes.FLUX_INDEX, fakes.FLUX_CONFIG)  # the user's
    found = detect.scan_installed(models)
    assert [(m.id, m.source) for m in found.ranked_models()] == [("a-klein", "override"),
                                                                                    (KLEIN, "system")]
    assert found.choose().model.id == "a-klein"
    assert found.choose(picks={"image-model": KLEIN}).model.id == KLEIN  # a pick still wins


# --- the old layouts: read, flagged ---------------------------------------------------------------------------------


def test_the_u5_layouts_are_read_and_flagged_with_their_place_in_the_overlay(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.klein_lora(models / "overrides" / "lora" / KLEIN, "t2gloss")  # the Owner's first place for it
    fakes.klein_lora(models / "lora" / KLEIN, "angles")  # U5's top-level lora\<base>\<name>
    fakes.diffusers_folder(models / "image", "a-klein", fakes.FLUX_INDEX, fakes.FLUX_CONFIG)  # U5's top-level image\<model>
    found = detect.scan_installed(models)
    assert {m.id: m.move_to for m in found.models} == {KLEIN: None, "a-klein": r".local\models\overrides\image\a-klein"}
    assert {x.id: x.move_to for x in found.loras} == {
        "t2gloss": r".local\models\overrides\image\flux2-klein-4b\lora\t2gloss",
        "angles": r".local\models\overrides\image\flux2-klein-4b\lora\angles"}  # fmt: skip
    t2gloss = next(x for x in found.loras if x.id == "t2gloss")
    assert found.choose().model.id == "a-klein"  # an override (old place) model comes first
    klein = found.choose(picks={"image-model": KLEIN}, use=detect.GENERATE)
    assert t2gloss.source == "override" and [x.id for x in klein.extra] == ["angles", "t2gloss"]


def test_the_overlay_wins_over_an_old_layout_of_the_same_name(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    fakes.klein_lora(overlay(models, KLEIN) / "lora", "t2gloss")
    fakes.klein_lora(models / "overrides" / "lora" / KLEIN, "t2gloss")
    found = detect.scan_installed(models)
    assert [(x.where, x.move_to) for x in found.loras] == [(r".local\models\overrides\image\flux2-klein-4b\lora\t2gloss", None)]
    assert refused(found)[r".local\models\overrides\lora\flux2-klein-4b\t2gloss"][0] == detect.REPLACED


def test_an_old_top_level_image_folder_adds_to_a_lora_only_override_of_its_name(tmp_path) -> None:
    """The klein model still in U5's image\\ while its LoRA already is in overrides\\image\\<model>\\lora\\."""
    models = tmp_path / "models"
    fakes.image_slot(models, lora=False)
    fakes.klein_lora(overlay(models, KLEIN) / "lora")
    found = detect.scan_installed(models)
    (model,) = found.models
    assert model.move_to == r".local\models\overrides\image\flux2-klein-4b" and [x.id for x in found.loras] == ["t2gloss"]
    assert [x.id for x in found.choose(use=detect.GENERATE).extra] == ["t2gloss"]


# --- FLUX.2 [klein] takes LoRAs --------------------------------------------------------------------------------------


def test_a_loras_family_comes_from_its_module_names_and_another_models_lora_has_none() -> None:
    """The user's klein file in the original FLUX.2 naming (``double_blocks.N.img_mlp.0``) is klein's; a LoRA on another
    image model's module names (``transformer_blocks.N.img_mod.1``, ``attn.to_q``) is of no family the app runs."""
    ab = (".lora_A.weight", ".lora_B.weight")
    mlp_only = [f"diffusion_model.double_blocks.{i}.{m}{s}" for i in range(2) for m in ("img_mlp.0", "txt_mlp.2")
                for s in ab]  # fmt: skip
    assert detect.lora_family(mlp_only) == "flux2-klein"
    other = [f"transformer.transformer_blocks.0.{m}{s}" for m in ("img_mod.1", "img_mlp.net.2", "attn.to_q") for s in ab]
    assert detect.lora_family(other) is None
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
    assert layout.image_lora_destination(models, KLEIN, "flux2-klein-4b-outpaint-lora", layout.SYSTEM) == \
        r".local\models\downloaded\image\flux2-klein-4b\lora\outpaint"  # fmt: skip
    assert layout.legacy_lora_destination(models, layout.LTX_BASE, "ic-lora-ingredients") == \
        r".local\models\overrides\video\ltx-2.5\lora\ic-lora-ingredients"  # post-S13 L7: inside the video model  # fmt: skip
    assert layout.legacy_lora_destination(models, layout.LTX_BASE, "ic-lora-ingredients", layout.SYSTEM) == \
        r".local\models\downloaded\video\ltx-2.5\lora\ic-lora-ingredients"  # fmt: skip
    assert layout.trained_dir(models) == Path(r"M\overrides\video\ltx-2.5\trained")
    assert layout.video_part_destination(models, "transformer") == r".local\models\overrides\video\ltx-2.5\transformer"
    assert layout.language_destination(models) == r".local\models\overrides\language\gemma-4-E2B"


# --- W87: the actors' picture LoRAs and the picture trainer's base -------------------------------------------------


def test_the_layout_names_the_picture_lora_places() -> None:
    models = Path("M")
    assert layout.image_trained_dir(models) == Path(r"M\overrides\image\flux2-klein-4b\trained")
    assert layout.image_training_dir(models) == Path(r"M\downloaded\image\flux2-klein-4b\training")


def picture_lora(models: Path) -> Path:
    """An actor's picture LoRA where the app writes them (``trained\\<id>\\<id>.safetensors``; a made-up klein LoRA)."""
    trained = layout.image_trained_dir(models)
    fakes.klein_lora(trained, "actor-1", "actor-1")
    return trained


def touches(monkeypatch, folder: Path) -> list[str]:
    """Record every listing, stat or open of ``folder`` or of anything in it (the calls still run)."""
    seen: list[str] = []
    inside = os.path.normcase(str(folder))

    def spy(owner: object, name: str) -> None:
        real = getattr(owner, name)

        def recorded(*args, **kwargs):
            target = args[0] if args else None
            if isinstance(target, (str, bytes, os.PathLike)):
                text = os.path.normcase(os.fsdecode(target))
                if text == inside or text.startswith(inside + os.sep):
                    seen.append(f"{name} {text}")
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, recorded)

    for name in ("iterdir", "is_dir", "is_file", "exists", "stat", "lstat", "open", "read_text", "read_bytes", "glob",
                 "rglob"):  # fmt: skip
        spy(Path, name)
    for name in ("scandir", "listdir", "stat", "lstat"):
        spy(os, name)
    spy(builtins, "open")
    return seen


HOLDS = {"the user's LoRA": True, "nothing else": False}


@pytest.mark.parametrize("installed", [True, False], ids=["a system model", "no system model"])
@pytest.mark.parametrize("holds", HOLDS)
def test_the_actors_picture_loras_are_invisible_to_the_overlay_scan(tmp_path, installed, holds) -> None:
    """The scan with ``overrides\\image\\flux2-klein-4b\\trained\\`` returns what it returns without it: never a model
    part, and a model folder holding only it is no model folder of the user's (never "the folder is empty")."""
    models = tmp_path / "models"
    if installed:
        system(models)
    if HOLDS[holds]:
        fakes.klein_lora(overlay(models, KLEIN) / "lora")
    before = detect.scan_installed(models)
    picture_lora(models)
    assert detect.scan_installed(models) == before


@pytest.mark.parametrize("value", ["", "trained", "image", "1"])
@pytest.mark.parametrize("holds", HOLDS)
def test_the_picture_loras_are_never_read_whatever_iatdn_disable_overrides_says(tmp_path, monkeypatch, value,
                                                                                holds) -> None:  # fmt: skip
    models = tmp_path / "models"
    system(models)
    if HOLDS[holds]:
        fakes.klein_lora(overlay(models, KLEIN) / "lora")
    monkeypatch.setenv(DISABLE_ENV, value)
    settings = SimpleNamespace(models_overrides_dir=models / "overrides")
    before = detect.installed(settings)
    trained = picture_lora(models)
    seen = touches(monkeypatch, trained)
    after = detect.installed(settings)
    monkeypatch.undo()
    assert seen == [] and after == before


def test_the_picture_trainers_base_is_no_part_of_the_installed_model(tmp_path) -> None:
    models = tmp_path / "models"
    system(models)
    before = detect.scan_installed(models)
    base = layout.image_training_dir(models) / "transformer"
    base.mkdir(parents=True)
    fakes.write_safetensors(base / "diffusion_pytorch_model.safetensors", fakes.klein_transformer_keys())
    (base / "config.json").write_text('{"num_layers": 1, "num_attention_heads": 2, "attention_head_dim": 4}',
                                      encoding="utf-8")  # fmt: skip
    assert detect.scan_installed(models) == before
