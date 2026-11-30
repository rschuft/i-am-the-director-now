"""The image backend (post-S13 L1c): image-model detection, the recipes' sampling, the driver's LoRA mapping.

Post-S13 W37 removed the reference sheet maker (its view recipe, pose guides and job); the detection and the driver
serve the starting images and the end-frame hold."""

from __future__ import annotations

import importlib.util

import sys
import threading
import time
from pathlib import Path

import pytest
from i_am_the_director_now.imagegen import detect, recipe

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)


# --- detection -----------------------------------------------------------------------------------------------


def test_detects_both_families_and_their_loras_with_their_revisions(tmp_path) -> None:
    found = detect.scan(fakes.image_slot(tmp_path))
    assert [(m.id, m.family, m.layout, m.pipeline) for m in found.models] == [
        ("flux2-klein-4b", "flux2-klein", "diffusers", "Flux2KleinPipeline"),
        ("qwen-image-edit-2511", "qwen-image-edit", "diffusers", "QwenImageEditPlusPipeline"),
    ]
    assert found.models[1].revision == fakes.COMMIT and "model_index.json _class_name" in found.models[1].evidence
    (lora,) = found.loras
    # W37: a camera-angle card (the reference sheets' role) makes no role of its own any more: one of no known role.
    assert (lora.id, lora.family, lora.role, lora.rank, lora.alpha, lora.sha256) == (
        "qwen-angles", "qwen-image-edit", detect.OTHER_ROLE, 2, 2.0, fakes.LFS_SHA)
    assert found.rejected == ()
    chosen = found.choose(detect.FAMILY_ORDER)  # Fit's family order: Qwen first
    assert (chosen.model.id, chosen.fast, chosen.extra) == ("qwen-image-edit-2511", None, ())  # Fit: off by default
    chosen = found.choose(["flux2-klein"])
    assert (chosen.model.id, chosen.fast) == ("flux2-klein-4b", None)
    assert "qwen-angles" in detect.summary(found)
    assert not hasattr(detect, "CAMERA_ANGLES") and detect.USES == (detect.GENERATE, detect.FIT, detect.STILLS)


def test_an_empty_or_absent_slot_offers_nothing(tmp_path) -> None:
    assert detect.scan(tmp_path / "image").choose(detect.FAMILY_ORDER) is None
    (tmp_path / "image").mkdir()
    found = detect.scan(tmp_path / "image")
    assert found.models == () and found.note == "no usable image model is installed"


def test_unsupported_pipelines_partial_downloads_and_loose_files_are_refused_with_the_reason(tmp_path) -> None:
    slot = tmp_path / "image"
    fakes.diffusers_folder(slot, "t2gloss", {**fakes.QWEN_INDEX, "_class_name": "QwenImagePipeline"}, fakes.QWEN_CONFIG)
    partial = fakes.diffusers_folder(slot, "partial", fakes.QWEN_INDEX, fakes.QWEN_CONFIG)
    (partial / "text_encoder" / "model-00001.safetensors.incomplete").write_bytes(b"x")
    (slot / "loose.safetensors").write_bytes(b"x")
    found = detect.scan(slot)
    reasons = {r.id: r.reason for r in found.rejected}
    assert "QwenImagePipeline is not one the app can run" in reasons["t2gloss"]
    assert "unfinished download" in reasons["partial"]
    assert "its own folder" in reasons["loose.safetensors"]
    assert found.models == ()


def test_a_lora_of_no_known_role_is_detected_and_kohya_files_are_refused(tmp_path) -> None:
    slot = fakes.image_slot(tmp_path, flux=False, lora=False)
    fakes.camera_lora(slot, "style", readme="---\ntags:\n  - lora\n  - style\n---\n")
    fakes.camera_lora(slot, "kohya", kohya=True)
    found = detect.scan(slot)
    assert [(x.id, x.role) for x in found.loras] == [("style", detect.OTHER_ROLE)]
    assert "format the app does not fuse" in {r.id: r.reason for r in found.rejected}["kohya"]


def test_a_single_transformer_file_pairs_with_a_folder_of_its_size_and_the_manifest_overrides(tmp_path) -> None:
    slot = fakes.image_slot(tmp_path, flux=False, lora=False)
    keys = {f"model.diffusion_model.{k}": v for k, v in fakes.qwen_transformer_keys().items()}
    fakes.write_safetensors(slot / "qwen-single" / "qwen_edit_bf16.safetensors", keys)
    fakes.write_safetensors(slot / "qwen-big" / "big.safetensors", fakes.qwen_transformer_keys(blocks=3))
    found = detect.scan(slot)
    single = next(m for m in found.models if m.id == "qwen-single")
    assert (single.layout, single.pairs, single.pipeline) == ("single-file", "qwen-image-edit-2511", "QwenImageEditPlusPipeline")
    assert single.components.endswith("qwen-image-edit-2511") and "2 blocks, width 8" in single.evidence
    assert "no Qwen-Image-Edit (2509 / 2511) diffusers folder here has a transformer of its size (3 blocks" in \
        {r.id: r.reason for r in found.rejected}["qwen-big"]  # fmt: skip
    (slot / "qwen-single" / detect.MANIFEST_NAME).write_text('components = "nope"\n', encoding="utf-8")
    (slot / "qwen-big" / detect.MANIFEST_NAME).write_text('colour = "red"\n', encoding="utf-8")
    reasons = {r.id: r.reason for r in detect.scan(slot).rejected}
    assert "components 'nope' is not a Qwen-Image-Edit" in reasons["qwen-single"]
    assert "unknown key(s) colour" in reasons["qwen-big"]


def test_a_single_file_without_a_folder_of_its_family_or_in_fp8_is_refused(tmp_path) -> None:
    slot = tmp_path / "image"
    fakes.write_safetensors(slot / "alone" / "t.safetensors", fakes.qwen_transformer_keys())
    fp8 = {k: ("F8_E4M3", v[1]) for k, v in fakes.qwen_transformer_keys().items()}
    fakes.write_safetensors(slot / "fp8" / "t.safetensors", fp8)
    reasons = {r.id: r.reason for r in detect.scan(slot).rejected}
    assert "needs a Qwen-Image-Edit (2509 / 2511) diffusers folder" in reasons["alone"]
    assert "F8_E4M3 weights" in reasons["fp8"]


def test_the_image_folder_is_a_known_overrides_folder(tmp_path) -> None:
    from i_am_the_director_now.models.overrides import unknown_entries

    (tmp_path / "image").mkdir()
    (tmp_path / "vae").mkdir()
    assert [r.slot for r in unknown_entries(tmp_path)] == ["vae"]


# --- fast sampling ---------------------------------------------------------------------------------------------


def test_lightning_loras_are_detected_as_fast_sampling_with_their_steps(tmp_path) -> None:
    slot = fakes.image_slot(tmp_path, flux=False, lightning=True)
    found = detect.scan(slot)
    fast = [x for x in found.loras if x.role == detect.FAST_SAMPLING]
    assert [(x.id, x.steps, x.rank, x.revision) for x in fast] == [
        ("qwen-lightning/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16", 4, 4, "107d238d68b8387e32843d0b4a2e24ceb0d3ad86"),
        ("qwen-lightning/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16", 8, 4, "107d238d68b8387e32843d0b4a2e24ceb0d3ad86"),
    ]
    assert all(x.family == "qwen-image-edit" and "(from the file name)" in x.evidence for x in fast)
    assert found.rejected == ()
    assert found.choose(detect.FAMILY_ORDER, ()).fast is None  # full steps unless the rule picks one
    assert found.choose(detect.FAMILY_ORDER, (8, 4)).fast.steps == 8
    assert found.choose(detect.FAMILY_ORDER, (16, 4)).fast.steps == 4
    assert found.choose(detect.FAMILY_ORDER, recipe.FAST_STEPS).fast.steps == 8  # L2 (supervisor): Lightning-8
    only4 = fakes.image_slot(tmp_path / "only4", flux=False)
    fakes.lightning_loras(only4, files=(fakes.LIGHTNING_FILES[0],))
    assert detect.scan(only4).choose(detect.FAMILY_ORDER, recipe.FAST_STEPS).fast.steps == 4
    assert "fast-sampling, 8 steps" in detect.summary(found)


def test_step_metadata_wins_over_the_name_and_the_manifest_over_both(tmp_path) -> None:
    slot = tmp_path / "image"
    fakes.lightning_loras(slot, "meta", files=("turbo-lora-8steps",), metadata={"num_inference_steps": "6"})
    fakes.lightning_loras(slot, "plain", files=("some-style-lora",))
    fakes.lightning_loras(slot, "manifest", files=("Lightning-4steps",))
    (slot / "manifest" / detect.MANIFEST_NAME).write_text("steps = 2\n", encoding="utf-8")
    loras = {x.id: x for x in detect.scan(slot).loras}
    assert (loras["meta"].role, loras["meta"].steps) == (detect.FAST_SAMPLING, 6)
    assert "header metadata num_inference_steps" in loras["meta"].evidence
    assert (loras["plain"].role, loras["plain"].steps) == (detect.OTHER_ROLE, None)  # no distillation word, no steps
    assert (loras["manifest"].role, loras["manifest"].steps) == (detect.FAST_SAMPLING, 2)


def test_fast_sampling_uses_the_lora_steps_and_no_true_cfg() -> None:
    fast, full = recipe.sampling("qwen-image-edit", 8), recipe.sampling("qwen-image-edit")
    assert (fast["steps"], fast["true_cfg"], fast["negative"]) == (8, 1.0, None)
    assert fast["scheduler"] == recipe.LIGHTNING_SCHEDULER and fast["scheduler"]["time_shift_type"] == "exponential"
    assert (full["steps"], full["true_cfg"], full["negative"], full["scheduler"]) == (40, 4.0, " ", None)
    assert recipe.sampling("flux2-klein")["steps"] == 4 and recipe.sampling("flux2-klein")["true_cfg"] is None


def test_doctor_reports_the_image_models_like_loras(tmp_path) -> None:
    from i_am_the_director_now import doctor

    class Ctx:
        settings = type("S", (), {"models_overrides_dir": tmp_path / "overrides"})()

    check = doctor.check_image_models(Ctx())
    assert check.status == doctor.WARN and "no usable image-edit model" in check.detail
    fakes.image_slot(tmp_path / "overrides")  # the LoRA folder directly in image\ (an old layout): used, flagged
    check = doctor.check_image_models(Ctx())
    assert check.status == doctor.WARN
    assert "image jobs use qwen-image-edit-2511" in check.detail and "flux2-klein-4b" in check.detail
    assert (r".local\models\overrides\image\qwen-angles -> "
            r".local\models\overrides\image\qwen-image-edit-2511\lora\qwen-angles") in check.detail
    assert (r"move .local\models\overrides\image\qwen-angles to "
            r".local\models\overrides\image\qwen-image-edit-2511\lora\qwen-angles") in check.fix
    fakes.move_to_new_layout(tmp_path)
    check = doctor.check_image_models(Ctx())
    assert check.status == doctor.OK and "image jobs use qwen-image-edit-2511" in check.detail


def test_the_driver_maps_a_peft_lora_to_transformer_weights(tmp_path) -> None:
    from i_am_the_director_now.imagegen import driver

    folder = fakes.camera_lora(tmp_path, "l")
    deltas = driver.lora_deltas(str(folder / "l.safetensors"), 0.9, 2.0)
    assert sorted(deltas) == ["transformer_blocks.0.attn.to_q.weight", "transformer_blocks.0.img_mod.1.weight"]
    a, b, scale = deltas["transformer_blocks.0.attn.to_q.weight"]
    assert tuple(a.shape) == (2, 8) and tuple(b.shape) == (8, 2) and scale == pytest.approx(0.9)
    fast = fakes.lightning_loras(tmp_path, "f", files=("x-Lightning-4steps",))
    deltas = driver.lora_deltas(str(fast / "x-Lightning-4steps.safetensors"), 1.0, None)
    assert sorted(deltas) == ["transformer_blocks.0.attn.to_q.weight", "transformer_blocks.0.img_mlp.net.2.weight"]
    a, b, scale = deltas["transformer_blocks.0.img_mlp.net.2.weight"]
    assert tuple(a.shape) == (4, 8) and tuple(b.shape) == (8, 4) and scale == 0.0  # the fake's alpha bytes are zero


def test_the_imagegen_modules_the_app_imports_do_not_import_torch() -> None:
    import subprocess

    code = ("import sys, i_am_the_director_now.imagegen.jobs, i_am_the_director_now.imagegen.detect; "
            "print(any(m in sys.modules for m in ('torch', 'diffusers')))")  # fmt: skip
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True,
                         creationflags=0x08000000)  # fmt: skip
    assert out.stdout.strip() == "False"


