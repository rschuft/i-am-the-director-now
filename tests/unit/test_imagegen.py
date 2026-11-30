"""The image backend (post-S13 L1c): image-model detection, the recipes' sampling, the driver's LoRA mapping.

Post-S13 W37 removed the reference sheet maker (its view recipe, pose guides and job); the detection and the driver
serve the starting images and the end-frame hold."""

from __future__ import annotations

import importlib.util

import sys
from pathlib import Path

import pytest
from i_am_the_director_now.imagegen import detect, recipe

_spec = importlib.util.spec_from_file_location("imagegen_fakes", Path(__file__).with_name("imagegen_fakes.py"))
fakes = importlib.util.module_from_spec(_spec)
sys.modules["imagegen_fakes"] = fakes
_spec.loader.exec_module(fakes)


# --- detection -----------------------------------------------------------------------------------------------


def test_detects_the_family_and_its_loras_with_their_revisions(tmp_path) -> None:
    found = detect.scan(fakes.image_slot(tmp_path))
    assert [(m.id, m.family, m.layout, m.pipeline) for m in found.models] == [
        ("flux2-klein-4b", "flux2-klein", "diffusers", "Flux2KleinPipeline"),
    ]
    assert found.models[0].revision == fakes.KLEIN_REVISION and "model_index.json _class_name" in found.models[0].evidence
    (lora,) = found.loras
    assert (lora.id, lora.family, lora.role, lora.rank, lora.alpha, lora.sha256) == (
        "style", "flux2-klein", detect.OTHER_ROLE, 2, None, fakes.LFS_SHA)
    assert found.rejected == ()
    chosen = found.choose()
    assert (chosen.model.id, chosen.extra) == ("flux2-klein-4b", ())  # Fit: the user's LoRA is off by default
    assert list(detect.FAMILIES) == ["flux2-klein"]
    assert "style" in detect.summary(found)
    assert not hasattr(detect, "CAMERA_ANGLES") and detect.USES == (detect.GENERATE, detect.FIT, detect.STILLS)


def test_an_empty_or_absent_slot_offers_nothing(tmp_path) -> None:
    assert detect.scan(tmp_path / "image").choose() is None
    (tmp_path / "image").mkdir()
    found = detect.scan(tmp_path / "image")
    assert found.models == () and found.note == "no usable image model is installed"


def test_unsupported_pipelines_partial_downloads_and_loose_files_are_refused_with_the_reason(tmp_path) -> None:
    slot = tmp_path / "image"
    fakes.diffusers_folder(slot, "t2gloss", {**fakes.FLUX_INDEX, "_class_name": "OtherEditPipeline"}, fakes.FLUX_CONFIG)
    partial = fakes.diffusers_folder(slot, "partial", fakes.FLUX_INDEX, fakes.FLUX_CONFIG)
    (partial / "text_encoder" / "model-00001.safetensors.incomplete").write_bytes(b"x")
    (slot / "loose.safetensors").write_bytes(b"x")
    found = detect.scan(slot)
    reasons = {r.id: r.reason for r in found.rejected}
    assert "OtherEditPipeline is not one the app can run (supported: Flux2KleinPipeline)" in reasons["t2gloss"]
    assert "unfinished download" in reasons["partial"]
    assert "its own folder" in reasons["loose.safetensors"]
    assert found.models == ()


def test_a_lora_of_no_known_role_is_detected_and_kohya_files_are_refused(tmp_path) -> None:
    slot = fakes.image_slot(tmp_path, flux=False, lora=False)
    fakes.klein_lora(slot, "style", readme="---\ntags:\n  - lora\n  - style\n---\n")
    fakes.klein_lora(slot, "kohya", kohya=True)
    found = detect.scan(slot)
    assert [(x.id, x.role) for x in found.loras] == [("style", detect.OTHER_ROLE)]
    assert "format the app does not fuse" in {r.id: r.reason for r in found.rejected}["kohya"]


def test_a_single_transformer_file_pairs_with_a_folder_of_its_size_and_the_manifest_overrides(tmp_path) -> None:
    slot = fakes.image_slot(tmp_path, lora=False)
    keys = {f"model.diffusion_model.{k}": v for k, v in fakes.klein_transformer_keys().items()}
    fakes.write_safetensors(slot / "klein-single" / "klein_bf16.safetensors", keys)
    fakes.write_safetensors(slot / "klein-big" / "big.safetensors", fakes.klein_transformer_keys(blocks=3))
    found = detect.scan(slot)
    single = next(m for m in found.models if m.id == "klein-single")
    assert (single.layout, single.pairs, single.pipeline) == ("single-file", "flux2-klein-4b", "Flux2KleinPipeline")
    assert single.components.endswith("flux2-klein-4b") and "1 blocks, width 8" in single.evidence
    assert "no FLUX.2 [klein] diffusers folder here has a transformer of its size (3 blocks" in \
        {r.id: r.reason for r in found.rejected}["klein-big"]  # fmt: skip
    (slot / "klein-single" / detect.MANIFEST_NAME).write_text('components = "nope"\n', encoding="utf-8")
    (slot / "klein-big" / detect.MANIFEST_NAME).write_text('colour = "red"\n', encoding="utf-8")
    reasons = {r.id: r.reason for r in detect.scan(slot).rejected}
    assert "components 'nope' is not a FLUX.2 [klein]" in reasons["klein-single"]
    assert "unknown key(s) colour" in reasons["klein-big"]


def test_a_single_file_without_a_folder_of_its_family_or_in_fp8_is_refused(tmp_path) -> None:
    slot = tmp_path / "image"
    fakes.write_safetensors(slot / "alone" / "t.safetensors", fakes.klein_transformer_keys())
    fp8 = {k: ("F8_E4M3", v[1]) for k, v in fakes.klein_transformer_keys().items()}
    fakes.write_safetensors(slot / "fp8" / "t.safetensors", fp8)
    reasons = {r.id: r.reason for r in detect.scan(slot).rejected}
    assert "needs a FLUX.2 [klein] diffusers folder" in reasons["alone"]
    assert "F8_E4M3 weights" in reasons["fp8"]


def test_the_image_folder_is_a_known_overrides_folder(tmp_path) -> None:
    from i_am_the_director_now.models.overrides import unknown_entries

    (tmp_path / "image").mkdir()
    (tmp_path / "vae").mkdir()
    assert [r.slot for r in unknown_entries(tmp_path)] == ["vae"]


# --- the recipe ------------------------------------------------------------------------------------------------


def test_a_step_count_in_a_loras_name_or_header_gives_it_no_role_and_a_manifest_has_no_steps(tmp_path) -> None:
    """W52: no fast-sampling role any more: a step-distilled LoRA's name or header is a LoRA of no known role."""
    slot = tmp_path / "image"
    fakes.klein_lora(slot, "named", file="klein-Lightning-4steps")
    fakes.write_safetensors(slot / "meta" / "meta.safetensors", {
        "diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": ("BF16", (2, 8)),
        "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight": ("BF16", (24, 2))},
        {"num_inference_steps": "6"})  # fmt: skip
    fakes.klein_lora(slot, "manifest")
    (slot / "manifest" / detect.MANIFEST_NAME).write_text("steps = 2\n", encoding="utf-8")
    found = detect.scan(slot)
    assert {x.id: x.role for x in found.loras} == {"named": detect.OTHER_ROLE, "meta": detect.OTHER_ROLE}
    assert "unknown key(s) steps" in {r.id: r.reason for r in found.rejected}["manifest"]


def test_the_klein_job_files_have_exactly_their_keys(tmp_path) -> None:
    """W52b: a Generate, a Fit (both paths) and a keyframe edit job file carry exactly the keys below; the ones the image
    child never read (true CFG, a negative prompt, a scheduler config, a LoRA's step count) are gone."""
    from i_am_the_director_now.imagegen import start_jobs
    from i_am_the_director_now.imagegen import still as stills

    from .test_end_hold import KleinRig, _ok
    from .test_start_images import SIZE, _photo, _runner, _wait

    job_keys = {"family", "model", "loras", "views", "scheduler_from", "headroom_gib", "use", "loras_skipped", "recipe",
                "prompts", "selection_notes"}  # fmt: skip
    view_keys = {"kind", "seed", "prompt", "width", "height", "steps", "guidance", "images", "output"}
    lora_keys = {"id", "role", "path", "strength", "alpha", "sha256", "revision", "use"}
    seen = []
    runner, _ = _runner(tmp_path, seen=seen, slot_kw={"lora": True})  # a klein LoRA, on for Generate
    runner.start(start_jobs.GENERATE, size=SIZE, text="a lake")
    _wait(runner)
    runner.start(start_jobs.FIT, size=SIZE, fit_mode=start_jobs.OUTPAINT, image=_photo(tmp_path / "tall.png"))
    _wait(runner)
    generate, fit = seen[0].job, seen[1].job
    assert set(generate) == set(fit) == job_keys and generate["loras"] and set(generate["loras"][0]) == lora_keys
    assert set(generate["views"][0]) == set(fit["views"][0]) == view_keys and generate["views"][0]["steps"] == 4
    assert set(generate["recipe"]) == {"id", "mode", "family", "steps", "guidance", "sampling_source"}
    assert recipe.sampling("flux2-klein") == {"steps": 4, "guidance": 1.0, "scheduler_from": "the model folder",
                                              "source": recipe.FULL_STEP_SOURCES["flux2-klein"]}  # fmt: skip
    rig = KleinRig(tmp_path / "k")
    rig.results.put(_ok(13.3))
    rig.maker.make(rig.job(), keep_resident=True)
    edit = rig.children[0].jobs[0]
    assert set(edit) == {"family", "model", "loras", "views", "use", "loras_skipped", "fit", "recipe"}
    assert set(edit["views"][0]) == view_keys and edit["views"][0]["kind"] == "end_still"
    assert stills.recipe_summary()["steps"] == 4 and list(recipe.FAMILY_RECIPES) == ["flux2-klein"]


def test_doctor_reports_the_image_models_like_loras(tmp_path) -> None:
    from i_am_the_director_now import doctor

    class Ctx:
        settings = type("S", (), {"models_overrides_dir": tmp_path / "overrides"})()

    check = doctor.check_image_models(Ctx())
    assert check.status == doctor.WARN and "no usable image-edit model" in check.detail
    fakes.image_slot(tmp_path / "overrides")  # the LoRA folder directly in image\ (an old layout): used, flagged
    check = doctor.check_image_models(Ctx())
    assert check.status == doctor.WARN
    assert "image jobs use flux2-klein-4b" in check.detail
    assert (r".local\models\overrides\image\style -> "
            r".local\models\overrides\image\flux2-klein-4b\lora\style") in check.detail
    assert (r"move .local\models\overrides\image\style to "
            r".local\models\overrides\image\flux2-klein-4b\lora\style") in check.fix
    fakes.move_to_new_layout(tmp_path)
    check = doctor.check_image_models(Ctx())
    assert check.status == doctor.OK and "image jobs use flux2-klein-4b" in check.detail


def test_the_driver_maps_a_peft_lora_to_transformer_weights(tmp_path) -> None:
    from i_am_the_director_now.imagegen import driver

    folder = fakes.klein_lora(tmp_path, "l", file="l")
    deltas = driver.lora_deltas(str(folder / "l.safetensors"), 0.9, 2.0)
    assert len(deltas) == 6 and "single_blocks.0.linear1.weight" in deltas
    a, b, scale = deltas["double_blocks.0.img_attn.qkv.weight"]
    assert tuple(a.shape) == (2, 8) and tuple(b.shape) == (24, 2) and scale == pytest.approx(0.9)
    downup = fakes.write_safetensors(tmp_path / "d" / "d.safetensors", {
        "double_blocks.0.img_attn.qkv.lora_down.weight": ("BF16", (4, 8)),
        "double_blocks.0.img_attn.qkv.lora_up.weight": ("BF16", (24, 4)),
        "double_blocks.0.img_attn.qkv.alpha": ("BF16", ())})  # fmt: skip
    deltas = driver.lora_deltas(str(downup), 1.0, None)
    assert sorted(deltas) == ["double_blocks.0.img_attn.qkv.weight"]
    a, b, scale = deltas["double_blocks.0.img_attn.qkv.weight"]
    assert tuple(a.shape) == (4, 8) and tuple(b.shape) == (24, 4) and scale == 0.0  # the fake's alpha bytes are zero


def test_the_imagegen_modules_the_app_imports_do_not_import_torch() -> None:
    import subprocess

    code = ("import sys, i_am_the_director_now.imagegen.jobs, i_am_the_director_now.imagegen.detect; "
            "print(any(m in sys.modules for m in ('torch', 'diffusers')))")  # fmt: skip
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True,
                         creationflags=0x08000000)  # fmt: skip
    assert out.stdout.strip() == "False"


