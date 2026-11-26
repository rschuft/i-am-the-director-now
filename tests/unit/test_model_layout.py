"""Post-S13 U5: the model folder layout, the Owner's picks and the fallback chain (requests of 2026-11-24).

"It would be good if in settings you could see which model paths were used to know if overrides worked."; "if more
than one override is present, allow the user to pick and default to the first found if no selection has been made.";
"If no override is found (file disappears) fall back to the first one found or fall all the way back to the default
non-override."; "the image editing models have lora folders present... lora\\model_name\\lora_name ..."; "The redo of
the layout and the lora directory structure should make it easier to provide default or override lora for either the
image generation or the video."

Every model file is a tiny synthetic file in a scratch root (headers matter, values do not).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from i_am_the_director_now.imagegen import detect, recipe
from i_am_the_director_now.models import layout, overrides as ov, picks
from i_am_the_director_now.models.resolver import select_bundle

from . import imagegen_fakes as fakes
from . import test_model_overrides as tmo
from .test_lora_slot import GOOD, pair, site  # noqa: F401 - the LoRA site fixture (a transformer LoRAs bind to)

STRUCT = tmo.STRUCTURES


def models_root(site) -> Path:  # noqa: F811
    return site.settings.models_overrides_dir.parent


def ltx_lora(site, name: str, *, kind: str = "reference-sheet", root: str = "new", tensors=None) -> Path:  # noqa: F811
    base = models_root(site) / "lora" / "ltx-2.5" if root == "new" else site.settings.models_overrides_dir / "lora"
    folder = base / name
    tmo.write_safetensors(folder / "lora.safetensors", GOOD if tensors is None else tensors)
    (folder / "manifest.toml").write_text(f'kind = "{kind}"\nstrength = 0.9\n', encoding="utf-8")
    return folder


def slot(bundle, name: str):
    return next(s for s in bundle.slots if s.slot == name)


# --- discovery: the new layout and the old one ------------------------------------------------------------------


def test_ltx_loras_are_read_from_the_base_folder_and_the_old_place_with_a_move_flag(site) -> None:  # noqa: F811
    ltx_lora(site, "ic-lora-ingredients", kind="reference-sheet")
    ltx_lora(site, "licon-msr-v2", kind="reference-adapter", root="old")
    gpu = select_bundle(site.settings, "ltx", picks={})
    assert gpu.reference_sheet.ref == "lora/ltx-2.5/ic-lora-ingredients/lora.safetensors"
    assert gpu.reference_adapter.ref == "overrides/lora/licon-msr-v2/lora.safetensors"
    # Post-S13 L7: both are old places now; a LoRA of a known role in U5's lora\ltx-2.5\ was the maintainers' (system),
    # any LoRA in overrides\lora\ the Owner's (override). The identity refs stay as they were.
    assert slot(gpu, "lora/ltx-2.5/ic-lora-ingredients").move_to == \
        r".local\models\downloaded\video\ltx-2.5\lora\ic-lora-ingredients"  # fmt: skip
    assert slot(gpu, "lora/licon-msr-v2").move_to == r".local\models\overrides\video\ltx-2.5\lora\licon-msr-v2"
    assert "lora/licon-msr-v2: move to .local\\models\\overrides\\video\\ltx-2.5\\lora\\licon-msr-v2" in gpu.selection_notes()


def test_image_models_and_loras_are_found_in_the_new_layout_and_flagged_in_the_old(tmp_path) -> None:
    """Post-S13 L6: U5's top-level image\\ and lora\\<base>\\<name>\\ are old layouts, read and flagged."""
    models = tmp_path / "models"
    fakes.image_slot(models, lora=False)  # U5: models in the top-level image\, the angle LoRA in lora\<base>\
    fakes.camera_lora(models / "lora" / "qwen-image-edit-2511", "qwen-angles")
    old = detect.scan_installed(models)
    assert {m.id: m.move_to for m in old.models} == {
        "flux2-klein-4b": r".local\models\overrides\image\flux2-klein-4b",
        "qwen-image-edit-2511": r".local\models\overrides\image\qwen-image-edit-2511"}  # fmt: skip
    assert [(x.id, x.move_to) for x in old.loras] == [
        ("qwen-angles", r".local\models\overrides\image\qwen-image-edit-2511\lora\qwen-angles")]
    chosen_old = old.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS)
    (models / "overrides" / "image").mkdir(parents=True)
    for name in ("flux2-klein-4b", "qwen-image-edit-2511"):
        (models / "image" / name).rename(models / "overrides" / "image" / name)
    (models / "overrides" / "image" / "qwen-image-edit-2511" / "lora").mkdir()
    (models / "lora" / "qwen-image-edit-2511" / "qwen-angles").rename(
        models / "overrides" / "image" / "qwen-image-edit-2511" / "lora" / "qwen-angles")
    new = detect.scan_installed(models)
    assert all(m.move_to is None for m in new.models) and all(x.move_to is None for x in new.loras)
    assert [x.where for x in new.loras] == [r".local\models\overrides\image\qwen-image-edit-2511\lora\qwen-angles"]
    chosen = new.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS)
    assert (chosen.model.id, chosen.angle.id) == (chosen_old.model.id, chosen_old.angle.id) == ("qwen-image-edit-2511",
                                                                                                "qwen-angles")


def test_lora_names_in_their_base_folder() -> None:
    assert layout.lora_name("qwen-image-edit-2511-lightning-lora", "qwen-image-edit-2511") == "lightning"
    assert layout.lora_name("qwen-image-edit-2511-multiple-angles-lora", "qwen-image-edit-2511") == "multiple-angles"
    assert layout.lora_name("ic-lora-ingredients", "ltx-2.5") == "ic-lora-ingredients"
    assert layout.lora_name("lora", "ltx-2.5") == "lora"


# --- the base folder names the model: a detected family mismatch is not used -----------------------------------


def test_an_image_lora_in_another_base_folder_is_refused_with_the_reason(tmp_path) -> None:
    models = tmp_path / "models"
    fakes.camera_lora(models / "lora" / "flux2-klein-4b", "angles")  # a Qwen LoRA in klein's folder
    fakes.camera_lora(models / "lora" / "qwen-image-edit-2511", "angles")
    (models / "lora" / "sdxl").mkdir(parents=True)
    found = detect.scan_installed(models)
    assert [(x.id, x.family) for x in found.loras] == [("angles", "qwen-image-edit")]
    reasons = {r.where: r.reason for r in found.rejected}
    assert ("this folder is for FLUX.2 [klein] 4B: it is not used (it belongs in "
            r".local\models\overrides\image\qwen-image-edit-2511\lora\angles)") in reasons[r".local\models\lora\flux2-klein-4b\angles"]
    assert "unknown base folder 'sdxl'" in reasons[r".local\models\lora\sdxl"]


def test_an_ltx_lora_in_an_image_base_and_an_image_lora_in_ltx_are_refused(site) -> None:  # noqa: F811
    models = models_root(site)
    ltx_lora(site, "x", kind="identity")
    moved = models / "lora" / "qwen-image-edit-2511" / "x"
    moved.parent.mkdir(parents=True)
    (models / "lora" / "ltx-2.5" / "x").rename(moved)
    (moved / "manifest.toml").unlink()
    found = detect.scan_installed(models)
    assert ("is an LTX-2.5 LoRA, not an image-edit one: it belongs in .local\\models\\overrides\\video\\ltx-2.5\\lora\\"
            in found.rejected[0].reason)  # post-S13 R1b: the L7 place, not U5's lora\ltx-2.5\
    tmo.write_safetensors(models / "lora" / "ltx-2.5" / "qwen-angles" / "qwen-angles.safetensors",
                          {"transformer.transformer_blocks.0.img_mod.1.lora_A.weight": ("BF16", [2, 8]),
                           "transformer.transformer_blocks.0.img_mod.1.lora_B.weight": ("BF16", [8, 2])})  # fmt: skip
    report = slot(select_bundle(site.settings, "ltx", picks={}), "lora/ltx-2.5/qwen-angles")
    assert report.status == ov.REJECTED
    assert "LoRA, not an LTX-2.5 one: it belongs in image\\qwen-image-edit-2511\\lora\\" in report.reason


# --- pickers: the first found, the pick, the chain --------------------------------------------------------------


def two_vaes(site, names=("b.safetensors", "A.safetensors")):  # noqa: F811
    d = site.slot("video_vae")
    for name in names:
        tmo.write_safetensors(d / name, STRUCT["video_vae"], fill=len(name))
    return d


def test_several_overrides_are_candidates_and_the_first_found_is_case_insensitive_name_order(site) -> None:  # noqa: F811
    two_vaes(site)
    report = slot(select_bundle(site.settings, "ltx", picks={}), "video_vae")
    assert report.status == ov.SELECTED and report.candidates == ("A.safetensors", "b.safetensors")
    assert report.chosen == "A.safetensors" and report.picked is None and report.notes == ()
    assert picks.order(["b", "A", "a"]) == ["A", "a", "b"]


def test_a_pick_selects_its_candidate_and_changes_the_bundle_id(site) -> None:  # noqa: F811
    two_vaes(site)
    first = select_bundle(site.settings, "ltx", picks={})
    picked = select_bundle(site.settings, "ltx", picks={"video_vae": "b.safetensors"})
    assert slot(picked, "video_vae").chosen == "b.safetensors" and picked.bundle_id != first.bundle_id
    assert any(f.ref == "overrides/video_vae/b.safetensors" for f in picked.identity)
    assert picked.picks == {"video_vae": "b.safetensors"}


def test_the_chain_pick_gone_then_refused_then_the_default(site) -> None:  # noqa: F811
    d = two_vaes(site)
    gone = slot(select_bundle(site.settings, "ltx", picks={"video_vae": "c.safetensors"}), "video_vae")
    assert gone.chosen == "A.safetensors"
    assert gone.notes == ("the picked c.safetensors is not there any more", "using A.safetensors, the first usable one found")
    tmo.write_safetensors(d / "b.safetensors", STRUCT["audio_vae"])  # the pick now fails its checks
    refused = slot(select_bundle(site.settings, "ltx", picks={"video_vae": "b.safetensors"}), "video_vae")
    assert refused.chosen == "A.safetensors" and refused.notes[0].startswith("b.safetensors is refused: ")
    assert refused.notes[-1] == "using A.safetensors, the first usable one found"
    tmo.write_safetensors(d / "A.safetensors", STRUCT["audio_vae"])
    default = select_bundle(site.settings, "ltx", picks={"video_vae": "b.safetensors"})
    report = slot(default, "video_vae")
    assert report.status == ov.REJECTED and report.chosen is None
    assert report.notes[-1] == "using the shipped default (no override)"
    assert all(f.source == ov.DEFAULT for f in default.identity)


def test_director_pairs_in_subfolders_are_candidates(site) -> None:  # noqa: F811
    d = site.slot("director")
    for sub in ("zeta", "alpha"):
        tmo.write_model(d / sub / "model.gguf")
        tmo.write_mmproj(d / sub / "mmproj.gguf")
    first = select_bundle(site.settings, "director", picks={})
    assert slot(first, "director").chosen == "alpha"  # post-S13 L7: each subfolder is a language model of its name
    assert slot(first, "director").move_to == r".local\models\overrides\language\alpha"
    assert first.files[tmo.DIRECTOR.files[0]] == d / "alpha" / "model.gguf"
    assert any(f.ref == "overrides/director/model.gguf" for f in first.identity)  # the role and file name (L7)
    picked = select_bundle(site.settings, "director", picks={"director": "zeta"})
    assert picked.files[tmo.DIRECTOR.files[0]] == d / "zeta" / "model.gguf"
    assert picked.bundle_id == first.bundle_id  # the same bytes under another folder: the same model (L7)
    (d / "zeta" / "mmproj.gguf").unlink()
    fallback = slot(select_bundle(site.settings, "director", picks={"director": "zeta"}), "director")
    assert fallback.chosen == "alpha" and "incomplete: no vision projector (mmproj)" in fallback.notes[0]


def test_a_lora_kind_that_loads_once_is_picked_among_its_candidates(site) -> None:  # noqa: F811
    ltx_lora(site, "sheet-b")
    ltx_lora(site, "Sheet-a", tensors={**GOOD, **pair("transformer_blocks.0.attn1.to_k")})
    first = select_bundle(site.settings, "ltx", picks={})
    assert first.reference_sheet.id == "Sheet-a"
    report = slot(first, "lora:reference-sheet")
    assert report.candidates == ("Sheet-a", "sheet-b") and report.chosen == "Sheet-a"
    picked = select_bundle(site.settings, "ltx", picks={"lora:reference-sheet": "sheet-b"})
    assert picked.reference_sheet.id == "sheet-b"
    gone = select_bundle(site.settings, "ltx", picks={"lora:reference-sheet": "nope"})
    assert gone.reference_sheet.id == "Sheet-a" and "the picked nope is not used" in slot(gone, "lora:reference-sheet").notes[0]


def test_image_picks_and_their_fallback(tmp_path) -> None:
    models = tmp_path / "models"
    fakes.image_slot(models, lora=False)
    fakes.camera_lora(models / "lora" / "qwen-image-edit-2511", "b-angles")
    fakes.camera_lora(models / "lora" / "qwen-image-edit-2511", "a-angles")
    found = detect.scan_installed(models)
    chosen = found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS)
    assert (chosen.model.id, chosen.angle.id) == ("qwen-image-edit-2511", "a-angles")
    key = detect.lora_pick_key("qwen-image-edit", detect.CAMERA_ANGLES)
    chosen = found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS, {"image-model": "flux2-klein-4b"})
    assert chosen.model.id == "flux2-klein-4b" and chosen.angle is None and chosen.notes == ()
    chosen = found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS, {key: "b-angles", "image-model": "gone"})
    assert (chosen.model.id, chosen.angle.id) == ("qwen-image-edit-2511", "b-angles")
    assert chosen.notes == ("the picked image model gone is not usable (it is not installed any more); using "
                            "qwen-image-edit-2511, the first found",)


# --- LoRAs on and off (the Owner's scope addition) --------------------------------------------------------------


def test_ltx_loras_are_on_by_default_and_a_switched_off_one_is_not_fused(site) -> None:  # noqa: F811
    ltx_lora(site, "me", kind="identity")
    on = select_bundle(site.settings, "ltx", picks={})
    assert [lora.id for lora in on.cast_loras] == ["me"]  # post-S13 L1: loaded; fused for a cast that carries it
    off = select_bundle(site.settings, "ltx", picks={picks.lora_switch_key("ltx-2.5", "me"): "off"})
    assert off.cast_loras == () and slot(off, "lora/ltx-2.5/me").status == ov.OFF
    # An identity LoRA enters only its cast's bundle: the base bundle is the same either way, the cast's is not.
    assert off.bundle_id == on.bundle_id and on.loras == off.loras == ()
    assert select_bundle(site.settings, "ltx", picks={}, cast_loras=["me"]).bundle_id != on.bundle_id
    assert off.picks == {"lora-on:ltx-2.5:me": "off"}


def test_an_image_lora_of_no_known_role_is_off_until_switched_on_and_a_role_lora_can_be_switched_off(tmp_path) -> None:
    """Post-S13 L6: a system LoRA of no known role (downloaded\\image\\<model>\\lora\\) is off until switched on."""
    models = tmp_path / "models"
    fakes.image_slot(models / "downloaded", lora=False)
    loras = models / "downloaded" / "image" / "qwen-image-edit-2511" / "lora"
    fakes.camera_lora(loras, "style", readme=None)  # no camera tags: role other
    fakes.camera_lora(loras, "angles")
    found = detect.scan_installed(models)
    assert {x.id: x.role for x in found.loras} == {"angles": detect.CAMERA_ANGLES, "style": detect.OTHER_ROLE}
    chosen = found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS)
    assert chosen.angle.id == "angles" and chosen.extra == ()
    switched = {"lora-on:qwen-image-edit-2511:style": "on", "lora-on:qwen-image-edit-2511:angles": "off"}
    chosen = found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS, switched)
    assert chosen.angle is None and [x.id for x in chosen.extra] == ["style"]


# --- IATDN_DISABLE_OVERRIDES: the override slots and the image overlay -------------------------------------------


def test_disable_overrides_ignores_the_override_slots_and_the_image_overlay_but_not_the_ltx_loras(site, monkeypatch) -> None:  # noqa: F811
    """Post-S13 L6: ``1`` also ignores the image overlay (overrides\\image\\ and the old places); the system's
    downloaded\\image\\ stays; the LTX LoRAs (lora\\ltx-2.5\\, unchanged until L7) stay on."""
    two_vaes(site)
    ltx_lora(site, "ic-lora-ingredients")
    models = models_root(site)
    fakes.image_slot(models / "downloaded", qwen=False, lora=False)  # the system's klein
    fakes.image_slot(models / "overrides", flux=False, lora=False)  # the Owner's Qwen
    fakes.camera_lora(models / "overrides" / "image" / "flux2-klein-4b" / "lora", "mine", readme=None)
    monkeypatch.setenv(ov.DISABLE_ENV, "1")
    gpu = select_bundle(site.settings, "ltx", picks={})
    assert all(f.source == ov.DEFAULT for f in gpu.identity) and slot(gpu, "video_vae").status == ov.DISABLED
    assert gpu.reference_sheet is not None and gpu.reference_sheet.id == "ic-lora-ingredients"
    found = detect.installed(site.settings)
    assert [(m.id, m.source) for m in found.models] == [("flux2-klein-4b", "system")] and found.loras == ()
    assert found.note == "the image overrides are ignored (IATDN_DISABLE_OVERRIDES)"
    monkeypatch.setenv(ov.DISABLE_ENV, "image")  # named: the image overlay only
    assert slot(select_bundle(site.settings, "ltx", picks={}), "video_vae").status == ov.SELECTED
    assert [m.id for m in detect.installed(site.settings).models] == ["flux2-klein-4b"]
    monkeypatch.setenv(ov.DISABLE_ENV, "lora")  # named explicitly: the LTX LoRAs too
    assert select_bundle(site.settings, "ltx", picks={}).reference_sheet is None
    monkeypatch.delenv(ov.DISABLE_ENV)
    assert [(m.id, m.source) for m in detect.installed(site.settings).models] == [
        ("qwen-image-edit-2511", "override"), ("flux2-klein-4b", "system")]


# --- the GPU worker selects with the app's picks ------------------------------------------------------------------


def test_the_worker_reads_the_apps_picks_from_its_environment(site, monkeypatch) -> None:  # noqa: F811
    two_vaes(site)
    chosen = {"video_vae": "b.safetensors"}
    app = select_bundle(site.settings, "ltx", picks=chosen)
    monkeypatch.setenv(picks.PICKS_ENV, picks.to_env(chosen))
    assert select_bundle(site.settings, "ltx").bundle_id == app.bundle_id  # picks=None: the environment's
    monkeypatch.setenv(picks.PICKS_ENV, "not json")
    with pytest.raises(picks.PicksError):
        select_bundle(site.settings, "ltx")
