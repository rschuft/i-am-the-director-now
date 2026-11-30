"""Post-S13 L7: video and language models contained in their folders, overlaid part by part (the Owner's decisions of
2026-11-25: provenance, not kind; "Overrides should act like an overlay/replacement when available"; "Everything for a
model is contained in its folder"; video "handled the same way so we could offer more than one contained video model";
the director is a role).

Every model file is a tiny synthetic file in a scratch root (headers matter, values do not).
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import pytest

from i_am_the_director_now.models import containment, layout, overrides as ov
from i_am_the_director_now.models.downloader import fetch_bundle
from i_am_the_director_now.models.manifest import (
    DIRECTOR,
    LTX,
    VERIFIED,
    LockedBundle,
    LockedFile,
    ModelLock,
    read_bundle_manifest,
    resolved_entry,
    write_bundle_manifest,
)
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.training import export

from . import test_model_overrides as tmo
from .test_lora_slot import GOOD, pair, site  # noqa: F401 - the LoRA site (a transformer LoRAs bind to)

STRUCT = tmo.STRUCTURES
SLOTS = layout.VIDEO_PARTS


def models_of(site) -> Path:  # noqa: F811
    return site.settings.models_overrides_dir.parent


def move_to_new_layout(site) -> None:  # noqa: F811
    """What the L7 moves do: the lock's files into their places (renames), the old override slots into the system
    model's override folder, U5's LTX LoRAs into the system model's lora\\."""
    models = models_of(site)
    for path in LTX.files:
        old = models / "downloaded" / "ltx" / Path(*path.split("/"))
        new = models / "downloaded" / "video" / "ltx-2.5" / Path(*LTX.local(path).split("/"))
        new.parent.mkdir(parents=True, exist_ok=True)
        os.replace(old, new)
    for name in DIRECTOR.files:
        new = models / "downloaded" / "language" / "gemma-4-E2B" / name
        new.parent.mkdir(parents=True, exist_ok=True)
        os.replace(models / "downloaded" / "director" / name, new)
    for slot in SLOTS:
        old = models / "overrides" / slot
        if old.is_dir():
            new = models / "overrides" / "video" / "ltx-2.5" / slot
            new.parent.mkdir(parents=True, exist_ok=True)
            os.replace(old, new)
    old = models / "overrides" / "director"
    if old.is_dir():
        (models / "overrides" / "language").mkdir(parents=True, exist_ok=True)
        os.replace(old, models / "overrides" / "language" / "gemma-4-E2B")
    for entry in (sorted((models / "lora" / "ltx-2.5").iterdir()) if (models / "lora" / "ltx-2.5").is_dir() else ()):
        dest = models / "downloaded" / "video" / "ltx-2.5" / "lora" / entry.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(entry, dest)


def sheet_lora(folder: Path, kind: str = "reference-adapter") -> Path:
    """A LoRA folder of a known role (``manifest.toml`` ``kind``; since W37 the reference adapter's: the reference-sheet
    IC-LoRA these tests once used is refused)."""
    tmo.write_safetensors(folder / "lora.safetensors", GOOD)
    (folder / "manifest.toml").write_text(f'kind = "{kind}"\nstrength = 0.9\n', encoding="utf-8")
    return folder


def slot(bundle, name: str):
    return next(s for s in bundle.slots if s.slot == name)


# --- the moves keep the bundle ids (content-based identity) -----------------------------------------------------------


def test_bundle_ids_are_unchanged_by_the_move_to_the_new_layout(site) -> None:  # noqa: F811
    tmo.write_safetensors(site.slot("transformer") / "mine.safetensors", STRUCT["transformer"], fill=3)
    tmo.write_safetensors(site.slot("text_encoder") / "te.safetensors", STRUCT["text_encoder"], fill=4)
    tmo.write_model(site.slot("director") / "model.gguf", gemma4__attention__head_count=(4, 8))
    tmo.write_mmproj(site.slot("director") / "mmproj.gguf")
    sheet_lora(models_of(site) / "lora" / "ltx-2.5" / "licon-msr")
    before = [select_bundle(site.settings, "ltx", picks={}), select_bundle(site.settings, "director", picks={}),
              select_bundle(site.settings, "ltx", picks={}, reference_adapter=True)]  # fmt: skip
    assert before[0].source == "override" and before[1].source == "override"
    assert slot(before[0], "transformer").move_to == r".local\models\overrides\video\ltx-2.5\transformer"
    move_to_new_layout(site)
    after = [select_bundle(site.settings, "ltx", picks={}), select_bundle(site.settings, "director", picks={}),
             select_bundle(site.settings, "ltx", picks={}, reference_adapter=True)]  # fmt: skip
    assert [b.bundle_id for b in after] == [b.bundle_id for b in before]
    assert all(s.move_to is None for b in after for s in b.slots)
    new = models_of(site) / "overrides" / "video" / "ltx-2.5"
    assert after[0].files[LTX.files[0]] == new / "transformer" / "mine.safetensors"
    assert after[0].files[LTX.files[2]] == models_of(site) / "downloaded" / "video" / "ltx-2.5" / "video_vae" / \
        "ltx-2.5-video-vae-conv-bf16.safetensors"  # fmt: skip
    assert after[2].reference_adapter.ref == "lora/ltx-2.5/licon-msr/lora.safetensors"
    assert after[0].model == "ltx-2.5" and after[1].model == "gemma-4-E2B"


def test_the_manifest_rewritten_for_the_new_places_resolves_the_same_files(site) -> None:  # noqa: F811
    before = select_bundle(site.settings, "ltx", picks={})
    move_to_new_layout(site)
    entries = read_bundle_manifest(site.settings.bundle_manifest_file)
    downloaded = site.settings.models_downloaded_dir
    for name, spec in (("ltx", LTX), ("director", DIRECTOR)):
        files = tuple(LockedFile(f["path"], f["bytes"], f["sha256"], VERIFIED) for f in entries[name]["files"])
        bundle = LockedBundle(spec.label, spec.repo_id, entries[name]["revision"], spec.gated, files)
        entries[name] = resolved_entry(name, bundle, downloaded.joinpath(*spec.directory.split("/")), "t")
    write_bundle_manifest(site.settings.bundle_manifest_file, entries)
    assert entries["ltx"]["files"][0]["local_path"].endswith(r"video\ltx-2.5\transformer\ltx-2.5-22b-distilled-transformer-bf16.safetensors")
    assert select_bundle(site.settings, "ltx", picks={}).bundle_id == before.bundle_id


# --- the overlay, part by part ------------------------------------------------------------------------------------


def test_a_partial_override_replaces_its_part_and_inherits_the_rest(site) -> None:  # noqa: F811
    move_to_new_layout(site)
    default = select_bundle(site.settings, "ltx", picks={})
    part = models_of(site) / "overrides" / "video" / "ltx-2.5" / "video_vae"
    tmo.write_safetensors(part / "vae-b.safetensors", STRUCT["video_vae"], fill=9)
    gpu = select_bundle(site.settings, "ltx", picks={})
    sources = {f.role: f.source for f in gpu.identity}
    assert sources == {LTX.files[0]: "default", LTX.files[1]: "default", LTX.files[2]: "override",
                       LTX.files[3]: "default", LTX.files[4]: "default"}  # fmt: skip
    assert gpu.bundle_id != default.bundle_id
    assert next(f for f in gpu.identity if f.source == "override").ref == "overrides/video_vae/vae-b.safetensors"
    (part / "vae-b.safetensors").unlink()
    assert select_bundle(site.settings, "ltx", picks={}).bundle_id == default.bundle_id  # back to the system part


def test_a_second_system_file_beside_the_lock_is_a_candidate_the_lock_file_the_default(site) -> None:  # noqa: F811
    move_to_new_layout(site)
    default = select_bundle(site.settings, "ltx", picks={})
    folder = models_of(site) / "downloaded" / "video" / "ltx-2.5" / "audio_vae"
    tmo.write_safetensors(folder / "another-audio-vae.safetensors", STRUCT["audio_vae"], fill=7)
    first = select_bundle(site.settings, "ltx", picks={})
    report = slot(first, "audio_vae")
    assert report.candidates == ("ltx-2.5-audio-vae-bf16.safetensors", "another-audio-vae.safetensors")
    assert report.chosen == "ltx-2.5-audio-vae-bf16.safetensors" and first.bundle_id == default.bundle_id
    picked = select_bundle(site.settings, "ltx", picks={"audio_vae": "another-audio-vae.safetensors"})
    assert picked.bundle_id != default.bundle_id
    assert any(f.ref == "downloaded/audio_vae/another-audio-vae.safetensors" for f in picked.identity)


def test_a_second_video_model_names_its_base_and_inherits_its_missing_parts(site) -> None:  # noqa: F811
    move_to_new_layout(site)
    tmo.write_safetensors(site.slot("video/ltx-2.5/transformer") / "mine.safetensors", STRUCT["transformer"], fill=3)
    default = select_bundle(site.settings, "ltx", picks={})
    other = models_of(site) / "downloaded" / "video" / "ltx-remix"
    tmo.write_safetensors(other / "transformer" / "remix.safetensors", STRUCT["transformer"], fill=5)
    (other / "video-model.toml").write_text('base = "ltx-2.5"\n', encoding="utf-8")
    first = select_bundle(site.settings, "ltx", picks={})
    assert first.model == "ltx-2.5" and first.bundle_id == default.bundle_id  # override models first
    assert slot(first, "video-model").candidates == ("ltx-2.5", "ltx-remix")
    chosen = select_bundle(site.settings, "ltx", picks={"video-model": "ltx-remix"})
    assert chosen.model == "ltx-remix" and chosen.picks == {"video-model": "ltx-remix"}
    files = {f.role: f for f in chosen.identity}
    assert files[LTX.files[0]].path == other / "transformer" / "remix.safetensors"
    assert files[LTX.files[1]] == {f.role: f for f in default.identity}[LTX.files[1]]  # inherited from the base
    remix = next(m for m in chosen.catalog if m.name == "ltx-remix")
    assert remix.base == "ltx-2.5" and remix.family == "ltx" and "text_encoder" in remix.inherited
    # A complete-less folder without a base is shown, never used; a pick of it falls back to the first found.
    (other / "video-model.toml").unlink()
    fallback = select_bundle(site.settings, "ltx", picks={"video-model": "ltx-remix"})
    report = slot(fallback, "video-model")
    assert fallback.model == "ltx-2.5" and "incomplete: no text_encoder" in report.notes[0]
    assert report.notes[-1] == "using ltx-2.5, the first usable one found"


def test_a_video_model_of_another_family_is_shown_and_never_loaded(site) -> None:  # noqa: F811
    move_to_new_layout(site)
    wan = models_of(site) / "overrides" / "video" / "wan-2.2"
    for part in SLOTS:
        tmo.write_safetensors(wan / part / "x.safetensors", {"patch_embedding.weight": ("BF16", [2, 2])})
    gpu = select_bundle(site.settings, "ltx", picks={"video-model": "wan-2.2"})
    model = next(m for m in gpu.catalog if m.name == "wan-2.2")
    assert model.family == "wan" and "family Wan not supported yet" in model.refused
    assert gpu.model == "ltx-2.5" and all(f.source == "default" for f in gpu.identity)
    assert "family Wan not supported yet" in slot(gpu, "video-model").notes[0]
    (wan / "video-model.toml").write_text('family = "hunyuan-video"\n', encoding="utf-8")
    assert "HunyuanVideo not supported yet" in next(
        m for m in select_bundle(site.settings, "ltx", picks={}).catalog if m.name == "wan-2.2").refused  # fmt: skip


def test_a_base_cycle_or_a_missing_base_is_refused(tmp_path) -> None:
    models = tmp_path / "models"
    for name, base in (("a", "b"), ("b", "a"), ("c", "nowhere")):
        folder = models / "downloaded" / "video" / name
        tmo.write_safetensors(folder / "transformer" / "t.safetensors", STRUCT["transformer"])
        (folder / "video-model.toml").write_text(f'base = "{base}"\n', encoding="utf-8")
    found = {m.name: m for m in containment.scan_video(models)}
    assert "leads back to this model" in found["a"].refused or "is not usable" in found["a"].refused
    assert "is not installed" in found["c"].refused


# --- LoRAs inside the model ----------------------------------------------------------------------------------------


def test_system_loras_of_no_known_role_are_off_until_switched_and_override_ones_on(site) -> None:  # noqa: F811
    move_to_new_layout(site)
    models = models_of(site)
    tmo.write_safetensors(models / "downloaded" / "video" / "ltx-2.5" / "lora" / "sys-look" / "a.safetensors", GOOD)
    tmo.write_safetensors(models / "overrides" / "video" / "ltx-2.5" / "lora" / "my-look" / "b.safetensors",
                          {**GOOD, **pair("transformer_blocks.0.attn1.to_k")})  # fmt: skip
    gpu = select_bundle(site.settings, "ltx", picks={})
    # Post-S13 W23: no declared role, so a plain video LoRA, fused into every bundle (not per segment cast).
    assert [lo.id for lo in gpu.loras] == ["my-look"] and gpu.cast_loras == ()
    off = slot(gpu, "lora/ltx-2.5/sys-look")
    assert off.status == ov.OFF and off.reason == ov.SWITCHED_OFF_DEFAULT and off.source == "system"
    on = select_bundle(site.settings, "ltx", picks={"lora-on:ltx-2.5:sys-look": "on"})
    assert [lo.id for lo in on.loras] == ["my-look", "sys-look"]


def test_an_override_lora_of_the_same_name_replaces_the_system_one(site) -> None:  # noqa: F811
    move_to_new_layout(site)
    models = models_of(site)
    sheet_lora(models / "downloaded" / "video" / "ltx-2.5" / "lora" / "licon-msr")
    mine = sheet_lora(models / "overrides" / "video" / "ltx-2.5" / "lora" / "licon-msr")
    gpu = select_bundle(site.settings, "ltx", picks={})
    assert gpu.reference_adapter.path == mine / "lora.safetensors"
    replaced = [s for s in gpu.slots if s.status == ov.REPLACED]
    assert len(replaced) == 1 and "has a LoRA of that name too" in replaced[0].reason


def test_an_image_base_folder_in_the_old_overrides_lora_is_no_refused_ltx_lora(site) -> None:  # noqa: F811
    """The L6-noted misleading note: overrides\\lora\\<image base>\\ was reported as a refused LTX LoRA."""
    folder = site.settings.models_overrides_dir / "lora" / "flux2-klein-4b" / "t2i"
    tmo.write_safetensors(folder / "x.safetensors", GOOD)
    gpu = select_bundle(site.settings, "ltx", picks={})
    assert not [s for s in gpu.slots if "flux2-klein-4b" in s.slot]


# --- trained LoRAs --------------------------------------------------------------------------------------------------


def _trained(trained: Path, actor: str, family: str, n: int = 1) -> None:
    weights = tmo.write_safetensors(trained.parent / f"{actor}.w.safetensors", GOOD)
    meta = export.metadata_for(trigger=actor[-4:], actor_id=actor, job_id="j", steps=1, recipe={}, trainer="t",
                               dataset={}, base_model="LTX-2.5 dev", family=family)  # fmt: skip
    export.install(trained, actor, f"{actor}-{n}", weights, meta)


def test_trained_loras_are_offered_only_for_a_video_model_of_their_family(site) -> None:  # noqa: F811
    move_to_new_layout(site)
    models = models_of(site)
    assert site.settings.trained_lora_dir == models / "overrides" / "video" / "ltx-2.5" / "trained"
    _trained(site.settings.trained_lora_dir, "actor_aa", "ltx")
    _trained(site.settings.trained_lora_dir, "actor_bb", "wan")  # its header says another family
    _trained(site.settings.trained_lora_dir, "actor_cc", "ltx")  # retires nothing: another actor
    gpu = select_bundle(site.settings, "ltx", picks={})
    assert [lo.id for lo in gpu.cast_loras] == ["actor_aa-1", "actor_cc-1"] and gpu.loras == ()
    assert gpu.cast_loras[0].ref == "overrides/video/ltx-2.5/trained/actor_aa-1/actor_aa-1.safetensors"
    assert "offered only for a video model of that family" in slot(gpu, "trained/actor_bb-1").reason
    _trained(site.settings.trained_lora_dir, "actor_aa", "ltx", 2)  # a second training retires the first
    assert (site.settings.trained_lora_dir / "retired" / "actor_aa-1").is_dir()
    assert "retired" not in {s.slot.split("/")[-1] for s in select_bundle(site.settings, "ltx", picks={}).slots}


def _video_rows(site, planned, identity_hold=None) -> dict:  # noqa: ANN001, F811
    from i_am_the_director_now.application.models_in_use import ModelsContext, video_group

    ctx = ModelsContext(site.settings, frozenset(), dict, lambda picks: None, None, None,
                        {planned.bundle_id: planned}, planned.bundle_id, {})  # fmt: skip
    group = video_group(ctx, planned=planned, loaded_id=None, scene_id=None, identity_hold=identity_hold)
    return {c["id"]: c for c in group["components"]}


def test_a_refused_trained_lora_shows_the_folder_it_really_is_in(site) -> None:  # noqa: F811
    """W4 (review at de5dbc5): Settings > Models showed <state>\\training\\loras\\<id> (the folder of before post-S13 L7)
    for a refused trained LoRA; it is in the video model's trained\\<id>\\, like the offered ones."""
    move_to_new_layout(site)
    _trained(site.settings.trained_lora_dir, "actor_aa", "ltx")
    _trained(site.settings.trained_lora_dir, "actor_bb", "wan")  # refused: trained on another family
    gpu = select_bundle(site.settings, "ltx", picks={})
    trained = r".local\models\overrides\video\ltx-2.5\trained"
    assert slot(gpu, "trained/actor_bb-1").where == trained + r"\actor_bb-1"
    assert slot(gpu, "trained/actor_aa-1").where == trained + r"\actor_aa-1"
    rows = _video_rows(site, gpu)
    refused = rows["refused:trained/actor_bb-1"]
    assert refused["path"] == trained + r"\actor_bb-1" and refused["source"] == "trained"
    assert refused["state"] == "refused" and "training" not in refused["path"].split("\\")
    assert rows["lora:actor_aa-1"]["path"].startswith(trained + r"\actor_aa-1")


def test_under_a_state_root_a_trained_lora_is_shown_below_it_never_as_an_absolute_path(site, tmp_path) -> None:  # noqa: F811
    move_to_new_layout(site)
    folder = tmp_path / "state" / "models" / "overrides" / "video" / "ltx-2.5" / "trained"
    assert ov._trained_spot(folder / "actor_x-1", models_of(site)) == \
        r"<state>\models\overrides\video\ltx-2.5\trained\actor_x-1"  # fmt: skip


def test_the_identity_hold_loras_are_in_use_only_while_identity_hold_uses_them(site) -> None:  # noqa: F811
    """W4 (review at de5dbc5): with identity hold off, the MSR adapter read "in use" (green) although no scene loads
    it; the row says what is true. W37: an IC-LoRA reference sheet (Ingredients) is refused, never loaded or fused."""
    from i_am_the_director_now.application.models_in_use import HOLD_OFF_NOTE
    from i_am_the_director_now.models.lora import RETIRED_IC_LORA

    move_to_new_layout(site)
    models = models_of(site)
    sheet_lora(models / "overrides" / "video" / "ltx-2.5" / "lora" / "ic-lora-ingredients", "reference-sheet")
    sheet_lora(models / "overrides" / "video" / "ltx-2.5" / "lora" / "licon-msr")
    plain = select_bundle(site.settings, "ltx", picks={})
    adapter = f"lora:{plain.reference_adapter.id}"
    off = _video_rows(site, plain, (False, None))
    assert off[adapter]["state"] == "not used" and off[adapter]["notes"] == [HOLD_OFF_NOTE]
    on = _video_rows(site, plain, (True, "msr"))
    assert on[adapter]["state"] == "in use"
    held = select_bundle(site.settings, "ltx", picks={}, reference_adapter=True)
    assert _video_rows(site, held, (True, "msr"))[adapter]["notes"] == []  # fused into the bundle the scene renders on
    assert _video_rows(site, plain)[adapter]["state"] == "in use"  # not told: as before
    refused = slot(plain, "lora/ltx-2.5/ic-lora-ingredients")
    assert refused.status == "rejected" and RETIRED_IC_LORA in refused.reason
    assert all(lora.id != "ic-lora-ingredients" for b in (plain, held) for lora in (*b.loras, *b.cast_loras))


# --- the language model --------------------------------------------------------------------------------------------


def test_the_model_and_its_projector_are_told_apart_by_header_with_their_original_names(tmp_path) -> None:
    folder = tmp_path / "lang"
    model = tmo.write_model(folder / "gemma-4-E2B-it-heron-Q4_K_M.gguf")
    mmproj = tmo.write_mmproj(folder / "mmproj-gemma-4-E2B-F16.gguf")
    roles, how = containment.classify_gguf([mmproj, model])
    assert roles == {"model": model, "mmproj": mmproj} and how == {"model": "header", "mmproj": "header"}


def test_without_header_information_the_smaller_file_is_the_projector(tmp_path) -> None:
    folder = tmp_path / "lang"
    big = tmo.write_model(folder / "a.gguf", general__architecture=None)
    small = tmo.write_mmproj(folder / "b.gguf", general__architecture=None, general__type=None)
    assert big.stat().st_size > small.stat().st_size
    roles, how = containment.classify_gguf([big, small])
    assert roles == {"model": big, "mmproj": small} and how["mmproj"] == "size (the smaller file)"


def test_ambiguous_language_folders_are_shown_and_not_used(tmp_path) -> None:
    folder = tmp_path / "lang"
    a, b = tmo.write_model(folder / "a.gguf"), tmo.write_model(folder / "b.gguf")
    with pytest.raises(containment.ModelRefused, match="ambiguous"):
        containment.classify_gguf([a, b])
    c = tmo.write_model(folder / "c.gguf", general__architecture=None)
    shutil.copyfile(c, folder / "d.gguf")
    with pytest.raises(containment.ModelRefused, match="same size"):
        containment.classify_gguf([c, folder / "d.gguf"])
    with pytest.raises(containment.ModelRefused, match="does not say"):
        containment.classify_gguf([c])


def test_a_language_override_with_original_names_overlays_the_system_model(site) -> None:  # noqa: F811
    move_to_new_layout(site)
    default = select_bundle(site.settings, "director", picks={})
    folder = models_of(site) / "overrides" / "language" / "gemma-4-E2B"
    tmo.write_model(folder / "gemma-4-E2B-it-verdant-Q4_K_M.gguf", gemma4__attention__head_count=(4, 8))
    director = select_bundle(site.settings, "director", picks={})
    assert director.model == "gemma-4-E2B" and director.bundle_id != default.bundle_id
    assert director.files[DIRECTOR.files[0]] == folder / "gemma-4-E2B-it-verdant-Q4_K_M.gguf"
    assert director.files[DIRECTOR.files[1]] == default.files[DIRECTOR.files[1]]  # the system projector
    tmo.write_mmproj(folder / "mmproj-F16.gguf")
    other = models_of(site) / "overrides" / "language" / "zz-other"
    tmo.write_model(other / "m.gguf")
    tmo.write_mmproj(other / "p.gguf")
    both = select_bundle(site.settings, "director", picks={})
    assert slot(both, "director").candidates == ("gemma-4-E2B", "zz-other")  # override first, name order
    assert select_bundle(site.settings, "director", picks={"director": "zz-other"}).model == "zz-other"


# --- IATDN_DISABLE_OVERRIDES=1: the whole overlay ---------------------------------------------------------------------


def test_disable_ignores_the_whole_overlay_and_keeps_the_system_loras(site, monkeypatch) -> None:  # noqa: F811
    move_to_new_layout(site)
    models = models_of(site)
    default = select_bundle(site.settings, "ltx", picks={})
    tmo.write_safetensors(site.slot("video/ltx-2.5/transformer") / "mine.safetensors", STRUCT["transformer"], fill=3)
    mine = models / "overrides" / "video" / "mine-only"
    for part in SLOTS:
        tmo.write_safetensors(mine / part / "x.safetensors", STRUCT[part], fill=2)
    tmo.write_safetensors(models / "overrides" / "video" / "ltx-2.5" / "lora" / "my-look" / "b.safetensors", GOOD)
    sheet_lora(models / "downloaded" / "video" / "ltx-2.5" / "lora" / "licon-msr")
    _trained(site.settings.trained_lora_dir, "actor_aa", "ltx")
    listed: list[Path] = []
    real = Path.iterdir

    def spy(self):
        listed.append(self)
        return real(self)

    monkeypatch.setattr(Path, "iterdir", spy)
    gpu = select_bundle(site.settings, "ltx", disabled=frozenset(ov.DISABLE_ALL), picks={})
    assert [m.name for m in gpu.catalog] == ["ltx-2.5"] and gpu.loras == ()
    assert gpu.reference_adapter is not None  # a system LoRA stays
    assert {f.role: f for f in gpu.identity} == {f.role: f for f in default.identity}
    trained = site.settings.trained_lora_dir
    assert not [p for p in listed if p == trained or trained in p.parents]  # never listed
    assert not [p for p in listed if p == mine or p == models / "overrides" / "video" / "ltx-2.5"]  # never listed
    assert slot(gpu, "transformer").status == ov.DISABLED


def test_a_model_folder_is_never_listed_itself(site, monkeypatch) -> None:  # noqa: F811
    """Only a model folder's own sub-paths are addressed (its trained\\ is the Owner's private cast data)."""
    move_to_new_layout(site)
    tmo.write_safetensors(site.slot("video/ltx-2.5/transformer") / "mine.safetensors", STRUCT["transformer"], fill=3)
    listed: list[Path] = []
    real = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: listed.append(self) or real(self))
    select_bundle(site.settings, "ltx", disabled=frozenset({"trained"}), picks={})
    for tree in ("overrides", "downloaded"):
        assert models_of(site) / tree / "video" / "ltx-2.5" not in listed


def test_the_training_checkpoint_folder_is_no_part_no_lora_and_keeps_the_bundle_ids(site, monkeypatch) -> None:  # noqa: F811
    """Post-S13 T1: the trainer's dev transformer lives in the system video model, ``downloaded\\video\\ltx-2.5\\
    training\\`` (``Settings.training_models_dir``); the model scan never reads that folder, so nothing in it is a render
    part or a LoRA, and every bundle id stays what it was without it."""
    from i_am_the_director_now.models import training_assets as assets

    move_to_new_layout(site)
    models = models_of(site)
    before = [select_bundle(site.settings, "ltx", picks={}),
              select_bundle(site.settings, "ltx", picks={}, reference_adapter=True)]  # fmt: skip
    training = models / "downloaded" / "video" / "ltx-2.5" / "training"
    assert site.settings.training_models_dir == training == layout.training_dir(models)
    dev = assets.asset_path(site.settings)
    assert dev == training / "diffusion_models" / "ltx-2.5-22b-dev-transformer-bf16.safetensors"
    tmo.write_safetensors(dev, STRUCT["transformer"], fill=5)  # a transformer-shaped checkpoint
    tmo.write_safetensors(training / "lora" / "x" / "lora.safetensors", GOOD)  # even a LoRA-shaped folder inside
    (training / ".cache" / "huggingface" / "download").mkdir(parents=True)
    assert assets.status(site.settings)["state"] == "wrong-size"  # the trainer's check finds it at the new place
    listed: list[Path] = []
    real = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: listed.append(self) or real(self))
    after = [select_bundle(site.settings, "ltx", picks={}),
             select_bundle(site.settings, "ltx", picks={}, reference_adapter=True)]  # fmt: skip
    assert [b.bundle_id for b in after] == [b.bundle_id for b in before]
    assert not [p for p in listed if p == training or training in p.parents]  # never read by the scan
    files = [f.path for b in after for f in b.identity] + [f.path for m in after[0].catalog for part in m.parts.values()
                                                            for f in part]  # fmt: skip
    assert files and not [p for p in files if training in Path(p).parents]
    assert not [lo for b in after for lo in b.loras if training in Path(lo.path).parents]
    assert not [f for m in after[0].catalog for f in m.loras if f.path == training or training in f.path.parents]
    assert [m.name for m in after[0].catalog] == ["ltx-2.5"] and not [s for s in after[0].slots if "training" in s.slot]


# --- the downloader places a file in its part folder -----------------------------------------------------------------


class FakeHub:
    def __init__(self, data: dict[str, bytes]) -> None:
        self.data, self.downloads = data, []

    def resolve(self, spec, revision):
        raise AssertionError("the lock covers the spec")

    def check_access(self, spec) -> None:
        pass

    def download(self, spec, revision, path, local_dir) -> None:
        self.downloads.append(path)
        target = Path(local_dir).joinpath(*path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.data[path])


def test_the_downloader_places_files_in_part_folders_and_keeps_an_old_layout_in_place(tmp_path) -> None:
    data = {p: f"file {i}".encode() for i, p in enumerate(LTX.files)}
    files = tuple(LockedFile(p, len(d), hashlib.sha256(d).hexdigest(), VERIFIED) for p, d in data.items())
    lock = ModelLock({"ltx": LockedBundle(LTX.label, LTX.repo_id, "4" * 40, True, files)})
    downloaded = tmp_path / "downloaded"
    old = downloaded / "ltx" / "vae" / "ltx-2.5-audio-vae-bf16.safetensors"  # one file still in U5's folder
    old.parent.mkdir(parents=True)
    old.write_bytes(data[LTX.files[3]])
    hub = FakeHub(data)
    from i_am_the_director_now.models.manifest import local_file

    result = fetch_bundle(LTX, lock, lambda: None, downloaded / "video" / "ltx-2.5", hub, log=lambda line: None,
                          disk_free=lambda p: 1 << 50, found=lambda item: local_file(downloaded, LTX, item.path))  # fmt: skip
    assert LTX.files[3] not in hub.downloads and old.is_file()  # verified where it is, not fetched again
    root = downloaded / "video" / "ltx-2.5"
    assert (root / "transformer" / "ltx-2.5-22b-distilled-transformer-bf16.safetensors").is_file()
    assert (root / "video_vae" / "ltx-2.5-video-vae-conv-bf16.safetensors").is_file()
    assert not (root / "diffusion_models").exists() and not (root / "vae").exists()
    assert result.places[LTX.files[3]] == old


def test_the_video_model_pick_reaches_the_gpu_worker_with_the_other_video_picks() -> None:
    from i_am_the_director_now.application.models_in_use import is_video_key
    from i_am_the_director_now.models.resolver import used_pick_keys

    assert used_pick_keys("ltx")("video-model") and is_video_key("video-model")
    assert not used_pick_keys("director")("video-model") and used_pick_keys("director")("director")
