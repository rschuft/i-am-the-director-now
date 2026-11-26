"""LoRA auto-detection (post-S13 L1a): the manifest became optional; kind, base model and trigger come from the header.

Synthetic header-only files (tests/unit/test_lora_slot.py's tiny transformer): kohya identity metadata, an MSR slot
embedding and Lightricks' IC-LoRA metadata (the keys the real Ingredients 0.9 header carries:
``reference_downscale_factor`` and ``model_version``). The Owner's override folders are never written: detections are
recorded in the app's database.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from i_am_the_director_now.domain.runtime import record_lora_detections
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models import lora as ml
from i_am_the_director_now.models import overrides as ov
from i_am_the_director_now.models.formats import read_safetensors_header
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.persistence.cast import CastRows
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from . import test_model_overrides as tmo
from .test_lora_slot import GOOD, add_lora, lora_reports, site  # noqa: F401 - the site fixture

SLOT = {f"diffusion_model.reference_slot_embedding.{n}": ("F32", s) for n, s in
        (("frequencies", [16]), ("net.0.weight", [256, 33]), ("net.0.bias", [256]), ("net.2.weight", [128, 256]),
         ("net.2.bias", [128]))}  # fmt: skip
KOHYA = {"ss_tag_frequency": json.dumps({"10_ohwx woman": {"ohwx woman": 24, "smiling": 7, "outdoors": 3}}),
         "ss_base_model_version": "ltx2.5", "ss_dataset_dirs": json.dumps({"10_ohwx woman": {"n_repeats": 10}})}  # fmt: skip
INGREDIENTS = {"reference_downscale_factor": "1", "model_version": "2.5", "license": "LTX-2.x Community License"}


def _file(site, name: str, tensors: dict, metadata: dict | None = None, folder: bool = True) -> Path:
    base = site.slot("lora") / name if folder else site.slot("lora")
    path = base / (f"{name}.safetensors" if not folder else "lora.safetensors")
    tmo.write_safetensors(path, tensors, metadata=metadata or {"config": "{}"})
    return path


def _loaded(site, **kw) -> dict:
    gpu = select_bundle(site.settings, "ltx", **kw)
    return {lora.id: lora for lora in (*gpu.loras, *gpu.cast_loras, gpu.reference_adapter, gpu.reference_sheet)
            if lora is not None}  # fmt: skip


def test_detect_reads_kind_base_model_and_trigger_from_the_header(tmp_path) -> None:
    kohya = read_safetensors_header(tmo.write_safetensors(tmp_path / "k.safetensors", GOOD, metadata=KOHYA))
    found = ml.detect(kohya)
    assert (found.kind, found.base_model, found.trigger, found.strength) == ("identity", "ltx2.5", "ohwx woman", 1.0)
    assert found.evidence["trigger"].startswith("header ss_tag_frequency") and found.evidence["strength"] == "default"
    folder_only = {"ss_dataset_dirs": json.dumps({"5_sks man": {"n_repeats": 5}})}
    header = read_safetensors_header(tmo.write_safetensors(tmp_path / "d.safetensors", GOOD, metadata=folder_only))
    assert ml.detect(header).trigger == "sks man" and "ss_dataset_dirs" in ml.detect(header).evidence["trigger"]
    ours = {"iatdn.trigger": "annakzq", "iatdn.base_model": "Lightricks/LTX-2.5", "modelspec.trigger_phrase": "x"}
    header = read_safetensors_header(tmo.write_safetensors(tmp_path / "o.safetensors", GOOD, metadata=ours))
    assert (ml.detect(header).trigger, ml.detect(header).base_model) == ("annakzq", "Lightricks/LTX-2.5")
    spec = {"modelspec.trigger_phrase": "zxq person", "modelspec.architecture": "ltx-video-2/lora"}
    header = read_safetensors_header(tmo.write_safetensors(tmp_path / "m.safetensors", GOOD, metadata=spec))
    assert (ml.detect(header).trigger, ml.detect(header).base_model) == ("zxq person", "ltx-video-2/lora")
    bare = ml.detect(read_safetensors_header(tmo.write_safetensors(tmp_path / "b.safetensors", GOOD)))
    assert bare.trigger is None and bare.base_model == ml.NOT_DECLARED and bare.kind == "identity"
    msr = read_safetensors_header(tmo.write_safetensors(tmp_path / "s.safetensors", {**GOOD, **SLOT},
                                                        metadata={"reference_slot_embedding_dim": "128"}))  # fmt: skip
    assert ml.detect(msr).kind == "reference-adapter" and "reference_slot_embedding" in ml.detect(msr).evidence["kind"]
    sheet = read_safetensors_header(tmo.write_safetensors(tmp_path / "i.safetensors", GOOD, metadata=INGREDIENTS))
    assert (ml.detect(sheet).kind, ml.detect(sheet).base_model) == ("reference-sheet", "LTX-2.5")
    manifest = ml.detect(sheet, {"kind": "identity", "strength": 0.5, "trigger": "t"})
    assert (manifest.kind, manifest.strength, manifest.trigger) == ("identity", 0.5, "t")
    assert manifest.evidence["kind"] == manifest.evidence["strength"] == "manifest.toml"


def test_unrecognisable_files_are_refused_naming_the_file_and_what_is_missing(site) -> None:
    _file(site, "odd", {**GOOD, "something.else": ("BF16", [2, 2])})
    _file(site, "notalora", {"model.diffusion_model.proj_out.weight": ("BF16", [16, 32])})
    reports = lora_reports(select_bundle(site.settings, "ltx"))
    odd = reports["lora/odd"].reason
    assert odd.startswith("lora.safetensors has 1 non-LoRA tensor(s) (e.g. something.else)") and "manifest.toml" in odd
    assert "not recognised as a LoRA: it has no LoRA factor pairs" in reports["lora/notalora"].reason
    assert reports["lora/odd"].status == reports["lora/notalora"].status == ov.REJECTED


def test_manifest_free_folders_and_loose_files_load_with_detected_values(site) -> None:
    _file(site, "anna", GOOD, KOHYA)
    _file(site, "msr-v2", {**GOOD, **SLOT}, folder=False)
    _file(site, "ingredients", GOOD, INGREDIENTS, folder=False)
    loaded = _loaded(site, reference_sheet=True)
    anna = loaded["anna"]
    assert (anna.kind, anna.trigger, anna.strength, anna.ref) == ("identity", "ohwx woman", 1.0,
                                                                   "overrides/lora/anna/lora.safetensors")  # fmt: skip
    assert dict(anna.detected)["kind"].startswith("LoRA factor pairs only")
    assert loaded["msr-v2"].kind == "reference-adapter" and loaded["msr-v2"].ref == "overrides/lora/msr-v2.safetensors"
    assert loaded["ingredients"].kind == "reference-sheet" and loaded["ingredients"].base_model == "LTX-2.5"
    report = lora_reports(select_bundle(site.settings, "ltx"))["lora/anna"]
    assert report.status == ov.SELECTED and report.manifest["trigger"] == "ohwx woman"
    assert report.manifest["detected"]["trigger"].startswith("header ss_tag_frequency")
    assert anna.to_json()["detected"]["kind"].startswith("LoRA factor pairs")
    # Nothing was written into the Owner's override folders.
    assert sorted(p.name for p in site.slot("lora").rglob("*")) == ["anna", "ingredients.safetensors", "lora.safetensors",
                                                                    "msr-v2.safetensors"]  # fmt: skip


def test_a_full_manifest_keeps_its_values_and_the_bundle_id(site) -> None:
    folder = add_lora(site, "anna", kind="identity", strength=0.8)
    tmo.write_safetensors(folder / "lora.safetensors", GOOD, metadata=KOHYA)  # its metadata says otherwise
    lora = select_bundle(site.settings, "ltx").cast_loras[0]  # post-S13 L1: loaded, fused per segment cast
    assert (lora.trigger, lora.strength, lora.base_model) == ("ohwx", 0.8, "LTX-2.5 distilled")  # the manifest's
    assert all(source == "manifest.toml" for _, source in lora.detected) and "detected" not in lora.to_json()
    # The bundle identity entry is I3's, field for field: a LoRA with a full manifest keeps its bundle id.
    assert lora.identity_entry() == [lora.id, lora.ref, lora.bytes, lora.sha256, 0.8, "identity", lora.format.descriptor,
                                     recipe.LORA_FUSE_RULE]  # fmt: skip


def test_a_partial_manifest_overrides_only_what_it_says(site) -> None:
    folder = site.slot("lora") / "anna"
    tmo.write_safetensors(folder / "lora.safetensors", GOOD, metadata=KOHYA)
    (folder / "manifest.toml").write_text('strength = 0.6\ntrigger = "anna woman"\n', encoding="utf-8")
    lora = _loaded(site)["anna"]
    assert (lora.kind, lora.strength, lora.trigger, lora.base_model) == ("identity", 0.6, "anna woman", "ltx2.5")
    evidence = dict(lora.detected)
    assert evidence["strength"] == evidence["trigger"] == "manifest.toml" and evidence["base_model"].startswith("header")


def test_a_loose_file_and_a_folder_of_the_same_name_conflict(site) -> None:
    _file(site, "anna", GOOD)
    _file(site, "anna", GOOD, folder=False)
    reports = lora_reports(select_bundle(site.settings, "ltx"))
    assert "a LoRA folder 'anna' exists too" in reports["lora/anna.safetensors"].reason
    assert reports["lora/anna"].status == ov.SELECTED


def test_detections_are_recorded_in_the_apps_database(site, tmp_path) -> None:
    _file(site, "anna", GOOD, KOHYA)
    _file(site, "ingredients", GOOD, INGREDIENTS, folder=False)
    gpu = select_bundle(site.settings, "ltx")
    media = tmp_path / "media"
    store = SqliteSceneStore.open(tmp_path / "state.sqlite3", MediaRoots(media / "u", media / "s", media / "p"))
    try:
        record_lora_detections(store, gpu)
        rows = {r["lora_id"]: r for r in CastRows(store).lora_detections()}
        assert set(rows) == {"anna", "ingredients"}  # the sheet LoRA is recorded though only its hold bundle fuses it
        assert (rows["anna"]["kind"], rows["anna"]["trigger"]) == ("identity", "ohwx woman")
        assert rows["ingredients"]["kind"] == "reference-sheet" and rows["ingredients"]["evidence"]["kind"].startswith(
            "header metadata reference_downscale_factor")  # fmt: skip
        record_lora_detections(store, gpu)  # again: one row per file and id
        assert len(CastRows(store).lora_detections()) == 2
    finally:
        store.close()


REAL = Path(__file__).resolve().parents[2] / ".local" / "models" / "overrides" / "lora"


@pytest.mark.parametrize(("folder", "kind"), [("ic-lora-ingredients", "reference-sheet"),
                                              ("licon-msr-v2", "reference-adapter")])  # fmt: skip
def test_the_real_identity_hold_headers_are_detected(folder: str, kind: str) -> None:
    """Header-only reads of the Owner's installed files when present (never written, never hashed)."""
    files = sorted((REAL / folder).glob("*.safetensors")) if (REAL / folder).is_dir() else []
    if not files:
        pytest.skip(f"{folder} is not installed here")
    found = ml.detect(read_safetensors_header(files[0]))
    assert found.kind == kind
    if kind == "reference-sheet":
        assert found.base_model == "LTX-2.5" and found.evidence["base_model"] == "header metadata model_version"
