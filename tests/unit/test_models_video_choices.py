"""Post-S13 W39: Settings > Models > Video simplified (the Owner, 2026-11-29: "The models section of the settings needs
some simplification. It was confusing to pick the version of the video model that I wanted and to turn off the two LoRA
that fight with it.").

Checked, over real selections of tiny synthetic files (``test_lora_slot``'s transformer): the Model file dropdown's
labels (short name, "your file" / "official", format words, size) and its automatic choice (non-NVFP4 first, the
official file last, so a selection without a pick is unchanged), the notes in the chosen file (human text only), the
LoRA switches remembered per model file with the global switch as fallback (the GPU worker selects the same), one fixed
LoRA order whatever is on or off, a leftover MSR reference adapter refused (W49 removed identity hold: no line, no
switch), the 4-bit memory line, and the API.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.application import models_in_use as miu
from i_am_the_director_now.models import overrides as ov
from i_am_the_director_now.models import picks as model_picks
from i_am_the_director_now.models.resolver import select_bundle

from . import test_model_overrides as tmo
from .test_api import BASE
from .test_lora_slot import CONNECTOR_CONFIG, GOOD, TRANSFORMER, add_lora
from .test_lora_strength import StrengthRig
from .test_nvfp4_selection import nvfp4_transformer

LTX = "ltx-2.5"
PLAIN = 'base_model = "LTX-2.5 distilled"\n'  # no kind: a plain video LoRA (W23)
INT8 = {"format": "int8_tensorwise"}
MERGED = "Merged: a style LoRA at 0.6 and a motion LoRA at 0.4."
MSR_PREFIX = "diffusion_model.reference_slot_embedding."
MSR_SHAPES = {"frequencies": [16], "net.0.weight": [256, 33], "net.0.bias": [256], "net.2.weight": [128, 256],
              "net.2.bias": [128]}  # fmt: skip
MSR_META = {"reference_slot_embedding_enabled": "True", "reference_slot_embedding_dim": "128",
            "reference_slot_embedding_type": "fourier_mlp", "reference_token_order": "prepend",
            "reference_slot_time_offsets": "pic1_based_negative_time"}  # fmt: skip
DEFAULT_NAME = "ltx-2.5-22b-distilled-transformer-bf16.safetensors"


def int8_transformer(path: Path, metadata: dict | None = None) -> Path:
    return tmo.write_comfy(path, TRANSFORMER, {"model.diffusion_model.transformer_blocks.0.attn1.to_k": INT8},
                           metadata={**CONNECTOR_CONFIG, **(metadata or {})})  # fmt: skip


@pytest.fixture
def owner(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    """A clone like the Owner's: two transformers of his (INT8 "REEDMix" with merge notes, NVFP4 "Sturgeon"), two
    plain video LoRAs (driftwood, sunbeam-2-base) and the MSR adapter's file (refused since W49)."""
    import i_am_the_director_now.models.lora as ml

    monkeypatch.setitem(tmo.STRUCTURES, "transformer", TRANSFORMER)
    monkeypatch.delenv(ml.LORA_DIR_ENV, raising=False)
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    monkeypatch.delenv(model_picks.PICKS_ENV, raising=False)
    write = tmo.write_safetensors
    with monkeypatch.context() as m:
        m.setattr(tmo, "write_safetensors", lambda path, tensors, fill=0, metadata=None: write(
            path, tensors, fill, metadata or CONNECTOR_CONFIG))  # fmt: skip
        site = tmo.Site(tmp_path / "clone")
    slot = site.slot("transformer")
    int8_transformer(slot / "REEDMix-mix.safetensors", {
        "modelspec.title": "REEDMix mix", "notes": MERGED, "format": "pt",
        "_quantization_metadata": json.dumps({"layers": {}}), "quant_config": "int8",
        "training_config": json.dumps({"lr": 1e-4}), "empty": "  "})  # fmt: skip
    nvfp4_transformer(slot / "Sturgeon-nvfp4.safetensors")
    add_lora(site, "sunbeam-2-base", manifest=PLAIN)
    add_lora(site, "driftwood", manifest=PLAIN)
    msr = site.slot("lora") / "licon-msr-v2"
    tmo.write_safetensors(msr / "msr.safetensors", {**GOOD, **{MSR_PREFIX + k: ("BF16", v) for k, v in MSR_SHAPES.items()}},
                          metadata=MSR_META)  # fmt: skip
    return site


def _view(rig: StrengthRig) -> dict:
    return rig.runtime.models_in_use()


def _video(view: dict) -> dict:
    return next(g for g in view["groups"] if g["id"] == "video")


def _choices(view: dict) -> dict:
    return _video(view)["video"]


def _pick(rig: StrengthRig, key: str, choice: str | None) -> dict:
    rig.runtime.set_model_pick(key, choice)
    return _view(rig)


# --- the pure parts ------------------------------------------------------------------------------------------------


def test_file_notes_are_the_human_text_of_the_metadata_only() -> None:
    long = "x" * (ov.FILE_NOTE_MAX + 50)
    notes = ov.file_notes({"modelspec.title": "A title", "format": "pt", "_quantization_metadata": "{}",
                           "comfy_quant_config": "w4a8", "config": json.dumps({"transformer": {}}),
                           "layers": "[1, 2]", "notes": f"  {MERGED}  ", "blank": " ", "long": long,
                           "braces": "{not json} but words"})  # fmt: skip
    assert notes[:2] == (("modelspec.title", "A title"), ("notes", MERGED))
    assert dict(notes)["braces"] == "{not json} but words"  # not a JSON blob: the creator's words
    assert dict(notes)["long"] == "x" * ov.FILE_NOTE_MAX + "…"
    assert {k for k, _ in notes} == {"modelspec.title", "notes", "long", "braces"}
    assert ov.file_notes(None) == () and ov.file_notes({}) == ()


def test_short_format_words() -> None:
    from i_am_the_director_now.models.weight_formats import short_words

    assert short_words("native BF16/F32") == "BF16"
    assert short_words("comfy asym_w4a8_int8 g16 convrot g256 + comfy int8_tensorwise convrot g256") == \
        "INT8 with 4-bit codes"  # fmt: skip
    assert short_words("comfy int8_tensorwise convrot g256 + comfy nvfp4") == "NVFP4 4-bit + INT8"
    assert short_words("comfy nvfp4 (header config)") == "NVFP4 4-bit"
    assert short_words("comfy float8_e4m3fn") == "FP8" and short_words("F16 cast to BF16") == "F16"


def test_switches_per_model_file_fall_back_to_the_global_switch() -> None:
    picks = {"lora-on:ltx-2.5:a": "off", "lora-on:ltx-2.5:b": "on",
             model_picks.file_switch_key(LTX, "x.safetensors", "a"): "on",
             model_picks.file_switch_key(LTX, "y.safetensors", "b"): "off", "transformer": "x.safetensors"}  # fmt: skip
    for_x = model_picks.with_file_switches(picks, LTX, LTX, "x.safetensors")
    assert for_x == {"lora-on:ltx-2.5:a": "on", "lora-on:ltx-2.5:b": "on", "transformer": "x.safetensors"}
    for_y = model_picks.with_file_switches(picks, LTX, LTX, "y.safetensors")
    assert for_y == {"lora-on:ltx-2.5:a": "off", "lora-on:ltx-2.5:b": "off", "transformer": "x.safetensors"}
    assert model_picks.with_file_switches(picks, LTX, "other", "x.safetensors")["lora-on:ltx-2.5:a"] == "off"


# --- the selection -------------------------------------------------------------------------------------------------


def test_the_official_file_is_offered_last_and_a_selection_without_a_pick_is_unchanged(owner) -> None:  # noqa: ANN001
    bundle = select_bundle(owner.settings, "ltx", picks={})
    report = next(r for r in bundle.slots if r.slot == "transformer")
    assert report.candidates == ("REEDMix-mix.safetensors", "Sturgeon-nvfp4.safetensors", DEFAULT_NAME)
    assert report.chosen == "REEDMix-mix.safetensors" and set(report.usable) == set(report.candidates)
    assert dict(report.file_notes) == {"modelspec.title": "REEDMix mix", "notes": MERGED}
    # Picking the official file selects exactly the files of a clone without that override (the same bundle id).
    official = select_bundle(owner.settings, "ltx", picks={"transformer": DEFAULT_NAME})
    for name in ("REEDMix-mix.safetensors", "Sturgeon-nvfp4.safetensors"):
        (owner.slot("transformer") / name).unlink()
    assert official.bundle_id == select_bundle(owner.settings, "ltx", picks={}).bundle_id


def test_a_refused_file_is_no_option_and_alone_it_leaves_the_official_file_as_before(owner) -> None:  # noqa: ANN001
    for name in ("REEDMix-mix.safetensors", "Sturgeon-nvfp4.safetensors"):
        (owner.slot("transformer") / name).unlink()
    tmo.write_safetensors(owner.slot("transformer") / "broken.safetensors", {"x": ("BF16", [2])})
    report = next(r for r in select_bundle(owner.settings, "ltx", picks={}).slots if r.slot == "transformer")
    assert report.status == ov.REJECTED and report.usable == () and report.chosen is None  # the official file, as before


def test_the_worker_selects_the_same_loras_with_the_per_file_switches(owner) -> None:  # noqa: ANN001
    key = model_picks.file_switch_key(LTX, "Sturgeon-nvfp4.safetensors", "driftwood")
    picks = {"transformer": "Sturgeon-nvfp4.safetensors", key: "off"}
    app = select_bundle(owner.settings, "ltx", picks=picks)
    worker = select_bundle(owner.settings, "ltx", picks=model_picks.from_env({model_picks.PICKS_ENV: model_picks.to_env(
        app.picks)}))  # fmt: skip
    assert key in app.picks and worker.bundle_id == app.bundle_id
    assert [x.id for x in app.loras] == ["sunbeam-2-base"]
    # Another model file: the switch for Sturgeon does not apply.
    assert {x.id for x in select_bundle(owner.settings, "ltx", picks={key: "off"}).loras} == {"driftwood", "sunbeam-2-base"}


def test_a_leftover_msr_adapter_is_refused_and_a_stored_switch_for_it_changes_nothing(owner) -> None:  # noqa: ANN001
    plain = select_bundle(owner.settings, "ltx", picks={})
    off = select_bundle(owner.settings, "ltx", picks={"lora-on:ltx-2.5:licon-msr-v2": "off"})
    report = next(s for s in plain.slots if s.slot == "lora/licon-msr-v2")
    assert report.status == ov.REJECTED and "non-LoRA tensor" in report.reason
    assert off.bundle_id == plain.bundle_id and all(lo.id != "licon-msr-v2" for lo in (*plain.loras, *plain.cast_loras))


# --- the view and the API ------------------------------------------------------------------------------------------


def test_the_video_choices_show_the_model_file_its_notes_and_the_loras(owner, tmp_path) -> None:  # noqa: ANN001
    rig = StrengthRig(tmp_path / "rig", owner)
    rig.start()
    choices = _choices(_view(rig))
    model_file = choices["model_file"]
    labels = [o["label"] for o in model_file["options"]]
    assert labels[0].startswith("REEDMix-mix · your file · INT8 · ") and labels[0].endswith(" MB")
    assert labels[1].startswith("Sturgeon-nvfp4 · your file · NVFP4 4-bit · ")
    assert labels[2].startswith("LTX-2.5 distilled · official · BF16 · ")
    assert model_file["automatic"] == f"Automatic: {labels[0]}" and model_file["selected"] is None
    assert choices["text_encoder"] is None  # one text encoder file: nothing to choose
    assert choices["file_notes"] == [{"key": "modelspec.title", "text": "REEDMix mix"}, {"key": "notes", "text": MERGED}]
    assert [lo["name"] for lo in choices["loras"]] == ["driftwood", "sunbeam-2-base"]
    assert all(lo["on"] and lo["whose"] == "your file" for lo in choices["loras"])
    assert choices["loras"][0]["switch"]["key"] == model_picks.file_switch_key(LTX, "REEDMix-mix.safetensors", "driftwood")
    assert "adapter" not in choices  # W49: identity hold's adapter line is gone
    assert choices["memory"] is None  # not a 4-bit file
    assert choices["applies"] == miu.CHOICES_APPLY


def test_tasks_pick_sturgeon_and_switch_its_two_loras_off_rows_stay_put(owner, tmp_path) -> None:  # noqa: ANN001
    rig = StrengthRig(tmp_path / "rig", owner)
    rig.start()
    order = [c["id"] for c in _video(_view(rig))["components"]]
    view = _pick(rig, "transformer", "Sturgeon-nvfp4.safetensors")
    choices = _choices(view)
    assert choices["model_file"]["selected"] == choices["model_file"]["in_effect"] == "Sturgeon-nvfp4.safetensors"
    # The 4-bit line: the two LoRAs' factors as BF16 (GOOD: 4 pairs of rank 4).
    factors = 2 * miu.factor_bytes(owner.slot("lora") / "driftwood" / "lora.safetensors")
    assert factors > 0 and choices["memory"].startswith("With a 4-bit model file, LoRAs that are on use extra main memory")
    assert choices["file_notes"] == []  # the official layout's NVFP4 header holds no human text
    for name in ("driftwood", "sunbeam-2-base"):
        key = next(lo["switch"]["key"] for lo in _choices(_view(rig))["loras"] if lo["name"] == name)
        assert key == model_picks.file_switch_key(LTX, "Sturgeon-nvfp4.safetensors", name)
        view = _pick(rig, key, "off")
    choices = _choices(view)
    assert [(lo["name"], lo["on"]) for lo in choices["loras"]] == [("driftwood", False), ("sunbeam-2-base", False)]
    assert choices["memory"] is None
    # The components keep their ids, labels and order (W39: rows never move or rename on a switch).
    after = _video(view)["components"]
    assert [c["id"] for c in after] == order
    assert {c["id"]: c["label"] for c in after if c["id"] in ("lora:driftwood", "lora:sunbeam-2-base")} == {
        "lora:driftwood": "Video LoRA driftwood", "lora:sunbeam-2-base": "Video LoRA sunbeam-2-base"}  # fmt: skip
    # Remembered per model file: back to automatic (REEDMix), they are on; Sturgeon again, off.
    choices = _choices(_pick(rig, "transformer", None))
    assert all(lo["on"] for lo in choices["loras"])
    choices = _choices(_pick(rig, "transformer", "Sturgeon-nvfp4.safetensors"))
    assert not any(lo["on"] for lo in choices["loras"])


def test_a_switch_set_before_w39_still_counts_and_a_refused_lora_has_no_switch(owner, tmp_path) -> None:  # noqa: ANN001
    rig = StrengthRig(tmp_path / "rig", owner)
    rig.start()
    view = _pick(rig, "lora-on:ltx-2.5:driftwood", "off")  # the global switch (the API still takes it)
    assert [(lo["name"], lo["on"]) for lo in _choices(view)["loras"]] == [("driftwood", False), ("sunbeam-2-base", True)]
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        for key in ("lora-on:ltx-2.5:licon-msr-v2",
                    model_picks.file_switch_key(LTX, "REEDMix-mix.safetensors", "licon-msr-v2")):
            r = c.put("/api/settings/model-pick", json={"key": key, "choice": "off"})
            assert r.status_code == 409 and "there is no LoRA" in r.json()["detail"]
        key = model_picks.file_switch_key(LTX, "REEDMix-mix.safetensors", "sunbeam-2-base")
        r = c.put("/api/settings/model-pick", json={"key": key, "choice": "off"})
        assert r.status_code == 200
        choices = _choices(r.json()["models"])
        assert rig.runtime.models_context.picks()[key] == "off"
    assert [(lo["name"], lo["on"]) for lo in choices["loras"]] == [("driftwood", False), ("sunbeam-2-base", False)]
    assert not any(c.get("switch") for c in _video(r.json()["models"])["components"] if c["id"] == "lora:licon-msr-v2")


def test_the_corrected_texts() -> None:
    assert "first usable one found" in miu.ORDER_NOTE
    assert "4-bit NVFP4 files last" in miu.ORDER_NOTE
    from i_am_the_director_now.models import containment

    assert "(models.lock.json)" not in Path(containment.__file__).read_text(encoding="utf-8").split(
        "the system LTX-2.5 model", 1)[1][:40]  # fmt: skip
