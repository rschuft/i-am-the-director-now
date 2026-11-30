"""What a scene rendered on, as recorded when it started (post-S13 W25).

The Owner: "The history says 'Video model: default model' but my settings say the override is in place and used." The
scene's bundle did carry his overrides (its id is the selection with them, and every render of the scene used it): the
history's wording was wrong, not the bundle. Since W25 the scene's model record also lists what the bundle was made of
when the scene started (the video model and each of the user's own files, in Settings > Models' names), and the page
says that instead of "default model". A record of an earlier build lists nothing: it says so, never "default".

The model selections are real (``select_bundle`` over the synthetic clone of ``test_model_overrides`` /
``test_lora_strength``: a text-encoder override in ``overrides\\video\\ltx-2.5\\text_encoder\\`` and a plain video LoRA in
``overrides\\video\\ltx-2.5\\lora\\sunbeam-2-base\\``); the runtime is the real SceneRuntime over the API tests' fakes.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import i_am_the_director_now.application.scene_model as scene_models
from i_am_the_director_now.domain import lora_bindings
from i_am_the_director_now.application import models_in_use as miu
from i_am_the_director_now.models.overrides import OVERRIDE
from i_am_the_director_now.models.resolver import select_bundle

from . import test_model_overrides as tmo
from .test_api import BASE
from .test_lora_slot import GOOD
from .test_lora_strength import StrengthRig
from .test_lora_strength import models as models  # noqa: F401, PLC0414 - the models fixture
from .test_scene_runtime import SEED

TE_NAME, LORA_NAME = "my-te.safetensors", "sunbeam-2-base"
PARTS = (("text_encoder", TE_NAME), ("lora:video", LORA_NAME))
LISTED = f"text encoder {TE_NAME}, video LoRA {LORA_NAME}"


def _video(site) -> Path:  # noqa: ANN001
    return site.settings.models_overrides_dir / "video" / "ltx-2.5"


def _text_encoder(site) -> Path:  # noqa: ANN001
    return tmo.write_safetensors(_video(site) / "text_encoder" / TE_NAME, tmo.STRUCTURES["text_encoder"], fill=5)


def _plain_lora(site) -> Path:  # noqa: ANN001
    """The way the Owner installs a video LoRA: the .safetensors alone, no manifest."""
    path = _video(site) / "lora" / LORA_NAME / f"{LORA_NAME}.safetensors"
    return tmo.write_safetensors(path, GOOD, metadata={"config": "{}"})


def _scene(rig: StrengthRig):  # noqa: ANN202
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        opening = rig.published(rig.runtime.submit_seed(rig.image, SEED))
        shown = c.get(f"/api/scenes/{opening.epoch}").json()
    return opening, shown


def _shown_model(scene: dict) -> dict:
    return next(r for r in scene["revisions"] if r["kind"] in ("seeded_opening", "literal_anchor"))["scene_model"]


def test_a_scene_renders_on_the_users_overrides_and_its_record_lists_them(models, tmp_path) -> None:  # noqa: ANN001
    """Part 1 of W25: the recorded bundle is the selection WITH the overrides and the render used it (wording only)."""
    _text_encoder(models)
    _plain_lora(models)
    with_overrides = select_bundle(models.settings, "ltx")
    assert with_overrides.bundle_id != select_bundle(models.settings, "ltx", use_overrides=False).bundle_id
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    try:
        opening, shown = _scene(rig)
        record = scene_models.SceneModel.from_json(rt.store.session(opening.epoch).model)
        assert record.bundle_id == with_overrides.bundle_id == rig.launch.bundle_id
        # The render: the scene's bundle with the LoRAs given to no actor fused (L1b), its files the overrides.
        sent = rig.request(opening.revision).model_bundle_id
        assert lora_bindings.cast_of(rig.launch.options.cast_bundles, sent)[0] == record.bundle_id
        rendered = rig.launch.bundles[sent]
        assert any(f.source == OVERRIDE and f.path.name == TE_NAME for f in rendered.identity)
        assert LORA_NAME in [lo.id for lo in rendered.loras]
        # W25: the record lists them, in Settings' names.
        assert (record.video_model, record.overrides) == ("ltx-2.5", PARTS)
        assert rt.store.session(opening.epoch).model["overrides"] == [{"kind": k, "name": n} for k, n in PARTS]
    finally:
        rt.close()
    model = _shown_model(shown)
    assert model["overrides_text"] == LISTED and model["video_model"] == "ltx-2.5"
    assert [(p["label"], p["name"]) for p in model["overrides"]] == [("Text encoder", TE_NAME), ("Video LoRA", LORA_NAME)]
    assert model["bundle_id"] == record.bundle_id and "note" not in model
    # The same labels as Settings > Models' rows.
    assert miu.part_label("text_encoder") == miu.ROLE_LABELS["text_encoder"]
    assert miu.part_label("lora:video") == miu.PLAIN_LORA and f"{miu.PLAIN_LORA} {LORA_NAME}" == "Video LoRA sunbeam-2-base"


def test_a_scene_without_overrides_records_none(models, tmp_path) -> None:  # noqa: ANN001
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    try:
        opening, shown = _scene(rig)
        record = scene_models.SceneModel.from_json(rt.store.session(opening.epoch).model)
    finally:
        rt.close()
    # The fixture's two actor LoRAs (overrides\lora\look, \plain) are cast LoRAs: fused per segment, not the scene's.
    assert (record.video_model, record.overrides) == ("ltx-2.5", ())
    assert _shown_model(shown)["overrides_text"] == "" and _shown_model(shown)["overrides"] == []


def test_a_record_without_its_parts_names_no_model_and_stays_as_stored(models, tmp_path) -> None:  # noqa: ANN001
    """A record without an override list is read as it is stored (never rewritten) and claims nothing (W26)."""
    _text_encoder(models)
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    try:
        opening = rig.published(rt.submit_seed(rig.image, SEED))
        old = {"bundle_id": rig.launch.bundle_id}
        assert rt.store.set_scene_model(opening.epoch, old)
        with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
            assert c.get("/").status_code == 200
            shown = c.get(f"/api/scenes/{opening.epoch}").json()
        assert rt.store.session(opening.epoch).model == old  # read, not rewritten
    finally:
        rt.close()
    model = _shown_model(shown)
    assert model["overrides"] is None and model["overrides_text"] is None and model["video_model"] is None
    assert model["bundle_id"] == rig.launch.bundle_id  # the id stays for the history's Details


def test_a_lora_downloaded_with_the_app_is_no_override() -> None:
    system = SimpleNamespace(id="shipped", kind="identity")
    own = SimpleNamespace(id="actor-of-mine", kind="identity")
    bundle = SimpleNamespace(identity=(), loras=(system, own), model=None, slots=(
        SimpleNamespace(slot="lora/ltx-2.5/shipped", status="selected", source="system"),
        SimpleNamespace(slot="lora/ltx-2.5/actor-of-mine", status="selected", source="override")))  # fmt: skip
    assert miu.scene_parts(bundle) == ("ltx-2.5", (("lora:identity", "actor-of-mine"),))
    assert miu.part_label("lora:identity") == miu.KIND_LABELS["identity"] == "Actor LoRA"
    assert miu.KIND_LABELS == {"identity": "Actor LoRA"}  # W48a: the removed kinds are no labels any more


def test_the_record_round_trips_and_never_calls_overrides_default() -> None:
    gpu = "ltx25-distilled@0123456789ab"
    plain = scene_models.SceneModel(gpu, video_model="ltx-2.5", overrides=PARTS)
    none = scene_models.SceneModel(gpu, video_model="ltx-2.5", overrides=())
    for model in (plain, none):
        assert scene_models.SceneModel.from_json(model.to_json()) == model
    assert scene_models.overrides_text(plain) == LISTED and scene_models.overrides_text(none) == ""
    # A record without its parts: nothing listed (None, not an empty list), nothing claimed; an unreadable list too.
    old = {"bundle_id": gpu}
    assert scene_models.SceneModel.from_json(old).overrides is None
    assert scene_models.SceneModel.from_json({**old, "overrides": [{"kind": 1}]}).overrides is None
    assert scene_models.SceneModel.from_json(old).to_json() == old  # stored again unchanged
    assert scene_models.in_sentence("LTX transformer") == "LTX transformer"
    assert scene_models.in_sentence("Video VAE") == "video VAE"
