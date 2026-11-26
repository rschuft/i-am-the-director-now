"""Post-S13 U5: Settings > Models in use through the API, and a pick applied at the next scene start.

The Owner's requests of 2026-11-24: "It would be good if in settings you could see which model paths were used to know
if overrides worked."; "if more than one override is present, allow the user to pick and default to the first found if
no selection has been made."; "If no override is found (file disappears) fall back to the first one found or fall all
the way back to the default non-override."

The runtime is the real SceneRuntime over the fake director/renderer/media of the API tests; the model selections are
real (``select_bundle`` over synthetic tiny model files in a scratch clone, ``test_model_overrides.Site``).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.domain.models_in_use import PICKS_NOT_SELECTED, ModelsContext
from i_am_the_director_now.domain.runtime import GpuSelection, SceneRuntime, identity_hold_options, picks_subset
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.models import picks as model_picks
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.prompts import PromptCatalog

from . import imagegen_fakes as fakes
from . import test_model_overrides as tmo
from .test_api import BASE, GPU, REPO, Rig, _seed
from .test_scene_model import SwitchRenderer


class ModelsRig(Rig):
    """The API rig with real model selections: two video VAE overrides, the image models in overrides\\image with
    the camera-angle LoRA folder directly in it (an old layout, flagged)."""

    def __init__(self, root: Path, **site_options) -> None:  # noqa: ANN003
        super().__init__(root)
        self.persistent = True
        self.renderer = SwitchRenderer()
        self.site = tmo.Site(root / "models-clone", **site_options)
        for name in ("b-vae.safetensors", "A-vae.safetensors"):
            tmo.write_safetensors(self.site.slot("video_vae") / name, tmo.STRUCTURES["video_vae"], fill=len(name))
        fakes.image_slot(self.site.settings.models_overrides_dir)  # its LoRA folder: flagged "move to"

    def factory(self, settings):  # noqa: ANN001, ANN201
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media))
        models = self.site.settings

        def stored() -> dict[str, str]:
            return model_picks.normalized(store.load_preferences().get(model_picks.PREFERENCE_KEY))

        def reselect() -> GpuSelection:  # as start_scene_runtime does
            chosen = picks_subset(stored(), "ltx")
            again = select_bundle(models, "ltx", picks=chosen)
            options = identity_hold_options(models, again, frozenset(), chosen)
            return GpuSelection(again.bundle_id, (), options, None, chosen, dict(options.bundles))

        launch = reselect()
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=launch.bundle_id, store=store, prompts=prompts,
                                    fixed_length=recipe.SEGMENT_FRAMES, reselect=reselect)  # fmt: skip
        self.runtime.models_context = ModelsContext(
            models, frozenset(), stored, lambda p: store.save_preferences({model_picks.PREFERENCE_KEY: p}),
            select_bundle(models, "director", picks={}), None, dict(launch.bundles), launch.bundle_id, dict(launch.picks),
            reselect)  # fmt: skip
        self.launch = launch
        return self.runtime


@pytest.fixture
def mrig(tmp_path):  # noqa: ANN001, ANN201
    return ModelsRig(tmp_path)


def _component(view: dict, group: str, component: str) -> dict:
    g = next(g for g in view["groups"] if g["id"] == group)
    return next(c for c in g["components"] if c["id"] == component)


def test_models_in_use_shows_paths_sources_pickers_and_move_flags(mrig: ModelsRig) -> None:
    with TestClient(mrig.app(web_dist=mrig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/settings/models").json()["models"]
    vae = _component(view, "video", "video_vae")
    assert vae["path"] == r".local\models\overrides\video_vae\A-vae.safetensors" and vae["source"] == "override"
    assert vae["picker"]["options"][0]["name"] == "A-vae.safetensors" and vae["picker"]["selected"] is None
    assert vae["picker"]["in_effect"] == "A-vae.safetensors" and vae["picker"]["applies_to"] == "the next scene"
    transformer = _component(view, "video", "transformer")
    assert transformer["source"] == "default" and transformer["path"].startswith(r".local\models\downloaded\ltx")
    video = next(g for g in view["groups"] if g["id"] == "video")
    assert video["bundle"]["loaded"] is None and "not running" in video["bundle"]["note"]
    image = _component(view, "image", "image-model")
    assert image["path"] == r".local\models\overrides\image\qwen-image-edit-2511"
    assert image["move_to"] is None and image["source"] == "override"  # post-S13 L6: overrides\image is its place
    assert {p["name"]: p["source"] for p in image["parts"]} == {
        "model_index.json": "override", "scheduler": "override", "text_encoder": "override", "tokenizer": "override",
        "transformer": "override", "vae": "override"}  # fmt: skip
    assert {"from": r".local\models\overrides\image\qwen-angles",
            "to": r".local\models\overrides\image\qwen-image-edit-2511\lora\qwen-angles"} in view["moves"]
    director = _component(view, "director", "model.gguf")
    assert director["source"] == "default" and director["loaded"] is True
    helpers = {c["id"]: c for c in next(g for g in view["groups"] if g["id"] == "helpers")["components"]}
    assert set(helpers) == {"duration-head", "birefnet", "face-detector"}
    assert helpers["face-detector"]["state"] == "not installed"
    assert "first found" in view["order"]


def test_a_weights_only_text_encoder_shows_whose_configuration_it_uses(tmp_path: Path) -> None:
    """Post-S13 Q1b: the Owner's text encoder carries weights only; it is in use with the default's configuration."""
    rig = ModelsRig(tmp_path, gemma_config=True)
    tmo.write_comfy(rig.site.slot("text_encoder") / "te.safetensors", tmo.STRUCTURES["text_encoder"],
                    {"model.layers.0.self_attn.q_proj": tmo.INT8_CONVROT})  # fmt: skip
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/settings/models").json()["models"]
    te = _component(view, "video", "text_encoder")
    assert te["path"] == r".local\models\overrides\text_encoder\te.safetensors" and te["source"] == "override"
    assert te["notes"] == ["weights: override; config and tokenizer: default (override has none)"]
    assert _component(view, "video", "transformer")["notes"] == []


def test_a_video_pick_is_pending_until_the_next_scene_then_the_scene_renders_on_it(mrig: ModelsRig) -> None:
    with TestClient(mrig.app(web_dist=mrig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        first = mrig.wait_published(_seed(c, prompt="he waves").json()["revision"])
        launch = mrig.launch.bundle_id
        assert mrig.renderer.running == launch
        bad = c.put("/api/settings/model-pick", json={"key": "video_vae", "choice": "nope.safetensors"})
        assert bad.status_code == 409 and "not one of the candidates" in bad.json()["detail"]
        view = c.put("/api/settings/model-pick", json={"key": "video_vae", "choice": "b-vae.safetensors"}).json()["models"]
        video = next(g for g in view["groups"] if g["id"] == "video")
        assert video["bundle"]["pending"] is True and video["bundle"]["loaded"] == launch
        assert "pending until the next scene" in video["bundle"]["note"]
        assert "attention" not in video  # post-S13 A1: a pending switch is information, not attention
        vae = _component(view, "video", "video_vae")
        assert vae["path"] == r".local\models\overrides\video_vae\b-vae.safetensors" and vae["loaded"] is False
        assert vae["loaded_path"] == r".local\models\overrides\video_vae\A-vae.safetensors"
        assert vae["picker"]["selected"] == "b-vae.safetensors"
        second = mrig.wait_published(_seed(c, prompt="he nods").json()["revision"])
        after = c.get("/api/settings/models").json()["models"]
    picked = next(r for r in mrig.renderer.requests if r.revision == second.revision).model_bundle_id
    assert next(r for r in mrig.renderer.requests if r.revision == first.revision).model_bundle_id == launch
    assert picked != launch and mrig.runtime.models_context.adopted_picks == {"video_vae": "b-vae.safetensors"}
    video = next(g for g in after["groups"] if g["id"] == "video")
    assert video["bundle"] == {**video["bundle"], "planned": picked, "loaded": picked, "pending": False}
    notes = mrig.runtime.render_model_notes(picked)
    assert notes["picks"] == {"video_vae": "b-vae.safetensors"}


def test_a_pick_whose_file_disappears_falls_back_to_the_first_found_with_the_reason(mrig: ModelsRig) -> None:
    with TestClient(mrig.app(web_dist=mrig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        assert c.put("/api/settings/model-pick", json={"key": "video_vae", "choice": "b-vae.safetensors"}).status_code == 200
        (mrig.site.slot("video_vae") / "b-vae.safetensors").unlink()
        mrig.wait_published(_seed(c, prompt="he waves").json()["revision"])
        view = c.get("/api/settings/models").json()["models"]
    vae = _component(view, "video", "video_vae")
    assert vae["path"] == r".local\models\overrides\video_vae\A-vae.safetensors"
    assert "the picked b-vae.safetensors is not there any more" in vae["notes"]
    bundle = mrig.renderer.requests[-1].model_bundle_id
    assert "video_vae: the picked b-vae.safetensors is not there any more" in mrig.runtime.render_model_notes(bundle)["notes"]


def test_video_picks_that_could_not_be_selected_are_an_attention_line_of_the_video_group(mrig: ModelsRig) -> None:
    """Post-S13 A1: when the Owner's video picks cannot be selected, the files shown are not his picks; the video group
    says so in an attention line (red, it marks the tab), not inside its informational bundle sentence."""

    def fails() -> GpuSelection:
        raise OSError("the picked file cannot be read")

    with TestClient(mrig.app(web_dist=mrig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        ctx = mrig.runtime.models_context
        works, ctx.reselect = ctx.reselect, fails
        view = c.put("/api/settings/model-pick", json={"key": "video_vae", "choice": "b-vae.safetensors"}).json()["models"]
        video = next(g for g in view["groups"] if g["id"] == "video")
        assert video["attention"] == [PICKS_NOT_SELECTED]
        assert PICKS_NOT_SELECTED not in video["bundle"]["note"] and video["bundle"]["pending"] is False
        assert all("attention" not in g for g in view["groups"] if g["id"] != "video")
        ctx.reselect = works
        view = c.put("/api/settings/model-pick", json={"key": "video_vae", "choice": "b-vae.safetensors"}).json()["models"]
    video = next(g for g in view["groups"] if g["id"] == "video")
    assert "attention" not in video and video["bundle"]["planned"] != mrig.launch.bundle_id  # the picks, planned


def test_an_image_pick_and_a_lora_switch_are_stored_for_the_next_sheet(mrig: ModelsRig) -> None:
    with TestClient(mrig.app(web_dist=mrig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        r = c.put("/api/settings/model-pick", json={"key": "image-model", "choice": "flux2-klein-4b"})
        assert r.status_code == 200
        image = _component(r.json()["models"], "image", "image-model")
        assert image["path"].endswith("flux2-klein-4b") and image["picker"]["applies_to"] == "the next reference sheet"
        row = "lora-on:qwen-image-edit-2511:qwen-angles"  # the row's id; post-S13 L8: a switch per use
        key = "lora-use:qwen-image-edit-2511:qwen-angles:sheets"
        r = c.put("/api/settings/model-pick", json={"key": key, "choice": "off"})
        uses = {u["use"]: u for u in _component(r.json()["models"], "image", row)["uses"]}
        assert r.status_code == 200 and uses["sheets"]["on"] is False and uses["sheets"]["set"] is True
        assert uses["sheets"]["applies_to"] == "the next reference sheet"
        assert c.put("/api/settings/model-pick", json={"key": key, "choice": "maybe"}).status_code == 409
        assert c.put("/api/settings/model-pick", json={"key": "image-model", "choice": None}).status_code == 200
        stored = mrig.runtime.model_picks()
    assert stored == {key: "off"}


def test_the_render_records_the_model_notes(monkeypatch) -> None:
    from i_am_the_director_now.domain import runtime as rt
    from i_am_the_director_now.media import package

    seen = {}
    monkeypatch.setattr(package, "package_action", lambda tools, **kw: seen.update(kw) or SimpleNamespace(
        anchor=SimpleNamespace(path="a.png", sha256="0" * 64)))  # fmt: skip
    media = rt.FFmpegMedia.__new__(rt.FFmpegMedia)
    media.tools, media.staging_root, media.timeout_s = None, Path("."), 1.0
    media.model_notes = lambda bundle: {"bundle_id": bundle, "notes": ["video_vae: using A, the first usable one found"]}
    media.package(SimpleNamespace(model_bundle_id=GPU), None, None)
    assert seen["models"] == {"bundle_id": GPU, "notes": ["video_vae: using A, the first usable one found"]}


def test_the_video_image_and_language_sections_list_every_model_with_its_parts_and_a_model_picker(tmp_path) -> None:
    """Post-S13 L7: Settings > Models: each video and language model with its parts (source and path), the video-model
    picker, applied at the next scene start like the other video picks."""
    rig = ModelsRig(tmp_path)
    models = rig.site.settings.models_overrides_dir.parent
    other = models / "downloaded" / "video" / "ltx-remix"
    tmo.write_safetensors(other / "transformer" / "remix.safetensors", tmo.STRUCTURES["transformer"], fill=5)
    (other / "video-model.toml").write_text('base = "ltx-2.5"\n', encoding="utf-8")
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/settings/models").json()["models"]
        titles = [g["title"] for g in view["groups"]]
        assert titles[:3] == ["Video", "Language (the director, on the CPU)",
                              "Image (Cast reference sheets, starting images, end-frame hold)"]  # fmt: skip
        ltx = _component(view, "video", "video-model:ltx-2.5")
        assert ltx["state"] == "in use" and ltx["source"] == "override"  # the old overrides\video_vae overlays it
        parts = {p["name"]: (p["source"], p["path"]) for p in ltx["parts"]}
        assert parts["video_vae"] == ("override", r".local\models\overrides\video_vae\A-vae.safetensors")
        assert parts["transformer"][0] == "system" and parts["transformer"][1].startswith(r".local\models\downloaded\ltx")
        assert any(r"move to .local\models\downloaded\video\ltx-2.5\transformer" in n for n in ltx["notes"])
        assert [o["name"] for o in ltx["picker"]["options"]] == ["ltx-2.5", "ltx-remix"]
        remix = _component(view, "video", "video-model:ltx-remix")
        assert remix["state"] == "available" and remix["source"] == "system"
        lang = _component(view, "director", "language-model:gemma-4-E2B")
        assert {p["name"] for p in lang["parts"]} == {"model", "vision projector (mmproj)"}
        r = c.put("/api/settings/model-pick", json={"key": "video-model", "choice": "ltx-remix"})
        assert r.status_code == 200
        video = next(g for g in r.json()["models"]["groups"] if g["id"] == "video")
        assert video["bundle"]["pending"] is False or video["bundle"]["loaded"] is None
        assert _component(r.json()["models"], "video", "video-model:ltx-remix")["state"] == "in use"
