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

from i_am_the_director_now.application.models_in_use import PICKS_NOT_SELECTED, ModelsContext
from i_am_the_director_now.application.runtime import GpuSelection, SceneRuntime, bundle_options, picks_subset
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
    a klein LoRA folder directly in it (an old layout, flagged)."""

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
            options = bundle_options(again, chosen)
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
    assert image["path"] == r".local\models\overrides\image\flux2-klein-4b"
    assert image["move_to"] is None and image["source"] == "override"  # post-S13 L6: overrides\image is its place
    assert {p["name"]: p["source"] for p in image["parts"]} == {
        "model_index.json": "override", "scheduler": "override", "text_encoder": "override", "tokenizer": "override",
        "transformer": "override", "vae": "override"}  # fmt: skip
    assert {"from": r".local\models\overrides\image\style",
            "to": r".local\models\overrides\image\flux2-klein-4b\lora\style"} in view["moves"]
    director = _component(view, "director", "model.gguf")
    assert director["source"] == "default" and director["loaded"] is True
    helpers = {c["id"]: c for c in next(g for g in view["groups"] if g["id"] == "helpers")["components"]}
    assert set(helpers) == {"duration-head", "birefnet", "face-detector"}
    assert helpers["face-detector"]["state"] == "not installed"
    assert "first usable one found" in view["order"] and "4-bit NVFP4 files last" in view["order"]  # W39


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
    assert te["notes"] == ["weights: override; config and tokenizer: default (override has none)",
                           "te.safetensors: INT8 (ComfyUI int8_tensorwise), expanded at load",  # S14: its format
                           # W39: the official file is a choice beside a usable file of yours (tried last)
                           "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors: read as stored (BF16/U8)"]
    assert _component(view, "video", "transformer")["notes"] == []



def test_a_gguf_transformer_shows_its_types_and_whose_configuration_it_uses(tmp_path: Path) -> None:
    """ADR 0035: a GGUF placed in the transformer slot is in use, named in plain words, with the default's configuration
    and version; its option in the Model file dropdown names its block types."""
    from .test_gguf_overlay import gguf

    rig = ModelsRig(tmp_path)
    gguf(rig.site.slot("transformer") / "small.gguf")
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/settings/models").json()["models"]
    t = _component(view, "video", "transformer")
    assert t["path"] == r".local\models\overrides\transformer\small.gguf" and t["source"] == "override"
    assert t["notes"][:2] == ["weights: override (GGUF); configuration and version: default",
                              "small.gguf: GGUF (Q4_K and F32), expanded at load"]  # fmt: skip
    model_file = next(g for g in view["groups"] if g["id"] == "video")["video"]["model_file"]
    assert model_file["in_effect"] == "small.gguf"
    option = next(o for o in model_file["options"] if o["name"] == "small.gguf")
    assert option["label"].startswith("small.gguf · your file · GGUF Q4_K · "), option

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


def test_an_image_pick_and_a_lora_switch_are_stored_for_the_next_image_job(mrig: ModelsRig) -> None:
    with TestClient(mrig.app(web_dist=mrig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        r = c.put("/api/settings/model-pick", json={"key": "image-model", "choice": "flux2-klein-4b"})
        assert r.status_code == 200
        image = _component(r.json()["models"], "image", "image-model")
        assert image["path"].endswith("flux2-klein-4b") and image["picker"]["applies_to"] == "the next image job"
        row = "lora-on:flux2-klein-4b:style"  # the row's id; post-S13 L8: a switch per use
        key = "lora-use:flux2-klein-4b:style:fit"
        r = c.put("/api/settings/model-pick", json={"key": key, "choice": "on"})
        uses = {u["use"]: u for u in _component(r.json()["models"], "image", row)["uses"]}
        assert r.status_code == 200 and uses["fit"]["on"] is True and uses["fit"]["set"] is True
        assert uses["fit"]["applies_to"] == "the next starting image (Fit)" and set(uses) == {"generate", "fit", "stills"}
        assert c.put("/api/settings/model-pick", json={"key": key, "choice": "maybe"}).status_code == 409
        assert c.put("/api/settings/model-pick", json={"key": "image-model", "choice": None}).status_code == 200
        stored = mrig.runtime.model_picks()
    assert stored == {key: "on"}


def test_the_render_records_the_model_notes(monkeypatch) -> None:
    from i_am_the_director_now.application import runtime as rt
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
                              "Image (starting images, keyframe edits)"]  # fmt: skip
        ltx = _component(view, "video", "video-model:ltx-2.5")
        assert ltx["state"] == "in use" and ltx["source"] == "override"  # the old overrides\video_vae overlays it
        assert ltx["used_by"] == ["scenes"] and ltx["parts"] == []  # post-S13 S1: its parts are the slot rows
        video = next(g for g in view["groups"] if g["id"] == "video")
        parts = {c["id"]: (c["source"], c["path"]) for c in video["components"] if c["part_of"] == ltx["id"]}
        # S14: the optional NVFP4 transformer, not downloaded here, is offered under the model in use with its size.
        offer = next(c for c in video["components"] if c["id"] == "download:ltx-nvfp4-transformer")
        assert offer["state"] == "not downloaded" and offer["download"]["model"] == "ltx-nvfp4-transformer"
        assert "never the default" in " ".join(offer["notes"])  # its size: from the lock (this rig has its own)
        parts.pop(offer["id"], None)
        assert set(parts) == {"transformer", "text_encoder", "video_vae", "audio_vae", "spatial_upscaler"}
        assert parts["video_vae"] == ("override", r".local\models\overrides\video_vae\A-vae.safetensors")
        assert parts["transformer"][0] == "default" and parts["transformer"][1].startswith(r".local\models\downloaded\ltx")
        assert any(r"move to .local\models\downloaded\video\ltx-2.5\transformer" in n for n in ltx["notes"])
        assert [o["name"] for o in ltx["picker"]["options"]] == ["ltx-2.5", "ltx-remix"]
        remix = _component(view, "video", "video-model:ltx-remix")
        assert remix["state"] == "available" and remix["source"] == "system"
        lang = _component(view, "director", "language-model:gemma-4-E2B")
        assert lang["used_by"] == ["the director"] and lang["parts"] == []  # post-S13 S1: its files are its part rows
        director = next(g for g in view["groups"] if g["id"] == "director")
        assert {c["label"] for c in director["components"] if c["part_of"] == lang["id"]} == {
            "model", "vision projector (mmproj)"}  # fmt: skip
        assert remix["parts"] and remix["used_by"] == []  # a model not in use lists its parts itself
        r = c.put("/api/settings/model-pick", json={"key": "video-model", "choice": "ltx-remix"})
        assert r.status_code == 200
        video = next(g for g in r.json()["models"]["groups"] if g["id"] == "video")
        assert video["bundle"]["pending"] is False or video["bundle"]["loaded"] is None
        assert _component(r.json()["models"], "video", "video-model:ltx-remix")["state"] == "in use"



# --- post-S13 S1: one row per model ------------------------------------------------------------------------------------


def _listed_paths(group: dict) -> list[str]:
    """Every path a group lists: each row's own and each part a model row lists itself."""
    return [c["path"] for c in group["components"] if c["path"]] + [
        p["path"] for c in group["components"] for p in c["parts"]]  # fmt: skip


def _director_site(tmp_path: Path) -> tuple[tmo.Site, Path]:
    site = tmo.Site(tmp_path / "site")
    d = site.slot("director")
    for sub in ("zeta", "alpha"):
        tmo.write_model(d / sub / "model.gguf")
        tmo.write_mmproj(d / sub / "mmproj.gguf")
    return site, d


def _director_view(site: tmo.Site, running, planned=None, fallback=None, disabled=frozenset()) -> dict:  # noqa: ANN001
    from i_am_the_director_now.application.models_in_use import director_group

    ctx = ModelsContext(site.settings, disabled, dict, lambda picks: None, running, fallback, {}, "gpu", {})
    return director_group(ctx, running=running, planned=planned, fallback=fallback)


def test_the_director_s_language_model_is_one_row_carrying_its_picker_files_and_loaded_state(tmp_path: Path) -> None:
    """The Owner's report of 2026-11-25: "Language model and director model both list and seem to show the same model
    override". The model the director runs is one row, marked; it carries the director picker and its notes; its model
    file and vision projector are its parts, each with source, path and loaded state; no file is listed twice."""
    site, _ = _director_site(tmp_path)
    running = select_bundle(site.settings, "director", picks={})
    group = _director_view(site, running, fallback="the probe failed: the shipped default is used")
    rows = {c["id"]: c for c in group["components"]}
    used = [c for c in group["components"] if c["used_by"]]
    assert [c["id"] for c in used] == ["language-model:alpha"] and used[0]["used_by"] == ["the director"]
    alpha = rows["language-model:alpha"]
    assert alpha["state"] == "in use" and alpha["parts"] == [] and group["components"][0] is alpha
    assert alpha["picker"]["key"] == "director" and alpha["picker"]["in_effect"] == "alpha"
    assert [o["name"] for o in alpha["picker"]["options"]] == ["alpha", "zeta", "gemma-4-E2B"]
    assert "the probe failed: the shipped default is used" in alpha["notes"]
    assert [c["picker"] for c in group["components"] if c is not alpha] == [None] * (len(rows) - 1)
    files = {c["id"]: c for c in group["components"] if c["part_of"] == alpha["id"]}
    assert {i: (c["label"], c["path"], c["source"], c["loaded"]) for i, c in files.items()} == {
        "model.gguf": ("model", r".local\models\overrides\director\alpha\model.gguf", "override", True),
        "mmproj.gguf": ("vision projector (mmproj)", r".local\models\overrides\director\alpha\mmproj.gguf", "override",
                        True),
    }  # fmt: skip
    assert all(c["notes"] == [] and c["picker"] is None for c in files.values())  # said once, on the model's row
    assert not any(c["label"].startswith("Director") for c in group["components"])
    assert rows["language-model:zeta"]["state"] == "available" and rows["language-model:zeta"]["parts"]
    paths = _listed_paths(group)
    assert len(paths) == len(set(paths)), paths


def test_a_pending_director_pick_marks_the_planned_model_and_says_what_is_loaded_now(tmp_path: Path) -> None:
    site, _ = _director_site(tmp_path)
    running = select_bundle(site.settings, "director", picks={}, disabled=frozenset({"director"}))
    planned = select_bundle(site.settings, "director", picks={"director": "zeta"})
    group = _director_view(site, running, planned)
    zeta = next(c for c in group["components"] if c["used_by"])
    assert zeta["id"] == "language-model:zeta" and zeta["picker"]["selected"] == "zeta"
    files = {c["id"]: c for c in group["components"] if c["part_of"] == zeta["id"]}
    assert files["model.gguf"]["loaded"] is False and files["mmproj.gguf"]["loaded"] is False
    assert files["model.gguf"]["loaded_path"].endswith("gemma-4-E2B-it-UD-Q4_K_XL.gguf")
    assert files["mmproj.gguf"]["loaded_path"].endswith("mmproj-F16.gguf")
    assert group["bundle"]["pending"] is True


def test_a_refused_director_override_is_said_once_on_the_row_of_the_model_used_instead(tmp_path: Path) -> None:
    site, d = _director_site(tmp_path)
    for sub in ("zeta", "alpha"):  # the projector posing as the model: ambiguous
        (d / sub / "model.gguf").unlink()
        tmo.write_mmproj(d / sub / "model.gguf")
    group = _director_view(site, select_bundle(site.settings, "director", picks={}))
    gemma = next(c for c in group["components"] if c["used_by"])
    assert gemma["id"] == "language-model:gemma-4-E2B" and gemma["state"] == "in use"
    refused = [n for c in group["components"] for n in c["notes"] if n.startswith("the override is refused")]
    assert len(refused) == 1 and refused[0] in gemma["notes"]
    assert {c["id"] for c in group["components"] if c["part_of"] == gemma["id"]} == {"model.gguf", "mmproj.gguf"}


def test_with_the_overrides_ignored_the_model_whose_files_are_used_is_marked(tmp_path: Path) -> None:
    site, _ = _director_site(tmp_path)
    off = frozenset({"director"})
    group = _director_view(site, select_bundle(site.settings, "director", picks={}, disabled=off), disabled=off)
    used = [c for c in group["components"] if c["used_by"]]
    assert [c["id"] for c in used] == ["language-model:gemma-4-E2B"]
    assert {c["part_of"] for c in group["components"] if c["id"] in ("model.gguf", "mmproj.gguf")} == {used[0]["id"]}


def test_no_group_lists_a_file_twice(mrig: ModelsRig) -> None:
    """Post-S13 S1: the video model in use lists its part files once (as its part rows, each with its picker); the
    language model the director runs too."""
    with TestClient(mrig.app(web_dist=mrig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/settings/models").json()["models"]
    for group in view["groups"]:
        paths = _listed_paths(group)
        assert len(paths) == len(set(paths)), (group["id"], paths)
    video = next(g for g in view["groups"] if g["id"] == "video")
    owner = next(c for c in video["components"] if c["used_by"])
    vae = _component(view, "video", "video_vae")
    assert vae["part_of"] == owner["id"] and vae["picker"]["in_effect"] == "A-vae.safetensors"


def test_one_image_model_used_for_starting_images_and_the_end_frame_hold_is_one_row(mrig: ModelsRig) -> None:
    """Post-S13 S1: the end-frame hold's klein is its own row only when the starting images use another model (W52:
    another klein model picked for them; the keyframe edits take the first found)."""
    from i_am_the_director_now.application import models_in_use as miu
    from i_am_the_director_now.imagegen import detect
    from i_am_the_director_now.imagegen import still

    settings = mrig.site.settings
    fakes.diffusers_folder(settings.models_overrides_dir / "image", "a-klein", fakes.FLUX_INDEX, fakes.FLUX_CONFIG)
    ctx = ModelsContext(settings, frozenset(), dict, lambda picks: None, None, None, {}, "gpu", {})
    found = detect.installed(settings)
    klein = still.choose_for(found, {})[0].model
    assert klein.id == "a-klein"
    both = miu.image_group(ctx, found, {"image-model": klein.id}, klein)
    rows = {c["id"]: c for c in both["components"]}
    assert "stills-model" not in rows
    image = rows["image-model"]
    assert image["path"] == klein.where and image["label"] == "Image-edit model (starting images, keyframe edits)"
    assert "keyframe edits" in image["used_by"] and "reference sheets" not in image["used_by"]
    assert "keyframe edits: the first FLUX.2 [klein] model found" in image["notes"]
    assert any(n.startswith("keyframe edits: LoRAs fused: ") for n in image["notes"])
    paths = _listed_paths(both)
    assert len(paths) == len(set(paths)), paths
    apart = {c["id"]: c for c in miu.image_group(ctx, found, {"image-model": "flux2-klein-4b"}, klein)["components"]}
    assert apart["image-model"]["path"] != klein.where and apart["stills-model"]["path"] == klein.where
    assert "keyframe edits" in apart["stills-model"]["used_by"]
    assert "keyframe edits" not in apart["image-model"]["used_by"]
    assert apart["stills-model"]["notes"][0] == "the first FLUX.2 [klein] model found"
