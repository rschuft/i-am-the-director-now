"""A user's LoRA of no declared role is a plain video LoRA (post-S13 W23).

The Owner, of a video LoRA he installed under ``overrides\\video\\<model>\\lora\\<name>\\`` with no manifest: "It isn't
in training, it's a video lora like the others." Such a LoRA (factor pairs, no manifest ``kind``, not trained in the app)
is fused into every bundle like the model's other video LoRAs, is never an actor's (not offered to the Cast or a
reference slot), does not take an actor LoRA's place in the limits, and shows as a video LoRA in Settings > Models and
the API view. An actor LoRA - trained in the app, or ``kind = "identity"`` in its manifest - is unchanged. Synthetic
header-only fixture files in a scratch clone; no real LoRA is read.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.application import models_in_use as miu
from i_am_the_director_now.application.runtime_bundles import identity_loras_of
from i_am_the_director_now.models import lora as ml
from i_am_the_director_now.models import overrides as ov
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.training import export

from . import test_model_overrides as tmo
from .test_api import BASE
from .test_lora_slot import GOOD, add_lora, lora_reports, site  # noqa: F401 - the site fixture
from .test_lora_strength import StrengthRig, _row
from .test_training import _metadata


def _plain(site, name: str) -> Path:
    """A LoRA folder the way the Owner installs one, in the video model's override (overrides/video/ltx-2.5/lora):
    the .safetensors alone, no manifest."""
    path = site.settings.models_overrides_dir / "video" / "ltx-2.5" / "lora" / name / f"{name}.safetensors"
    tmo.write_safetensors(path, GOOD, metadata={"config": "{}"})
    return path


def _trained(site, lora_id: str, actor: str) -> None:
    weights = tmo.write_safetensors(site.settings.repo_root / f"{lora_id}-weights.safetensors", GOOD)
    export.install(site.settings.trained_lora_dir, actor, lora_id, weights, _metadata(trigger=lora_id[:4], actor=actor))


def test_a_lora_of_no_declared_role_is_fused_into_every_bundle_and_is_no_actors(site) -> None:
    _plain(site, "sunbeam")
    add_lora(site, "anna")  # kind = "identity" in its manifest: an actor LoRA
    gpu = select_bundle(site.settings, "ltx")
    sunbeam = next(lo for lo in gpu.loras if lo.id == "sunbeam")
    assert ml.plain_lora(sunbeam) and not ml.actor_lora(sunbeam) and sunbeam.kind == "identity"  # recorded as before
    assert dict(sunbeam.detected)["kind"] == "LoRA factor pairs only, no reference metadata, no role declared"
    assert [lo.id for lo in gpu.cast_loras] == ["anna"] and ml.actor_lora(gpu.cast_loras[0])
    assert [lo.id for lo in identity_loras_of(gpu)] == ["anna"]  # what the Cast and the reference slots offer
    report = next(r for r in gpu.slots if r.slot.endswith("/sunbeam"))
    assert report.status == ov.SELECTED and report.plain and report.to_json()["plain"] is True
    assert not lora_reports(gpu)["lora/anna"].plain and "plain" not in lora_reports(gpu)["lora/anna"].to_json()
    # Fused into every bundle: the plain one and an actor's cast bundle alike, the bundle id counting it.
    assert "sunbeam" in [lo.id for lo in select_bundle(site.settings, "ltx", cast_loras=["anna"]).loras]


def test_a_trained_lora_without_a_manifest_stays_an_actors(site) -> None:
    _trained(site, "wren-0001", "actor_00000000000000aa")
    gpu = select_bundle(site.settings, "ltx")
    assert [lo.id for lo in gpu.cast_loras] == ["wren-0001"] and not any(lo.id == "wren-0001" for lo in gpu.loras)
    assert ml.actor_lora(gpu.cast_loras[0]) and not ml.plain_lora(gpu.cast_loras[0])


def test_a_plain_video_lora_counts_only_towards_the_total(site) -> None:
    """Before W23 a LoRA of no declared role took one of the two actor LoRA places, so an actor's trained LoRA was
    refused beside it."""
    _plain(site, "sunbeam")
    _trained(site, "wren-0001", "actor_00000000000000aa")
    _trained(site, "ash-0002", "actor_00000000000000bb")
    gpu = select_bundle(site.settings, "ltx")
    assert [lo.id for lo in gpu.loras] == ["sunbeam"] and [lo.id for lo in gpu.cast_loras] == ["ash-0002", "wren-0001"]
    # The actors' limit stays two.
    _trained(site, "cleo-0003", "actor_00000000000000cc")
    gpu = select_bundle(site.settings, "ltx")
    assert len(gpu.cast_loras) == 2
    refused = [r for r in gpu.slots if r.slot.startswith("trained/") and r.status == ov.REJECTED]
    assert len(refused) == 1 and "over the limit" in refused[0].reason and "of kind identity" in refused[0].reason


def test_settings_models_shows_a_video_lora_not_an_actor_lora(tmp_path, monkeypatch) -> None:
    import i_am_the_director_now.models.lora as lora_module
    from i_am_the_director_now.models import picks as model_picks

    from .test_lora_slot import CONNECTOR_CONFIG, TRANSFORMER

    monkeypatch.setitem(tmo.STRUCTURES, "transformer", TRANSFORMER)
    monkeypatch.delenv(lora_module.LORA_DIR_ENV, raising=False)
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    monkeypatch.delenv(model_picks.PICKS_ENV, raising=False)
    write = tmo.write_safetensors
    with monkeypatch.context() as m:
        m.setattr(tmo, "write_safetensors", lambda path, tensors, fill=0, metadata=None: write(
            path, tensors, fill, metadata or CONNECTOR_CONFIG))  # fmt: skip
        models = tmo.Site(tmp_path / "clone")
    _plain(models, "sunbeam")
    add_lora(models, "anna")
    rig = StrengthRig(tmp_path / "app", models)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/settings/models").json()["models"]
        cast_offer = [lo.id for lo in rig.runtime.identity_loras]
    row = _row(view, "lora:sunbeam")
    assert row["label"] == "Video LoRA sunbeam" and row["role"] == miu.PLAIN_ROLE == "video"
    assert row["notes"] == [miu.PLAIN_LORA_NOTE] and row["used_by"] == [miu.USED_BY_EVERY_RENDER]
    assert "actor" not in " ".join([row["label"], *row["notes"], *row["used_by"]]).lower()
    anna = _row(view, "lora:anna")
    assert anna["label"].startswith("Actor LoRA anna") and anna["role"] == "actor identity"
    assert cast_offer == ["anna"]  # the Cast's LoRA list and the reference slots never offer it


def test_a_switched_off_plain_lora_is_still_shown_as_a_video_lora(site) -> None:
    from i_am_the_director_now.models import picks as model_picks

    _plain(site, "sunbeam")
    gpu = select_bundle(site.settings, "ltx", picks={model_picks.lora_switch_key("ltx-2.5", "sunbeam"): "off"})
    report = next(r for r in gpu.slots if r.slot.endswith("/sunbeam"))
    assert report.status == ov.OFF and report.plain


@pytest.mark.parametrize("manifest", ['kind = "identity"\n', 'base_model = "x"\nkind = "identity"\ntrigger = "t"\n'])
def test_a_manifest_that_declares_identity_keeps_an_actor_lora(site, manifest: str) -> None:
    folder = site.slot("lora") / "anna"
    tmo.write_safetensors(folder / "anna.safetensors", GOOD, metadata={"config": "{}"})
    (folder / "manifest.toml").write_text(manifest, encoding="utf-8")
    gpu = select_bundle(site.settings, "ltx")
    assert [lo.id for lo in gpu.cast_loras] == ["anna"] and gpu.loras == ()


# --- W23b: an actor given a LoRA before it became a plain video LoRA ----------------------------------------------


def _models_site(tmp_path, monkeypatch):  # noqa: ANN001, ANN202
    import i_am_the_director_now.models.lora as lora_module
    from i_am_the_director_now.models import picks as model_picks

    from .test_lora_slot import CONNECTOR_CONFIG, TRANSFORMER

    monkeypatch.setitem(tmo.STRUCTURES, "transformer", TRANSFORMER)
    monkeypatch.delenv(lora_module.LORA_DIR_ENV, raising=False)
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    monkeypatch.delenv(model_picks.PICKS_ENV, raising=False)
    write = tmo.write_safetensors
    with monkeypatch.context() as m:
        m.setattr(tmo, "write_safetensors", lambda path, tensors, fill=0, metadata=None: write(
            path, tensors, fill, metadata or CONNECTOR_CONFIG))  # fmt: skip
        return tmo.Site(tmp_path / "clone")


def test_an_earlier_actor_binding_gives_a_plain_lora_neither_a_strength_nor_a_segment(tmp_path, monkeypatch) -> None:
    """The decision: the binding is kept as stored and ignored; a plain LoRA's strength comes from Settings only."""
    from i_am_the_director_now.application.runtime_bundles import video_selection_picks
    from i_am_the_director_now.models import picks as model_picks

    models = _models_site(tmp_path, monkeypatch)
    _plain(models, "sunbeam")
    add_lora(models, "anna")  # an actor LoRA by its manifest
    stored = {model_picks.actor_strength_key("actor_ash"): "1.4", model_picks.actor_strength_key("actor_anna"): "0.7"}
    pairs = [("actor_ash", "sunbeam"), ("actor_anna", "anna")]
    gpu = select_bundle(models.settings, "ltx", picks=video_selection_picks(stored, pairs))
    sunbeam = next(lo for lo in gpu.loras if lo.id == "sunbeam")
    anna = next(lo for lo in gpu.cast_loras if lo.id == "anna")
    assert (sunbeam.strength, sunbeam.strength_from) == (1.0, "default")  # the actor's 1.4 never applies
    assert (anna.strength, anna.strength_from) == (0.7, "app")  # an actor LoRA keeps its actor's strength
    own = {**stored, model_picks.strength_key("ltx-2.5", "sunbeam"): "0.6"}  # set in Settings
    gpu = select_bundle(models.settings, "ltx", picks=video_selection_picks(own, pairs))
    assert next(lo for lo in gpu.loras if lo.id == "sunbeam").strength == 0.6
    assert "sunbeam" not in [lo.id for lo in identity_loras_of(gpu)]  # no actor's segment brings it: every render does
    rig = StrengthRig(tmp_path / "app", models, actors={"actor_ash": ("Ash", "sunbeam")})
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        row = _row(c.get("/api/settings/models").json()["models"], "lora:sunbeam")
    assert row["strength_control"]["key"] == model_picks.strength_key("ltx-2.5", "sunbeam")  # its own, not Ash's
    assert rig.runtime.plain_lora_ids() == {"sunbeam"}
    assert rig.runtime._actor_strength_control("actor_ash", "sunbeam") is None


def test_the_cast_says_an_actors_old_lora_is_a_video_lora_now(tmp_path) -> None:
    from i_am_the_director_now.cast.library import PLAIN_LORA_STATUS

    from .test_lora_delete import _client
    from .test_lora_references import RefRig

    rig = RefRig(tmp_path)
    with _client(rig) as c:
        assert c.get("/").status_code == 200
        aid = next(a for a in c.post("/api/cast/actors", json={"name": "Ash"}).json()["actors"])["actor_id"]
        rig.runtime.cast.rows.update_actor(aid, {"lora_id": "sunbeam"})  # bound by an earlier build
        rig.runtime.plain_lora_ids = lambda: frozenset({"sunbeam"})
        actor = next(a for a in c.get("/api/cast").json()["actors"] if a["actor_id"] == aid)
    assert actor["lora_id"] == "sunbeam" and actor["lora_plain"] is True  # the binding is kept as stored
    assert actor["lora_status"] == f"sunbeam: {PLAIN_LORA_STATUS}" and "not loaded" not in actor["lora_status"]
    assert PLAIN_LORA_STATUS == "now a video LoRA used in every render; set its strength in Settings"
