"""W12: every LoRA's strength is adjusted in the app (the Owner's decision of 2026-11-27: "I need the strength to be
adjustable in the app, not with flat files.").

The app keeps the value with its model picks (``models/picks.py``: ``lora-strength:<model>:<name>``, an actor's LoRA by
actor ``actor-strength:<actor id>``); precedence: the app's value, then the LoRA's file, then the default. A video LoRA's
change applies from the next segment (the bundle id changes, so the video model reloads), an image LoRA's at the next
image job. The model selections here are real (``select_bundle`` over the tiny synthetic transformer of
``test_lora_slot``); the runtime is the real SceneRuntime over the fake director/media of the API tests.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from i_am_the_director_now.application import models_in_use as miu
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.models_in_use import ModelsContext
from i_am_the_director_now.application.runtime import GpuSelection, SceneRuntime, bundle_options
from i_am_the_director_now.application.runtime_bundles import identity_loras_of, video_selection_picks
from i_am_the_director_now.domain.types import Phase
from i_am_the_director_now.imagegen import detect
from i_am_the_director_now.imagegen import recipe as image_recipe
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig, pinned_bundle_probe
from i_am_the_director_now.inference.worker import CAST_LORAS_ENV, FAKE_ENV, cast_loras_from_env
from i_am_the_director_now.models import picks as model_picks
from i_am_the_director_now.models.resolver import select_bundle
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.prompts import PromptCatalog
from i_am_the_director_now.application.runtime_ports import CastCannot

from . import imagegen_fakes as fakes
from . import test_model_overrides as tmo
from .test_api import BASE, REPO, Rig
from .test_lora_slot import CONNECTOR_CONFIG, TRANSFORMER, add_lora
from .test_references_api import RefDirector
from .test_scene_model import SwitchRenderer
from .test_scene_runtime import SEED, TIMEOUT

LTX = "ltx-2.5"
NO_STRENGTH = 'base_model = "LTX-2.5 distilled"\nkind = "identity"\ntrigger = "ohwx"\n'


@pytest.fixture
def models(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    """A clone with the LoRA tests' transformer and two identity LoRAs: ``look`` (its manifest.toml says 0.8) and
    ``plain`` (its manifest gives no strength: 1.0)."""
    import i_am_the_director_now.models.lora as ml
    import i_am_the_director_now.models.overrides as ov

    monkeypatch.setitem(tmo.STRUCTURES, "transformer", TRANSFORMER)
    monkeypatch.delenv(ml.LORA_DIR_ENV, raising=False)
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    monkeypatch.delenv(model_picks.PICKS_ENV, raising=False)
    write = tmo.write_safetensors
    with monkeypatch.context() as m:
        m.setattr(tmo, "write_safetensors", lambda path, tensors, fill=0, metadata=None: write(
            path, tensors, fill, metadata or CONNECTOR_CONFIG))  # fmt: skip
        site = tmo.Site(tmp_path / "clone")
    add_lora(site, "look", strength=0.8)
    add_lora(site, "plain", manifest=NO_STRENGTH)
    return site


def _lora(bundle, lora_id: str):  # noqa: ANN001, ANN201
    return next(x for x in (*bundle.loras, *bundle.cast_loras) if x.id == lora_id)


class StrengthCast(CastCannot):
    """The cast port: actors (id -> (name, LoRA id)) whose LoRA the test changes, as the Cast does."""

    def __init__(self, root: Path, actors: dict[str, tuple[str, str | None]]) -> None:
        self.root = root / "cast"
        self.root.mkdir(parents=True)
        self.actors = actors
        self.rows = SimpleNamespace(actors=lambda: [{"actor_id": a, "name": n, "lora_id": lo}
                                                    for a, (n, lo) in self.actors.items()])  # fmt: skip

    def pairs(self) -> list[tuple[str, str]]:
        return [(a, lo) for a, (_n, lo) in self.actors.items() if lo]

    def close(self) -> None:
        pass


class StrengthRig(Rig):
    """The API rig with real model selections, the app's picks in its SQLite preferences, and a cast; the runtime is
    wired as ``start_scene_runtime`` wires it (``reselect`` with the actors' strengths, ``ModelsContext.actor_loras``)."""

    def __init__(self, root: Path, site, renderer=None, actors=None) -> None:  # noqa: ANN001
        super().__init__(root)
        self.persistent = True
        self.site = site
        self.renderer = renderer if renderer is not None else SwitchRenderer()
        self.cast = StrengthCast(root, actors or {})
        self.image = root / "table.png"
        Image.new("RGB", (1200, 900), (120, 90, 60)).save(self.image)
        self.selections: list[GpuSelection] = []

    def factory(self, settings):  # noqa: ANN001, ANN201
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media, self.cast.root))
        models = self.site.settings

        def stored() -> dict[str, str]:
            return model_picks.normalized(store.load_preferences().get(model_picks.PREFERENCE_KEY))

        def reselect(picks: dict[str, str] | None = None) -> GpuSelection:  # as start_scene_runtime does
            chosen = video_selection_picks(stored(), self.cast.pairs()) if picks is None else picks
            again = select_bundle(models, "ltx", picks=chosen)
            options = bundle_options(again, chosen)
            selection = GpuSelection(again.bundle_id, identity_loras_of(again), options, None, chosen,
                                     dict(options.bundles))  # fmt: skip
            self.selections.append(selection)
            return selection

        launch = reselect()
        self.launch = launch
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=RefDirector(), renderer=self.renderer, media=self.media,
                                    gpu_bundle_id=launch.bundle_id, store=store, prompts=prompts, cast=self.cast,
                                    identity_loras=launch.identity_loras, fixed_length=recipe.SEGMENT_FRAMES,
                                    reselect=reselect, **launch.options.runtime_kwargs())  # fmt: skip
        self.runtime.models_context = ModelsContext(
            models, frozenset(), stored, lambda p: store.save_preferences({model_picks.PREFERENCE_KEY: p}),
            select_bundle(models, "director", picks={}), None, dict(launch.bundles), launch.bundle_id, dict(launch.picks),
            reselect, actor_loras=self.cast.pairs)  # fmt: skip
        return self.runtime

    def start(self) -> SceneRuntime:
        return self.factory(self.settings)

    def published(self, revision: int):  # noqa: ANN201
        record = self.runtime.wait_for_revision(revision, TIMEOUT)
        assert record.status is Phase.PUBLISHED, record
        return record

    def request(self, revision: int):  # noqa: ANN201
        return next(r for r in self.renderer.requests if r.revision == revision)


def _video(view: dict) -> dict:
    return next(g for g in view["groups"] if g["id"] == "video")


def _row(view: dict, row_id: str) -> dict:
    return next(c for g in view["groups"] for c in g["components"] if c["id"] == row_id)


# --- the stored value -------------------------------------------------------------------------------------------------


def test_a_strength_is_checked_refused_outside_the_range_and_kept_to_3_decimals_as_exact_text() -> None:
    """W12b: -10..10, rounded to 3 decimals; a value outside the range is refused, never clamped."""
    assert model_picks.checked_strength(0.85) == 0.85 and model_picks.checked_strength(1) == 1.0
    assert model_picks.checked_strength(7.5) == 7.5 and model_picks.checked_strength(-3) == -3.0  # no clamping
    assert model_picks.checked_strength(10) == 10.0 and model_picks.checked_strength(-10) == -10.0  # the ends
    assert model_picks.checked_strength(0.097) == 0.097 and model_picks.strength_text(0.097) == "0.097"
    assert model_picks.checked_strength(0.0975) == 0.098 and model_picks.checked_strength(0.1 + 0.2) == 0.3
    assert math.copysign(1.0, model_picks.checked_strength(-0.0001)) == 1.0  # never a stored "-0.0"
    for bad in (True, "0.5", None, math.nan, math.inf, -math.inf, [1.0], 10.5, -10.001, 11, 10.0004):
        with pytest.raises(ValueError, match="from -10 to 10"):
            model_picks.checked_strength(bad)
    for value in (0.85, -1.95, 0.3, 2.0, 0.0, 0.097, -10.0, 10.0, 9.999):
        assert float(model_picks.strength_text(value)) == value  # the worker parses exactly the stored value
    assert model_picks.strength_value("7.5") == 7.5 and model_picks.strength_value("-10.0") == -10.0
    assert model_picks.strength_value("10.5") is None and model_picks.strength_value("nan") is None
    assert model_picks.strength_value("x") is None and model_picks.strength_value(None) is None


def test_an_actors_strength_is_written_as_the_strength_of_the_lora_that_actor_has_now() -> None:
    stored = {model_picks.actor_strength_key("actor_anna"): "1.4", model_picks.strength_key(LTX, "anna-v1"): "0.3",
              model_picks.strength_key(LTX, "look"): "0.6", model_picks.lora_switch_key(LTX, "look"): "on"}
    video = video_selection_picks(stored, [("actor_anna", "anna-v1")])
    # W23b: under its own name, so the selection gives it to an actor LoRA only (over the LoRA's own value).
    assert video[model_picks.actor_lora_strength_key(LTX, "anna-v1")] == "1.4"
    assert video[model_picks.strength_key(LTX, "anna-v1")] == "0.3"
    assert video[model_picks.strength_key(LTX, "look")] == "0.6"
    assert model_picks.actor_strength_key("actor_anna") not in video  # the worker gets LoRA strengths only
    retrained = video_selection_picks(stored, [("actor_anna", "anna-v2")])
    assert retrained[model_picks.actor_lora_strength_key(LTX, "anna-v2")] == "1.4"
    assert model_picks.actor_lora_strength_key(LTX, "anna-v1") not in retrained  # the old LoRA keeps its own value


# --- precedence and Reset ---------------------------------------------------------------------------------------------


def test_the_apps_value_wins_over_the_file_then_the_default_and_reset_removes_it(models, tmp_path: Path) -> None:
    """Precedence: the app's value, then the LoRA's manifest.toml, then 1.0; "Reset" removes the app's value and the
    control says where the value comes from."""
    plain = select_bundle(models.settings, "ltx", picks={})
    assert _lora(plain, "look").strength == 0.8 and _lora(plain, "look").strength_from == "file"
    assert _lora(plain, "plain").strength == 1.0 and _lora(plain, "plain").strength_from == "default"
    key = model_picks.strength_key(LTX, "look")
    chosen = select_bundle(models.settings, "ltx", picks={key: "1.35"})
    assert _lora(chosen, "look").strength == 1.35 and _lora(chosen, "look").strength_from == "app"
    assert _lora(chosen, "look").file_strength == 0.8
    assert chosen.bundle_id == plain.bundle_id  # identity LoRAs are fused per cast: the cast bundles change
    assert chosen.picks[key] == "1.35"  # the bundle records the strength with its picks

    rig = StrengthRig(tmp_path / "rig", models)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        view = c.get("/api/settings/models").json()["models"]
        control = _row(view, "lora:look")["strength_control"]
        assert control["value"] == 0.8 and control["source"] == "file" and control["app"] is None
        assert control["source_label"] == "from the LoRA's file" and control["file"] == 0.8
        assert (control["min"], control["max"], control["decimals"]) == (-10.0, 10.0, 3)
        assert control["applies_to"] == "the next segment" and "reloads the video model" in control["note"]
        default = _row(view, "lora:plain")["strength_control"]
        assert default["value"] == 1.0 and default["source"] == "default" and default["source_label"] == "default"

        view = c.put("/api/settings/lora-strength", json={"key": key, "value": 1.35}).json()["models"]
        control = _row(view, "lora:look")["strength_control"]
        assert control["value"] == 1.35 and control["source"] == "app" and control["source_label"] == "set here"
        assert _row(view, "lora:look")["strength"] == 1.35  # the selection the next segment renders with
        stored = rig.runtime.models_context.picks()
        assert stored[key] == "1.35"

        view = c.put("/api/settings/lora-strength", json={"key": key, "value": None}).json()["models"]  # Reset
        control = _row(view, "lora:look")["strength_control"]
        assert control["value"] == 0.8 and control["source"] == "file" and control["app"] is None
        assert key not in rig.runtime.models_context.picks()
        assert _row(view, "lora:look")["strength"] == 0.8


def test_the_server_refuses_a_value_outside_the_range_and_validates_the_key(models, tmp_path: Path) -> None:
    """W12b: -10..10 is accepted (rounded to 3 decimals); 10.5, -10.001 or text is refused with 422 and nothing is
    stored (W12 clamped to -2..2)."""
    rig = StrengthRig(tmp_path / "rig", models)
    key = model_picks.strength_key(LTX, "look")
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        view = c.put("/api/settings/lora-strength", json={"key": key, "value": 9}).json()["models"]
        assert _row(view, "lora:look")["strength_control"]["value"] == 9.0  # beyond W12's 2: kept as given
        view = c.put("/api/settings/lora-strength", json={"key": key, "value": -4.25}).json()["models"]
        assert _row(view, "lora:look")["strength_control"]["value"] == -4.25
        view = c.put("/api/settings/lora-strength", json={"key": key, "value": 0.0975}).json()["models"]
        assert _row(view, "lora:look")["strength_control"]["value"] == 0.098  # rounded to 3 decimals
        view = c.put("/api/settings/lora-strength", json={"key": key, "value": -2}).json()["models"]
        assert rig.runtime.models_context.picks()[key] == "-2.0"
        before = dict(rig.runtime.models_context.picks())
        for value in (10.5, -10.001, "abc", 11, -1e9):
            refused = c.put("/api/settings/lora-strength", json={"key": key, "value": value})
            assert refused.status_code == 422, value
            assert rig.runtime.models_context.picks() == before, value  # nothing stored, nothing clamped
        out = c.put("/api/settings/lora-strength", json={"key": key, "value": 10.5}).json()["detail"]
        assert out == "a LoRA strength is a number from -10 to 10, not 10.5"
        for body in ({"key": key, "value": "1.2"}, {"key": key, "value": True}, {"key": key},
                     {"key": key, "value": 1.0, "extra": 1}, {"key": "", "value": 1.0}):  # fmt: skip
            assert c.put("/api/settings/lora-strength", json=body).status_code == 422, body
        nan = c.put("/api/settings/lora-strength", content=json.dumps({"key": key, "value": math.nan}),
                    headers={"Content-Type": "application/json"})  # fmt: skip
        assert nan.status_code == 422 and rig.runtime.models_context.picks()[key] == "-2.0"
        missing = c.put("/api/settings/lora-strength", json={"key": model_picks.strength_key(LTX, "nope"), "value": 1})
        assert missing.status_code == 409 and "no video LoRA" in missing.json()["detail"]
        actor = c.put("/api/settings/lora-strength", json={"key": model_picks.actor_strength_key("nobody"), "value": 1})
        assert actor.status_code == 409 and "has no LoRA" in actor.json()["detail"]
        odd = c.put("/api/settings/lora-strength", json={"key": "lora-on:ltx-2.5:look", "value": 1})
        assert odd.status_code == 409
        pick = c.put("/api/settings/model-pick", json={"key": key, "choice": "1.0"})  # never through the picker
        assert pick.status_code == 409 and "strength control" in pick.json()["detail"]
    assert rig.runtime.faults == []


@pytest.mark.parametrize("value", [0.097, -10, 10, 1])
def test_a_strength_reaches_the_next_segments_lora_entry_exactly(models, tmp_path: Path, value: float) -> None:
    """W12b: a value set over HTTP (-10..10, up to 3 decimals) is stored as exact text, the next segment renders on a
    bundle whose ``look`` LoRA has exactly that strength (its per-segment LoRA entry), and the GPU worker's own
    selection from the picks it is given (through its environment) fuses exactly that value."""
    rig = StrengthRig(tmp_path / "rig", models)
    key = model_picks.strength_key(LTX, "look")
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        rt = rig.runtime
        rig.published(rt.submit_seed(rig.image, SEED))
        reply = c.put("/api/settings/lora-strength", json={"key": key, "value": value})
        assert reply.status_code == 200, reply.text
        control = _row(reply.json()["models"], "lora:look")["strength_control"]
        assert control["value"] == value and control["source"] == "app"
        assert rt.models_context.picks()[key] == repr(float(value))  # "0.097", "-10.0", "10.0", "1.0"
        nxt = rig.published(rt.submit_instruction("he waves"))
        notes = rt.render_model_notes(rig.request(nxt.revision).model_bundle_id)
        entry = next(x for x in notes["loras"] if x["id"] == "look")
        assert entry == {"id": "look", "kind": "identity", "strength": value, "strength_from": "app"}
        assert notes["picks"][key] == repr(float(value))
        worker = model_picks.from_env({model_picks.PICKS_ENV: model_picks.to_env(notes["picks"])})
        again = select_bundle(models.settings, "ltx", picks=worker)
        assert _lora(again, "look").strength == value  # exactly, not approximately
    assert rig.runtime.faults == []


# --- when it applies --------------------------------------------------------------------------------------------------


def test_a_change_applies_from_the_next_segment_and_a_running_render_keeps_its_strength(models, tmp_path: Path) -> None:
    """``look`` is given to no actor, so every render fuses it. Its strength changes while a continuation renders: that
    render publishes with the bundle (and strength) it started with; the next segment renders on the new bundle,
    whose worker variant selects with the new strength. Each render records the strengths it used."""
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    key = model_picks.strength_key(LTX, "look")
    try:
        opening = rig.published(rt.submit_seed(rig.image, SEED))
        before = rig.request(opening.revision).model_bundle_id
        assert before == rig.launch.options.cast_bundles[rig.launch.bundle_id][("look", "plain")]
        rig.renderer.gates["continuation"] = gate = threading.Event()
        running = rt.submit_instruction("he waves")
        deadline = threading.Event()
        for _ in range(int(TIMEOUT * 20)):
            if any(r.revision == running for r in rig.renderer.requests):
                break
            deadline.wait(0.05)
        assert rig.request(running).model_bundle_id == before
        rt.set_lora_strength(key, 1.5)  # while it renders
        gate.set()
        kept = rig.published(running)
        assert kept.status is Phase.PUBLISHED and rig.request(running).model_bundle_id == before
        notes = rt.render_model_notes(before)
        assert {x["id"]: x["strength"] for x in notes["loras"]} == {"look": 0.8, "plain": 1.0}
        assert key not in notes["picks"]
        nxt = rig.published(rt.submit_instruction("he sits down"))
        after = rig.request(nxt.revision).model_bundle_id
        assert after != before  # the strength is part of the bundle id: the video model reloads
        assert rig.renderer.switches[-1] == (before, after)
        notes = rt.render_model_notes(after)  # the per-segment record (media provenance "models")
        assert {x["id"]: (x["strength"], x["strength_from"]) for x in notes["loras"]} == {
            "look": (1.5, "app"), "plain": (1.0, "default")}
        assert notes["picks"][key] == "1.5" and notes["bundle_id"] == after
        # A retry of an older segment renders with today's strength (the scene's bundle now), as the switches do.
        assert rt.snapshot().gpu_bundle_id == rig.selections[-1].bundle_id
    finally:
        rt.close()
    assert rt.faults == []


def test_a_strength_change_keeps_a_pending_pick_pending(models, tmp_path: Path) -> None:
    """Only the strengths apply from the next segment: a LoRA switched off in Settings still waits for the next scene."""
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    try:
        rig.published(rt.submit_seed(rig.image, SEED))
        rt.set_model_pick(model_picks.lora_switch_key(LTX, "plain"), "off")
        rt.set_lora_strength(model_picks.strength_key(LTX, "look"), 0.4)
        ctx = rt.models_context
        assert model_picks.lora_switch_key(LTX, "plain") not in ctx.adopted_picks and ctx.dirty
        assert ctx.adopted_picks[model_picks.strength_key(LTX, "look")] == "0.4"
        nxt = rig.published(rt.submit_instruction("he waves"))
        fused = {x["id"]: x["strength"] for x in rt.render_model_notes(rig.request(nxt.revision).model_bundle_id)["loras"]}
        assert fused == {"look": 0.4, "plain": 1.0}  # plain still on until the next scene
        planned = ctx.planned.bundles[ctx.planned.bundle_id]  # the next scene: plain off, look at its new strength
        assert [(x.id, x.strength) for x in planned.cast_loras] == [("look", 0.4)]
    finally:
        rt.close()
    assert rt.faults == []


# --- the GPU worker receives exactly the stored value -----------------------------------------------------------------


def test_the_fake_gpu_worker_is_started_on_the_new_bundle_with_exactly_the_stored_strength(models, tmp_path: Path) -> None:
    """The real GPU client and worker process (fake pipeline): after a strength change the next render's job names a
    new bundle; the client starts a worker for it whose environment carries the stored value, and that worker's own
    selection (``select_bundle`` with that environment) fuses exactly that value and arrives at the same bundle id."""
    root = tmp_path / "rig"
    root.mkdir()
    spawned: list[dict] = []
    from i_am_the_director_now.childproc import ManagedChild

    def spawn(args, **kw):  # noqa: ANN001, ANN003, ANN202
        spawned.append({"bundle": args[args.index("--bundle-id") + 1], "env": dict(kw["env"])})
        return ManagedChild(args, **kw)

    launch_gpu = select_bundle(models.settings, "ltx", picks={})
    launch_options = bundle_options(launch_gpu, {})
    client = GpuWorkerClient(
        WorkerConfig(allow_roots=(root / "media",), cwd=root, ready_timeout_s=60.0, log_file=root / "gpu-worker.log",
                     extra_env=((FAKE_ENV, "1"),)),
        bundle_probe=pinned_bundle_probe(launch_gpu.bundle_id), spawn=spawn, variants=launch_options.variants)  # fmt: skip
    rig = StrengthRig(root, models, renderer=client)
    rt = rig.start()
    stored = 0.097  # W12b: 3 decimals reach the worker process unchanged
    key = model_picks.strength_key(LTX, "look")
    try:
        before = rig.published(rt.submit_seed(rig.image, SEED)).gpu_bundle_id
        rt.set_lora_strength(key, stored)
        after = rig.published(rt.submit_instruction("he waves")).gpu_bundle_id
    finally:
        rt.close()
    assert rt.faults == []
    assert before != after and [s["bundle"] for s in spawned] == [before, after]
    env = spawned[-1]["env"]
    received = model_picks.from_env(env)
    assert received[key] == model_picks.strength_text(stored) == "0.097"
    again = select_bundle(models.settings, "ltx", picks=received,
                          cast_loras=cast_loras_from_env(env.get(CAST_LORAS_ENV)))  # the worker's own selection
    assert again.bundle_id == after
    assert {x.id: x.strength for x in again.loras} == {"look": stored, "plain": 1.0}
    first = model_picks.from_env(spawned[0]["env"])
    assert key not in first  # the first worker selected with the file's value


# --- an actor's LoRA, kept by actor -----------------------------------------------------------------------------------


def test_an_actors_strength_survives_a_retrain_and_shows_on_the_actors_card(models, tmp_path: Path) -> None:
    """Anna has the LoRA ``look``; her strength is kept by actor. "Retrained" (a new LoRA ``look2`` bound to her, the
    models selected again as the training does), the new LoRA has her strength and the old one its file's again."""
    shutil.rmtree(models.slot("lora") / "plain")  # two identity LoRAs load at most
    add_lora(models, "look2", manifest=NO_STRENGTH)
    rig = StrengthRig(tmp_path / "rig", models, actors={"actor_anna": ("Anna", "look")})
    rt = rig.start()
    key = model_picks.actor_strength_key("actor_anna")
    try:
        card = rt._actor_strength_control("actor_anna", "look")
        assert card["key"] == key and card["value"] == 0.8 and card["source"] == "file"
        view = rt.set_lora_strength(key, 1.6)
        row = _row(view, "lora:look")
        assert row["strength_control"]["key"] == key and row["strength_control"]["value"] == 1.6
        assert _row(view, "lora:look2")["strength_control"]["key"] == model_picks.strength_key(LTX, "look2")
        assert {x.id: x.strength for x in rt.identity_loras} == {"look": 1.6, "look2": 1.0}
        card = rt._actor_strength_control("actor_anna", "look")
        assert card["value"] == 1.6 and card["source"] == "app" and card["file"] == 0.8

        rig.cast.actors["actor_anna"] = ("Anna", "look2")  # the training binds her new LoRA, then reloads the models
        rt.reload_models()
        assert {x.id: x.strength for x in rt.identity_loras} == {"look": 0.8, "look2": 1.6}
        card = rt._actor_strength_control("actor_anna", "look2")
        assert card["value"] == 1.6 and card["source"] == "app" and card["file"] is None
        assert rt.models_context.picks()[key] == "1.6"

        rig.cast.actors["actor_anna"] = ("Anna", "look")  # given her old LoRA again in the Cast: it follows her
        assert rt.cast_loras_changed() is True
        assert {x.id: x.strength for x in rt.identity_loras} == {"look": 1.6, "look2": 1.0}
        del rig.cast.actors["actor_anna"]  # deleted: her strength is forgotten
        rt.cast_loras_changed()
        assert key not in rt.models_context.picks()
        assert {x.id: x.strength for x in rt.identity_loras} == {"look": 0.8, "look2": 1.0}
        with pytest.raises(SubmissionRejected, match="has no LoRA"):
            rt.set_lora_strength(key, 1.0)
    finally:
        rt.close()
    assert rt.faults == []


# --- image LoRAs ------------------------------------------------------------------------------------------------------


def test_an_image_loras_strength_applies_to_the_next_image_job_with_its_own_precedence(tmp_path: Path) -> None:
    """An image LoRA: the app's value, then its image-model.toml strength, then its role's recipe strength."""
    from i_am_the_director_now.settings import Settings

    settings = Settings(repo_root=tmp_path, port=8799)
    fakes.image_slot(settings.models_overrides_dir)
    found = detect.installed(settings)
    angle = next(x for x in found.loras if x.role == detect.OTHER_ROLE)  # the klein LoRA, switched on for Fit here
    key = model_picks.strength_key(angle.base, angle.id)
    on = {detect.use_key(angle, detect.FIT): "on"}
    chosen = found.choose(on, detect.FIT)
    role = image_recipe.EXTRA_LORA_STRENGTH
    expected = angle.strength if angle.strength is not None else role
    assert {x["id"]: x["strength"] for x in image_recipe.job_loras(chosen)}[angle.id] == expected
    chosen = found.choose({**on, key: "0.35"}, detect.FIT)
    assert {x["id"]: x["strength"] for x in image_recipe.job_loras(chosen)}[angle.id] == 0.35
    picks = {model_picks.PREFERENCE_KEY: {key: "0.35", model_picks.strength_key(LTX, "look"): "1.5"}}
    from i_am_the_director_now.imagegen.jobs import image_picks

    assert image_picks(picks) == {key: "0.35"}  # the image jobs read their own strengths, never the video ones
    control = miu.image_strength_control({key: "0.35"}, angle, float(role))
    assert control["value"] == 0.35 and control["source"] == "app" and control["applies_to"] == "the next image job"
    control = miu.image_strength_control({}, angle, float(role))
    assert control["source"] == ("file" if angle.strength is not None else "default") and control["value"] == expected


def test_models_selected_again_without_identity_loras_keep_the_workers_picks(tmp_path: Path) -> None:
    """A selection without identity LoRAs has no worker variants of its own. Selected again (a trained LoRA, a model
    downloaded), the worker that starts next must still select with that selection's picks, never with the launch's."""
    launch = {model_picks.lora_switch_key(LTX, "made-up"): "on"}
    now = {model_picks.lora_switch_key(LTX, "made-up"): "off"}  # a pick adopted since, at a scene start
    again = GpuSelection("ltx25-distilled@aaaaaaaaaaaa", (), bundle_options(SimpleNamespace(bundle_id="x"), now), None,
                         dict(now), {})  # fmt: skip
    assert again.options.variants is None  # (no identity LoRA: no variants)
    root = tmp_path / "rig"
    root.mkdir()
    client = GpuWorkerClient(WorkerConfig(allow_roots=(root,), cwd=root,
                                          extra_env=((model_picks.PICKS_ENV, model_picks.to_env(launch)),)),
                             bundle_probe=pinned_bundle_probe("ltx25-distilled@0123456789ab"))  # fmt: skip
    from .test_scene_runtime import FakeDirector, FakeMedia

    rt = SceneRuntime(director=FakeDirector(), renderer=client, media=FakeMedia(root / "media"),
                      gpu_bundle_id="ltx25-distilled@0123456789ab", reselect=lambda: again)  # fmt: skip
    started: list[dict] = []

    class NotStarted(Exception):
        pass

    def spawn(args, **kw):  # noqa: ANN001, ANN003, ANN202
        started.append({"bundle": args[args.index("--bundle-id") + 1], "env": dict(kw["env"])})
        raise NotStarted

    client._spawn = spawn  # noqa: SLF001
    try:
        rt.reload_models()
        with pytest.raises(NotStarted):
            client.start()
    finally:
        rt.close()
    assert started[0]["bundle"] == again.bundle_id
    assert model_picks.from_env(started[0]["env"]) == now  # the selection's picks, not the launch's


# --- a strength change and a scene start's model selection, at the same time -----------------------------------------


class NoticedLock:
    """The runtime's model-selection lock, saying (``waits``) when a second thread has to wait for it."""

    def __init__(self, waits: threading.Event) -> None:
        self._lock = threading.RLock()
        self._waits = waits

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._lock.acquire(blocking=False):
            return True
        self._waits.set()
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


def _fused(rig: StrengthRig, revision: int) -> dict[str, float]:
    notes = rig.runtime.render_model_notes(rig.request(revision).model_bundle_id)
    return {x["id"]: x["strength"] for x in notes["loras"]}


def test_a_strength_changed_while_a_scene_start_selects_its_models_is_not_lost(models, tmp_path: Path) -> None:
    """A scene start selects its models (a LoRA switched off waits for it) with the strengths stored then. A strength set
    while it selects applies once that start has adopted its models, never undone by the start's older selection: the
    next segment renders with it."""
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    key = model_picks.strength_key(LTX, "look")
    planning, go = threading.Event(), threading.Event()
    rt._selecting = NoticedLock(go)  # noqa: SLF001
    try:
        rig.published(rt.submit_seed(rig.image, SEED))
        rt.set_model_pick(model_picks.lora_switch_key(LTX, "plain"), "off")  # waits for the next scene start
        ctx = rt.models_context
        real, armed = ctx.reselect, [True]

        def reselect(picks=None):  # noqa: ANN001, ANN202
            selection = real(picks)  # with the picks stored now
            if picks is None and armed:  # the scene start's selection, made: the strength is set now
                armed.clear()
                planning.set()
                assert go.wait(TIMEOUT)
            return selection

        ctx.reselect = reselect

        def strength() -> None:
            assert planning.wait(TIMEOUT)
            try:
                rt.set_lora_strength(key, 1.5)
            finally:
                go.set()  # done (a build without the selection lock), or it waited for the lock: either way

        setting = threading.Thread(target=strength, daemon=True)
        setting.start()
        rig.published(rt.submit_seed(rig.image, SEED))  # the next scene
        setting.join(TIMEOUT)
        assert not setting.is_alive()
        assert ctx.adopted_picks[key] == "1.5" and ctx.adopted_picks[model_picks.lora_switch_key(LTX, "plain")] == "off"
        nxt = rig.published(rt.submit_instruction("he waves"))
        assert _fused(rig, nxt.revision) == {"look": 1.5}  # plain off (the start's pick), look as set (the change)
    finally:
        rt.close()
    assert rt.faults == []


def test_a_scene_start_while_a_strength_change_selects_its_models_is_not_lost(models, tmp_path: Path) -> None:
    """The other way round: a strength change selects its models with the picks adopted then; a scene start that adopts
    the picks waiting for it meanwhile is never undone by the strength change's older selection."""
    rig = StrengthRig(tmp_path / "rig", models)
    rt = rig.start()
    key = model_picks.strength_key(LTX, "look")
    selecting, go = threading.Event(), threading.Event()
    rt._selecting = NoticedLock(go)  # noqa: SLF001
    try:
        rig.published(rt.submit_seed(rig.image, SEED))
        rt.set_model_pick(model_picks.lora_switch_key(LTX, "plain"), "off")  # waits for the next scene start
        ctx = rt.models_context
        real, armed = ctx.reselect, [True]

        def reselect(picks=None):  # noqa: ANN001, ANN202
            selection = real(picks)
            if picks is not None and armed:  # the strength change's selection, made: a scene starts now
                armed.clear()
                selecting.set()
                assert go.wait(TIMEOUT)
            return selection

        ctx.reselect = reselect
        setting = threading.Thread(target=lambda: rt.set_lora_strength(key, 1.5), daemon=True)
        setting.start()
        assert selecting.wait(TIMEOUT)
        started: list[int] = []

        def start() -> None:
            try:
                started.append(rt.submit_seed(rig.image, SEED))
            finally:
                go.set()  # started (a build without the selection lock), or it waited for the lock

        starting = threading.Thread(target=start, daemon=True)
        starting.start()
        for thread in (setting, starting):
            thread.join(TIMEOUT)
            assert not thread.is_alive()
        rig.published(started[0])
        assert ctx.adopted_picks[key] == "1.5" and ctx.adopted_picks[model_picks.lora_switch_key(LTX, "plain")] == "off"
        nxt = rig.published(rt.submit_instruction("he waves"))
        assert _fused(rig, nxt.revision) == {"look": 1.5}
    finally:
        rt.close()
    assert rt.faults == []
