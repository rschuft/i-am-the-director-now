"""Cast LoRAs per segment (post-S13 L1, L1b): an identity LoRA given to an actor is fused only into the renders whose
cast includes that actor; a loaded one given to no actor is fused into every render, as before L1 (L1b).

The Owner's decision R1 ("a LoRA enters a scene only with its cast actor") and his agreement that "the video model and
lora being segment based". Torch-free: the runtime runs with the fake director/media of the API tests, the switch-port
renderer of the I8 tests and a fake cast whose actors carry LoRAs; the per-cast bundles are synthetic ids (the real
derivation, ``resolver.with_cast``, is tested in ``test_lora_slot.py`` and below with real selections).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.domain.scene_model as scene_models
from i_am_the_director_now.domain import models_in_use as miu
from i_am_the_director_now.domain.coordinator import Coordinator, CoordinatorConfig, SubmissionRejected
from i_am_the_director_now.domain.runtime import SceneRuntime, identity_hold_options
from i_am_the_director_now.domain.types import GpuBundleRequested, IdentityLora, Phase, ReferenceImage, RenderProfile
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.worker import CAST_LORAS_ENV, REFERENCE_ADAPTER_ENV
from i_am_the_director_now.models.resolver import select_bundle, with_cast
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore

from . import test_model_overrides as tmo
from .byte_scenario import ADAPTER, HOLD_MSR, HOLD_SHEET, SHEET
from .test_api import BundleMedia
from .test_lora_slot import CONNECTOR_CONFIG, GOOD, TRANSFORMER, add_lora
from .test_references_api import RefDirector
from .test_scene_model import SwitchRenderer
from .test_scene_runtime import GPU, SEED, TIMEOUT

SHA = "ab" * 32
WREN = IdentityLora("wren-0001", "wrn person", SHA, 1.0)
ANNA = IdentityLora("anna-v1", "ohwx woman", "cd" * 32, 0.8)
# Synthetic per-cast bundle ids (base -> sorted LoRA ids -> bundle).
GPU_W, GPU_A, GPU_AW = "ltx25-distilled@0000000000a1", "ltx25-distilled@0000000000a2", "ltx25-distilled@0000000000a3"
MSR_W, MSR_A, MSR_AW = "ltx25-distilled@0000000000b1", "ltx25-distilled@0000000000b2", "ltx25-distilled@0000000000b3"
SHEET_W, SHEET_A, SHEET_AW = "ltx25-distilled@0000000000c1", "ltx25-distilled@0000000000c2", "ltx25-distilled@0000000000c3"
CAST_BUNDLES = {
    GPU: {("wren-0001",): GPU_W, ("anna-v1",): GPU_A, ("anna-v1", "wren-0001"): GPU_AW},
    HOLD_MSR: {("wren-0001",): MSR_W, ("anna-v1",): MSR_A, ("anna-v1", "wren-0001"): MSR_AW},
    HOLD_SHEET: {("wren-0001",): SHEET_W, ("anna-v1",): SHEET_A, ("anna-v1", "wren-0001"): SHEET_AW},
}


class FakeCast:
    """The cast port the runtime uses for a scene: actors with a photo and (maybe) a LoRA; names for Settings."""

    def __init__(self, root: Path, actors: dict[str, tuple[str, str | None]]) -> None:
        self.root = root / "cast"
        self.root.mkdir(parents=True)
        self.actors = actors
        self.rows = SimpleNamespace(actors=lambda: [{"actor_id": a, "name": n, "lora_id": lo}
                                                    for a, (n, lo) in self.actors.items()])  # fmt: skip
        for i, actor_id in enumerate(actors):
            Image.new("RGB", (900, 1200), (40 + 50 * i, 120, 160)).save(self.root / f"{actor_id}.png")

    def close(self) -> None:
        pass

    def scene_material(self, actor_id: str):  # noqa: ANN201
        name, lora = self.actors[actor_id]
        return SimpleNamespace(actor_id=actor_id, name=name, primary=self.root / f"{actor_id}.png", views=(),
                               lora_id=lora)  # fmt: skip


class Site:
    """One launch: a runtime with Wren (LoRA wren-0001), Anna (LoRA anna-v1) and Cleo (no LoRA) in its cast."""

    def __init__(self, root: Path, *, hold: bool = False, cast_bundles=CAST_BUNDLES,  # noqa: ANN001
                 actors=None, loras=(WREN, ANNA)) -> None:  # noqa: ANN001
        self.root = root
        self.media = BundleMedia(root / "media")
        self.image = root / "table.png"
        Image.new("RGB", (1200, 900), (120, 90, 60)).save(self.image)
        self.log: list = []
        self.renderer = SwitchRenderer(self.log)
        self.cast = FakeCast(root, actors or {"actor_wren": ("Wren", WREN.id), "actor_anna": ("Anna", ANNA.id),
                                              "actor_cleo": ("Cleo", None)})  # fmt: skip
        store = SqliteSceneStore.open(root / "state.sqlite3", MediaRoots.of(self.media, self.cast.root))
        hold_kwargs = {}
        if hold:
            hold_kwargs = {"reference_adapter": ADAPTER, "reference_sheet": SHEET,
                           "hold_bundles": {False: GPU, "msr": HOLD_MSR, "ingredients": HOLD_SHEET}}  # fmt: skip
        self.runtime = SceneRuntime(director=RefDirector(), renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store, identity_loras=tuple(loras), cast=self.cast,
                                    cast_bundles=cast_bundles, fixed_length=recipe.SEGMENT_FRAMES,
                                    **hold_kwargs)  # fmt: skip

    def published(self, revision: int):  # noqa: ANN201
        record = self.runtime.wait_for_revision(revision, TIMEOUT)
        assert record.status is Phase.PUBLISHED, record
        return record

    def request(self, revision: int):  # noqa: ANN201
        return next(r for r in self.renderer.requests if r.revision == revision)

    def bundle(self, revision: int) -> str:
        return self.request(revision).model_bundle_id

    def phases(self, revision: int) -> list:
        return [e.data.get("phase") for e in self.runtime.events_after(0)
                if e.kind == "job.progress" and e.revision == revision]  # fmt: skip


@pytest.fixture
def site(tmp_path):  # noqa: ANN001, ANN201
    s = Site(tmp_path)
    yield s
    s.runtime.close()
    assert s.runtime.faults == []


def _ref(ref_id: str, actor: str | None, lora: str | None, label: str = "X", status: str = "ok") -> ReferenceImage:
    return ReferenceImage(ref_id, refs.ROLE_SUBJECT, label, f"C:\\m\\{ref_id}.png", SHA, 10, 10, status, lora, actor)


# --- which LoRAs a render fuses (pure) ----------------------------------------------------------------------------


def test_only_a_cast_actors_loaded_lora_is_fused() -> None:
    loaded = [WREN.id, ANNA.id]
    images = (_ref("upload_0000000000000001", "actor_wren", WREN.id), _ref("upload_0000000000000002", None, ANNA.id),
              _ref("upload_0000000000000003", "actor_cleo", None), _ref("upload_0000000000000004", "actor_x", "gone"))
    # Wren (an actor with a loaded LoRA) only: a pre-R1 photo binding, an actor without a LoRA and a LoRA this launch
    # did not load fuse nothing.
    assert bindings.cast_lora_ids(images, loaded) == (WREN.id,)
    assert bindings.cast_lora_ids((), loaded) == ()
    both = (_ref("upload_0000000000000001", "actor_wren", WREN.id), _ref("upload_0000000000000002", "actor_anna", ANNA.id))
    assert bindings.cast_lora_ids(both, loaded) == ("anna-v1", "wren-0001")  # sorted: one key per cast


def test_the_cast_bundle_lookup_and_its_checks() -> None:
    assert bindings.cast_bundle(CAST_BUNDLES, GPU, ()) == GPU  # no cast LoRA: the base itself
    assert bindings.cast_bundle(CAST_BUNDLES, GPU, ("wren-0001",)) == GPU_W
    assert bindings.cast_bundle(None, GPU, ("wren-0001",)) == GPU  # a runtime without per-cast bundles
    with pytest.raises(ValueError, match="no GPU bundle is known"):
        bindings.cast_bundle(CAST_BUNDLES, "ltx25-distilled@ffffffffffff", ("wren-0001",))
    assert bindings.cast_bundles_problem(CAST_BUNDLES, GPU, [WREN.id, ANNA.id]) is None
    assert bindings.cast_bundles_problem({GPU: {("wren-0001",): GPU_W}}, GPU, [WREN.id, ANNA.id]) is not None
    assert bindings.cast_bundles_problem({}, GPU, []) is None and bindings.cast_bundles_problem(None, GPU, ["x"]) is None
    assert bindings.cast_of(CAST_BUNDLES, MSR_AW) == (HOLD_MSR, ("anna-v1", "wren-0001"))
    assert bindings.cast_of(CAST_BUNDLES, GPU) == (GPU, ()) and bindings.cast_of(None, "x@1") == ("x@1", ())


def test_the_coordinator_refuses_per_cast_bundles_that_cannot_serve_its_base() -> None:
    config = dict(gpu_bundle_id=GPU, director_id="d@1", prompt_sha256="0" * 64, profile=RenderProfile(768, 448, 24, 289),
                  identity_loras=(WREN, ANNA))  # fmt: skip
    with pytest.raises(ValueError, match="no GPU bundle is known"):
        Coordinator(CoordinatorConfig(**config, cast_bundles={GPU: {("wren-0001",): GPU_W}}))
    coordinator = Coordinator(CoordinatorConfig(**config, cast_bundles=CAST_BUNDLES))
    with pytest.raises(SubmissionRejected, match="no GPU bundle is known"):
        coordinator.handle(GpuBundleRequested("ltx25-distilled@ffffffffffff", "unknown base"))
    coordinator.handle(GpuBundleRequested(HOLD_MSR, "a known base"))  # accepted


# --- the runtime: each render on its cast's bundle -----------------------------------------------------------------


def test_a_scene_without_an_actor_lora_renders_on_the_base_and_with_one_on_its_bundle(site: Site) -> None:
    rt = site.runtime
    plain = site.published(rt.submit_seed(site.image, SEED, actors=["actor_cleo"]))  # an actor without a LoRA
    assert site.bundle(plain.revision) == GPU and plain.gpu_bundle_id == GPU
    wren = site.published(rt.submit_seed(site.image, SEED, actors=["actor_wren"]))
    assert site.bundle(wren.revision) == GPU_W and wren.gpu_bundle_id == GPU_W
    assert wren.recipe["model_switch"]["from"] == GPU and wren.recipe["model_switch"]["to"] == GPU_W
    assert site.phases(wren.revision)[:1] == [scene_models.SWITCHING_PHASE]  # the page shows the worker switching
    # The scene's model is still the default one (its base bundle): a cast never changes it.
    assert scene_models.SceneModel.from_json(rt.store.session(wren.epoch).model).bundle_id == GPU
    assert rt.snapshot().gpu_bundle_id == GPU
    again = site.published(rt.submit_instruction("waves"))  # the same cast: no reload
    assert site.bundle(again.revision) == GPU_W and "model_switch" not in again.recipe
    assert site.renderer.switches == [(GPU, GPU_W)]
    back = site.published(rt.submit_seed(site.image, SEED))  # a scene without her: no identity LoRA
    assert site.bundle(back.revision) == GPU and site.renderer.switches[-1] == (GPU_W, GPU)


def test_two_actors_each_scene_gets_only_its_casts_loras(site: Site) -> None:
    rt = site.runtime
    wren = site.published(rt.submit_seed(site.image, SEED, actors=["actor_wren"]))
    anna = site.published(rt.submit_seed(site.image, SEED, actors=["actor_anna"]))
    both = site.published(rt.submit_seed(site.image, SEED, actors=["actor_anna", "actor_wren"]))
    assert [site.bundle(r.revision) for r in (wren, anna, both)] == [GPU_W, GPU_A, GPU_AW]
    # The triggers are unchanged: each scene's prompt names only its own actors' triggers.
    prompts = {r.revision: next(q.prompt for q in site.renderer.requests if q.revision == r.revision)
               for r in (wren, anna, both)}  # fmt: skip
    assert "wrn person" in prompts[wren.revision] and "ohwx woman" not in prompts[wren.revision]
    assert "ohwx woman" in prompts[anna.revision] and "wrn person" not in prompts[anna.revision]
    assert "wrn person" in prompts[both.revision] and "ohwx woman" in prompts[both.revision]


def test_an_actor_added_or_removed_mid_scene_changes_the_loras_from_the_next_segment(site: Site) -> None:
    rt = site.runtime
    opening = site.published(rt.submit_seed(site.image, SEED))
    first = site.published(rt.submit_instruction("pours the wine"))
    assert site.bundle(opening.revision) == site.bundle(first.revision) == GPU and site.renderer.switches == []
    added = rt.add_actor_reference("actor_wren")
    assert added.lora_id == WREN.id
    with_her = site.published(rt.submit_instruction("Wren waves"))
    assert site.bundle(with_her.revision) == GPU_W and site.renderer.switches == [(GPU, GPU_W)]
    assert with_her.recipe["model_switch"]["to"] == GPU_W
    assert site.phases(with_her.revision)[:1] == [scene_models.SWITCHING_PHASE]
    # The continuation still starts from the published anchor of the segment before the switch.
    request = next(q for q in site.renderer.requests if q.revision == with_her.revision)
    assert Path(request.conditioning[0].path).parent.name == first.job_id
    assert with_her.epoch == opening.epoch  # the same scene, the same model
    steady = site.published(rt.submit_instruction("smiles"))
    assert site.bundle(steady.revision) == GPU_W and len(site.renderer.switches) == 1
    rt.remove_reference(added.ref_id)
    without = site.published(rt.submit_instruction("sits down"))
    assert site.bundle(without.revision) == GPU and site.renderer.switches[-1] == (GPU_W, GPU)


def test_a_redo_renders_with_the_cast_of_the_set_it_is_submitted_with(site: Site) -> None:
    rt = site.runtime
    site.published(rt.submit_seed(site.image, SEED, actors=["actor_wren"]))
    latest = site.published(rt.submit_instruction("waves"))
    redo = site.published(rt.submit_redo(latest.revision, "waves again"))
    assert site.bundle(redo.revision) == GPU_W


def test_the_hold_bundles_follow_the_same_rule_with_their_own_hold_lora(tmp_path: Path) -> None:
    s = Site(tmp_path, hold=True)
    rt = s.runtime
    try:
        rt.set_identity_hold(True, "msr")
        rt.wait_prepared(TIMEOUT)
        msr = s.published(rt.submit_seed(s.image, SEED, actors=["actor_wren"]))
        assert s.bundle(msr.revision) == MSR_W and msr.recipe["reference_mode"] == "msr"
        assert s.request(msr.revision).reference_adapter is not None  # the hold LoRA is the base's: still MSR
        rt.set_identity_hold(True, "ingredients")
        rt.wait_prepared(TIMEOUT)
        sheet = s.published(rt.submit_seed(s.image, SEED, actors=["actor_anna", "actor_wren"]))
        assert s.bundle(sheet.revision) == SHEET_AW and sheet.recipe["reference_mode"] == "ingredients"
        assert s.request(sheet.revision).reference_sheet is not None
        model = scene_models.SceneModel.from_json(rt.store.session(sheet.epoch).model)
        assert model.bundle_id == HOLD_SHEET and model.ingredients  # the scene's model: Ingredients' base bundle
        rt.remove_reference(next(r.ref_id for r in rt.references() if r.actor_id == "actor_anna"))
        less = s.published(rt.submit_instruction("Wren nods"))
        assert s.bundle(less.revision) == SHEET_W  # still the Ingredients scene, now with Wren's LoRA only
        assert less.recipe["reference_mode"] == "ingredients"
        rt.set_identity_hold(False)
        rt.wait_prepared(TIMEOUT)
        plain = s.published(rt.submit_seed(s.image, SEED))
        assert s.bundle(plain.revision) == GPU
    finally:
        rt.close()
    assert rt.faults == []


def test_a_restarted_scene_selects_the_bundle_of_its_cast(tmp_path: Path) -> None:
    s = Site(tmp_path)
    s.published(s.runtime.submit_seed(s.image, SEED, actors=["actor_wren"]))
    s.runtime.close()
    store = SqliteSceneStore.open(tmp_path / "state.sqlite3", MediaRoots.of(s.media, s.cast.root))
    renderer = SwitchRenderer()
    rt = SceneRuntime(director=RefDirector(), renderer=renderer, media=s.media, gpu_bundle_id=GPU, store=store,
                      identity_loras=(WREN, ANNA), cast=s.cast, cast_bundles=CAST_BUNDLES,
                      fixed_length=recipe.SEGMENT_FRAMES)  # fmt: skip
    try:
        assert renderer.selected == [GPU_W]  # a worker started before a render serves the restored scene's cast
    finally:
        rt.close()


def test_without_per_cast_bundles_every_render_uses_the_scene_bundle(tmp_path: Path) -> None:
    s = Site(tmp_path, cast_bundles=None)  # a runtime that knows none (test rigs before L1): as before
    try:
        wren = s.published(s.runtime.submit_seed(s.image, SEED, actors=["actor_wren"]))
        assert s.bundle(wren.revision) == GPU and s.renderer.switches == []
    finally:
        s.runtime.close()


# --- the selection: per-cast bundles and worker variants (real select_bundle) -----------------------------------------


@pytest.fixture
def models(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    """A clone with the LoRA tests' transformer (``test_lora_slot``'s ``site``)."""
    import i_am_the_director_now.models.lora as ml
    import i_am_the_director_now.models.overrides as ov

    monkeypatch.setitem(tmo.STRUCTURES, "transformer", TRANSFORMER)
    monkeypatch.delenv(ml.LORA_DIR_ENV, raising=False)
    monkeypatch.delenv(ov.DISABLE_ENV, raising=False)
    write = tmo.write_safetensors
    with monkeypatch.context() as m:
        m.setattr(tmo, "write_safetensors", lambda path, tensors, fill=0, metadata=None: write(
            path, tensors, fill, metadata or CONNECTOR_CONFIG))  # fmt: skip
        return tmo.Site(tmp_path / "clone")


def test_the_launch_derives_every_casts_bundle_and_the_worker_environment_that_selects_it(models) -> None:  # noqa: ANN001
    site = models
    add_lora(site, "anna")
    add_lora(site, "wren", strength=0.6)
    gpu = select_bundle(site.settings, "ltx", picks={})
    hold = identity_hold_options(site.settings, gpu, frozenset(), {})
    assert hold.hold_bundles is None  # no identity-hold LoRA: only the plain base
    assert set(hold.cast_bundles) == {gpu.bundle_id}
    expected = {key: with_cast(gpu, key).bundle_id for key in (("anna",), ("wren",), ("anna", "wren"))}
    assert hold.cast_bundles[gpu.bundle_id] == expected
    assert hold.variants[gpu.bundle_id][-1] == (CAST_LORAS_ENV, "")
    assert hold.variants[expected[("anna", "wren")]][-1] == (CAST_LORAS_ENV, "anna,wren")
    assert hold.variants[expected[("wren",)]][0] == (REFERENCE_ADAPTER_ENV, "0")
    # The worker, given that environment, selects exactly that bundle.
    assert select_bundle(site.settings, "ltx", picks={}, cast_loras=["anna", "wren"]).bundle_id == expected[("anna", "wren")]
    assert set(hold.bundles) == {gpu.bundle_id, *expected.values()}  # Settings and the render records know each one
    assert hold.runtime_kwargs()["cast_bundles"] == hold.cast_bundles


def test_a_launch_without_identity_loras_changes_nothing(models) -> None:  # noqa: ANN001
    site = models
    gpu = select_bundle(site.settings, "ltx", picks={})
    hold = identity_hold_options(site.settings, gpu, frozenset(), {})
    assert hold.variants is None and hold.cast_bundles == {} and hold.bundles == {gpu.bundle_id: gpu}


# --- what Settings and the panels say --------------------------------------------------------------------------------


def test_settings_says_an_actor_lora_is_used_by_the_segments_its_actor_is_in(models) -> None:  # noqa: ANN001
    line = miu._bundle_line(GPU, GPU_W, GPU, CAST_BUNDLES)
    assert line["pending"] is False and line["cast_loras"] == ["wren-0001"]
    assert "the LoRA wren-0001 fused for the current segment" in line["note"]
    assert "never switches models midway" not in line["note"]
    other = miu._bundle_line(GPU, MSR_W, GPU, CAST_BUNDLES)  # another model: still the scene-start switch
    assert other["pending"] is True and "never switches models midway" in other["note"]
    assert miu._bundle_line(GPU, GPU, GPU, CAST_BUNDLES)["note"] == "The GPU worker has these files loaded."

    site = models
    add_lora(site, "wren")
    add_lora(site, "anna")
    gpu = select_bundle(site.settings, "ltx", picks={})
    loaded = with_cast(gpu, ["wren"])
    ctx = miu.ModelsContext(site.settings, frozenset(), dict, lambda p: None, None, None,
                            {gpu.bundle_id: gpu, loaded.bundle_id: loaded}, gpu.bundle_id, {})  # fmt: skip
    group = miu.video_group(ctx, planned=gpu, loaded_id=loaded.bundle_id, scene_id=gpu.bundle_id,
                            bound={"wren": "Wren"}, cast_bundles={gpu.bundle_id: {("wren",): loaded.bundle_id}})
    rows = {c["id"]: c for c in group["components"]}
    wren, anna = rows["lora:wren"], rows["lora:anna"]
    assert wren["used_by"] == ["the segments Wren is in"] and miu.CAST_LORA_NOTE in wren["notes"]
    assert wren["loaded"] is True and miu.CAST_LORA_FUSED_NOW in wren["notes"]
    # Post-S13 L1b: given to no actor, it is fused into every render (not by the worker's current bundle here).
    assert anna["used_by"] == [miu.USED_BY_EVERY_RENDER] and anna["notes"][0] == miu.CAST_LORA_UNBOUND
    assert anna["loaded"] is None
    # Post-S13 L1c: a trained (person) LoRA given to no actor is used nowhere.
    tmo.write_safetensors(models.slot("lora") / "kit" / "lora.safetensors", GOOD,
                          metadata={**CONNECTOR_CONFIG, "iatdn.actor_id": "actor_00000000000000aa"})  # fmt: skip
    again = select_bundle(models.settings, "ltx")
    later = miu.video_group(ctx, planned=again, loaded_id=None, scene_id=again.bundle_id, bound={"wren": "Wren"})
    kit = next(c for c in later["components"] if c["id"] == "lora:kit")
    assert kit["used_by"] == [] and kit["notes"][0] == miu.CAST_LORA_UNBOUND_PERSON
    assert kit["state"] == "not used"  # W6: never "in use" (green) beside "not used: given to no actor"
    assert wren["state"] == anna["state"] == "in use"
    assert miu.CAST_LORA_FUSED_NOW not in anna["notes"]  # the same bytes as Wren's file: told apart by its id
    assert group["bundle"]["pending"] is False and group["bundle"]["cast_loras"] == ["wren"]


# --- L1b: a LoRA given to no actor is fused into every render ---------------------------------------------------------


def test_the_fused_set_is_every_unbound_lora_plus_the_cast_actors() -> None:
    loaded = [WREN.id, ANNA.id]
    wren = (_ref("upload_0000000000000001", "actor_wren", WREN.id),)
    has_wren = {("actor_wren", WREN.id)}
    assert bindings.fused_lora_ids((), loaded, has_wren) == (ANNA.id,)  # Anna's LoRA is given to no actor
    assert bindings.fused_lora_ids(wren, loaded, has_wren) == ("anna-v1", "wren-0001")
    both = has_wren | {("actor_anna", ANNA.id)}
    assert bindings.fused_lora_ids(wren, loaded, both) == (WREN.id,)
    assert bindings.fused_lora_ids((), loaded, both) == ()
    assert bindings.fused_lora_ids((), [], has_wren) == ()  # a LoRA that is not loaded (switched off) is never fused


def test_a_trained_lora_without_its_actor_is_fused_nowhere() -> None:
    """Post-S13 L1c: a trained (person) LoRA is never global; a cast slot brings it only while its actor has it."""
    loaded = [WREN.id, ANNA.id]
    person = [WREN.id]
    slot = (_ref("upload_0000000000000001", "actor_wren", WREN.id),)
    assert bindings.fused_lora_ids(slot, loaded, {("actor_wren", WREN.id)}, person) == ("anna-v1", "wren-0001")
    # Wren deleted (or the cast cleared, or her LoRA taken away): not even her old slot in the scene brings it.
    assert bindings.fused_lora_ids(slot, loaded, set(), person) == (ANNA.id,)
    assert bindings.fused_lora_ids((), loaded, set(), person) == (ANNA.id,)  # on disk without an actor: nowhere
    # Given to another actor: only that actor's slot brings it.
    assert bindings.fused_lora_ids(slot, loaded, {("actor_new", WREN.id)}, person) == (ANNA.id,)
    new = (_ref("upload_0000000000000002", "actor_new", WREN.id),)
    assert bindings.fused_lora_ids(new, loaded, {("actor_new", WREN.id)}, person) == ("anna-v1", "wren-0001")
    # A non-trained LoRA no actor has stays in every render (L1b).
    assert bindings.fused_lora_ids((), loaded, set(), []) == ("anna-v1", "wren-0001")


def test_a_deleted_unbound_or_rebound_trained_lora_follows_only_its_current_actor(tmp_path: Path) -> None:
    person_wren = dataclasses.replace(WREN, person=True)  # trained for Wren; Anna's is a non-trained LoRA of no actor
    s = Site(tmp_path, actors={"actor_wren": ("Wren", WREN.id), "actor_cleo": ("Cleo", None)},
             loras=(person_wren, ANNA))
    rt = s.runtime
    try:
        first = s.published(rt.submit_seed(s.image, SEED, actors=["actor_wren"]))
        assert s.bundle(first.revision) == GPU_AW
        del s.cast.actors["actor_wren"]  # Wren deleted: her LoRA is no actor's now
        after = s.published(rt.submit_instruction("smiles"))
        assert s.bundle(after.revision) == GPU_A  # her slot remains in the scene, her LoRA is fused nowhere
        empty = s.published(rt.submit_seed(s.image, SEED))
        assert s.bundle(empty.revision) == GPU_A  # never in every render either
        s.cast.actors["actor_cleo"] = ("Cleo", WREN.id)  # restored onto Cleo (the Cast gives it to her)
        assert s.bundle(s.published(rt.submit_instruction("waits")).revision) == GPU_A  # Cleo is not in the scene
        rt.add_actor_reference("actor_cleo")
        with_cleo = s.published(rt.submit_instruction("Cleo waves"))
        assert s.bundle(with_cleo.revision) == GPU_AW
        s.cast.actors["actor_cleo"] = ("Cleo", None)  # taken away: nowhere again
        assert s.bundle(s.published(rt.submit_instruction("Cleo sits")).revision) == GPU_A
    finally:
        rt.close()
    assert rt.faults == []


def test_a_trained_lora_is_told_by_its_folder_header_or_sidecar(tmp_path: Path) -> None:
    from i_am_the_director_now.models.lora import person_lora

    def lora(folder: str, lora_id: str, metadata: dict | None = None, sidecar: bool = False) -> SimpleNamespace:
        path = tmo.write_safetensors(tmp_path / folder / lora_id / f"{lora_id}.safetensors", {"x": ("BF16", [2, 2])},
                                     metadata=metadata)  # fmt: skip
        if sidecar:
            (path.parent / "actor.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(id=lora_id, path=path, ref=f"{folder}/{lora_id}/{lora_id}.safetensors")

    assert person_lora(lora("overrides/video/ltx-2.5/trained", "wren-0001"))
    assert person_lora(lora("lora", "copied", {"iatdn.actor_id": "actor_0123456789abcdef"}))
    assert person_lora(lora("lora", "restored", sidecar=True))
    assert not person_lora(lora("lora", "style"))
    assert not person_lora(SimpleNamespace(id="x", ref="lora/x/x.safetensors"))


def test_an_unbound_lora_is_fused_everywhere_and_follows_its_actor_once_given_one(tmp_path: Path) -> None:
    """Anna's LoRA (anna-v1) is loaded and given to no actor: every render fuses it (as before L1); Wren's only hers.
    Giving anna-v1 to Cleo moves it to Cleo's segments; taking it away moves it back to every render."""
    s = Site(tmp_path, actors={"actor_wren": ("Wren", WREN.id), "actor_cleo": ("Cleo", None)})
    rt = s.runtime
    try:
        plain = s.published(rt.submit_seed(s.image, SEED))
        assert s.bundle(plain.revision) == GPU_A  # no actor in the scene, the unbound LoRA still fused
        assert "ohwx woman" not in s.request(plain.revision).prompt  # no trigger: nothing is bound to a person
        wren = s.published(rt.submit_seed(s.image, SEED, actors=["actor_wren"]))
        assert s.bundle(wren.revision) == GPU_AW  # hers on top of the unbound one
        s.cast.actors["actor_cleo"] = ("Cleo", ANNA.id)  # the Cast gives anna-v1 to Cleo
        without_cleo = s.published(rt.submit_instruction("Wren waves"))
        assert s.bundle(without_cleo.revision) == GPU_W  # now only in Cleo's segments: Wren's scene drops it
        rt.add_actor_reference("actor_cleo")
        with_cleo = s.published(rt.submit_instruction("Cleo sits down"))
        assert s.bundle(with_cleo.revision) == GPU_AW
        s.cast.actors["actor_cleo"] = ("Cleo", None)  # taken away again: back to every render
        third = s.published(rt.submit_seed(s.image, SEED))
        assert s.bundle(third.revision) == GPU_A
        assert s.renderer.switches == [(GPU_A, GPU_AW), (GPU_AW, GPU_W), (GPU_W, GPU_AW), (GPU_AW, GPU_A)]
    finally:
        rt.close()
    assert rt.faults == []


def test_a_launch_selects_the_unbound_loras_for_a_worker_it_starts(tmp_path: Path) -> None:
    s = Site(tmp_path, actors={"actor_wren": ("Wren", WREN.id)})
    s.runtime.close()
    store = SqliteSceneStore.open(tmp_path / "state.sqlite3", MediaRoots.of(s.media, s.cast.root))
    renderer = SwitchRenderer()
    rt = SceneRuntime(director=RefDirector(), renderer=renderer, media=s.media, gpu_bundle_id=GPU, store=store,
                      identity_loras=(WREN, ANNA), cast=s.cast, cast_bundles=CAST_BUNDLES,
                      fixed_length=recipe.SEGMENT_FRAMES)  # fmt: skip
    try:
        assert renderer.selected == [GPU_A]  # no scene: the LoRA given to no actor, which every render carries
    finally:
        rt.close()


def test_a_switched_off_lora_is_never_fused_a_switched_on_unbound_one_always(models, tmp_path: Path) -> None:  # noqa: ANN001
    """Real selections: an override LoRA folder is on by default (loaded, given to no actor: every render fuses it);
    switched off in Settings it does not load, and no render fuses it."""
    from i_am_the_director_now.domain.runtime import identity_loras_of
    from i_am_the_director_now.models import picks as model_picks

    add_lora(models, "look")
    off_key = model_picks.lora_switch_key("ltx-2.5", "look")
    renders = {}
    for name, picks in (("on", {}), ("off", {off_key: "off"})):
        gpu = select_bundle(models.settings, "ltx", picks=picks)
        hold = identity_hold_options(models.settings, gpu, frozenset(), picks)
        root = tmp_path / name
        root.mkdir()
        media = BundleMedia(root / "media")
        image = root / "table.png"
        Image.new("RGB", (1200, 900), (120, 90, 60)).save(image)
        renderer = SwitchRenderer()
        rt = SceneRuntime(director=RefDirector(), renderer=renderer, media=media, gpu_bundle_id=gpu.bundle_id,
                          identity_loras=identity_loras_of(gpu), fixed_length=recipe.SEGMENT_FRAMES,
                          **hold.runtime_kwargs())  # fmt: skip
        try:
            record = rt.wait_for_revision(rt.submit_seed(image, SEED), TIMEOUT)
            assert record.status is Phase.PUBLISHED, record
            renders[name] = (gpu, renderer.requests[-1].model_bundle_id)
        finally:
            rt.close()
    on_gpu, on_bundle = renders["on"]
    off_gpu, off_bundle = renders["off"]
    assert [x.id for x in on_gpu.cast_loras] == ["look"] and off_gpu.cast_loras == ()
    assert on_bundle == with_cast(on_gpu, ["look"]).bundle_id != on_gpu.bundle_id
    assert off_bundle == off_gpu.bundle_id == on_gpu.bundle_id  # the base: nothing fused


def test_the_lora_texts_no_longer_say_every_render() -> None:
    note = refs.LORA_EFFECT_NOTE
    assert "every render" not in note and "only in the segments that actor is in" in note
    assert "before the next segment" in note


def test_the_worker_gets_exactly_its_variants_cast_and_never_an_inherited_one(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """The GPU client starts a worker for a cast's bundle with that variant's identity LoRAs in its environment; an
    ``IATDN_GPU_WORKER_CAST_LORAS`` inherited from the app's environment never reaches a worker (the prefix is dropped)."""
    import io
    import subprocess

    from i_am_the_director_now import childproc
    from i_am_the_director_now.inference import protocol
    from i_am_the_director_now.inference.client import GpuWorkerClient, WorkerConfig
    from i_am_the_director_now.inference.protocol import Ready

    spawned: list[dict] = []

    class FakePopen:
        def __init__(self, args, **kwargs) -> None:  # noqa: ANN001, ANN003
            bundle = args[args.index("--bundle-id") + 1]
            spawned.append({"bundle": bundle, "cast": kwargs["env"].get(CAST_LORAS_ENV)})
            ready = Ready(worker_pid=777, generation=len(spawned), model_bundle_id=bundle, recipe_id="r", fake=True,
                          device=None, load_ms=1.0, load_count=1, cuda_init_count=0)  # fmt: skip
            self.pid, self.code = 4242, None
            self.stdin, self.stdout, self.stderr = io.BytesIO(), io.BytesIO(protocol.encode(ready)), io.BytesIO()

        def poll(self):  # noqa: ANN201
            return self.code

        def wait(self, timeout=None):  # noqa: ANN001, ANN201
            self.code = 0
            return 0

    class FakeJob:
        def assign(self, pid: int) -> None: ...

        def terminate(self) -> None: ...

        def close(self) -> None: ...

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(childproc, "_Job", FakeJob)
    monkeypatch.setenv(CAST_LORAS_ENV, "someone-else")
    variants = {GPU: ((REFERENCE_ADAPTER_ENV, "0"), (CAST_LORAS_ENV, "")),
                GPU_W: ((REFERENCE_ADAPTER_ENV, "0"), (CAST_LORAS_ENV, "wren-0001"))}  # fmt: skip
    client = GpuWorkerClient(WorkerConfig(allow_roots=(tmp_path,), cwd=tmp_path, ready_timeout_s=5),
                             bundle_probe=lambda: GPU, variants=variants)  # fmt: skip
    try:
        client.start()
        client.switch_to(GPU_W)
        client.switch_to(GPU)
    finally:
        client.stop()
    assert spawned == [{"bundle": GPU, "cast": ""}, {"bundle": GPU_W, "cast": "wren-0001"}, {"bundle": GPU, "cast": ""}]
