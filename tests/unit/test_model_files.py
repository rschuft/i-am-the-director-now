"""W85 (Q51): one meaning of "other model files" for History and for the continue confirmation.

The page treats a scene's model files as its base model files plus its LoRA files (History's "Rendered with other
model files than the scene's opening", Settings > Models). Both notes now compare exactly that, from one definition
(``scene_model.model_files``): the base model files and the set of LoRA files the selection loads (its own video LoRAs
and the actors' LoRAs it can fuse), each by its content. A strength is not a file and is not a difference, and which
actor's LoRA a segment fuses (its cast) is not a change of the model files either.

Before: History compared a segment's bundle id with the scene's base bundle id, so every segment rendered with an
actor's LoRA fused read "other model files" though nothing changed (confirmed below with real selections); the
continue note compared base bundle ids, so it fired for a strength alone and missed an actor LoRA switched off. The
selections are real (``select_bundle`` over the tiny synthetic transformer of ``test_lora_slot``), as in
``test_lora_strength``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from i_am_the_director_now.models import picks as model_picks

from .test_api import BASE
from .test_lora_slot import add_lora
from .test_lora_strength import LTX, StrengthRig, models  # noqa: F401 - a fixture
from .test_scene_runtime import SEED

GLOW = 'base_model = "LTX-2.5 distilled"\n'  # no kind declared: a plain video LoRA (W23), in the base bundle's id
OTHER = "opened with other model files than the ones chosen now"


@pytest.fixture
def glow(models):  # noqa: ANN001, ANN201, F811
    """The strength rig's site (actor LoRAs ``look`` and ``plain``, given to no actor: fused into every render) with a
    plain video LoRA ``glow``."""
    add_lora(models, "glow", manifest=GLOW)
    return models


def _client(rig: StrengthRig) -> TestClient:
    return TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE)


def _history(client: TestClient) -> dict[int, dict]:
    return {r["revision"]: r for r in client.get("/api/history").json()["revisions"]}


def test_a_segment_with_an_actor_lora_fused_and_nothing_changed_has_the_openings_model_files(glow, tmp_path: Path) -> None:
    rig = StrengthRig(tmp_path / "rig", glow)
    with _client(rig) as client:
        assert client.get("/").status_code == 200
        rt = rig.runtime
        opening = rig.published(rt.submit_seed(rig.image, SEED))
        segment = rig.published(rt.submit_instruction("he waves"))
        views = _history(client)
        seen = views[segment.revision]
        # The false note confirmed: nothing changed, but the segment rendered on a bundle with the actor LoRAs fused
        # (a per-cast bundle), while the scene's record names its base bundle; History compared those two ids.
        assert rig.request(segment.revision).model_bundle_id == seen["gpu_bundle_id"] != seen["scene_model"]["bundle_id"]
        assert seen["gpu_bundle_id"] in rig.launch.options.cast_bundles[seen["scene_model"]["bundle_id"]].values()
        # One definition: the same model files as the scene's opening.
        assert seen["model_files"] and seen["model_files"] == views[opening.revision]["model_files"]
        assert seen["scene_model"]["files"] == seen["model_files"]
    assert rig.runtime.faults == []


def test_a_strength_changed_inside_a_scene_is_no_other_model_file(glow, tmp_path: Path) -> None:
    rig = StrengthRig(tmp_path / "rig", glow)
    with _client(rig) as client:
        assert client.get("/").status_code == 200
        rt = rig.runtime
        opening = rig.published(rt.submit_seed(rig.image, SEED))
        before = rig.published(rt.submit_instruction("he waves"))
        rt.set_lora_strength(model_picks.strength_key(LTX, "glow"), 0.5)  # from the next segment
        after = rig.published(rt.submit_instruction("he nods"))
        assert rig.request(after.revision).model_bundle_id != rig.request(before.revision).model_bundle_id
        views = _history(client)
        assert views[after.revision]["model_files"] == views[before.revision]["model_files"]
        assert views[after.revision]["model_files"] == views[opening.revision]["scene_model"]["files"]
    assert rig.runtime.faults == []


def test_the_continue_confirmation_says_nothing_of_a_strength_changed_since_the_scene_opened(glow, tmp_path: Path) -> None:
    rig = StrengthRig(tmp_path / "rig", glow)
    rt = rig.start()
    try:
        one = rig.published(rt.submit_seed(rig.image, SEED))
        rig.published(rt.submit_seed(rig.image, SEED))
        rt.set_lora_strength(model_picks.strength_key(LTX, "glow"), 0.5)
        assert rt._plain_bundle != rt.store.session(one.epoch).model["bundle_id"]  # noqa: SLF001 - its id changed
        assert not [n for n in rt.continue_view(one.epoch)["notes"] if OTHER in n]
    finally:
        rt.close()
    assert rt.faults == []


def test_the_continue_confirmation_names_an_actor_lora_switched_off_since_the_scene_opened(glow, tmp_path: Path) -> None:
    """The LoRA file set changed and the base bundle id did not (an actor's LoRA is not in it): the note says so, and the
    segments made after the continue read "other model files" in History."""
    rig = StrengthRig(tmp_path / "rig", glow)
    with _client(rig) as client:
        assert client.get("/").status_code == 200
        rt = rig.runtime
        one = rig.published(rt.submit_seed(rig.image, SEED))
        rig.published(rt.submit_seed(rig.image, SEED))
        rt.set_model_pick(model_picks.lora_switch_key(LTX, "plain"), "off")  # pending: the next scene start or continue
        planned = rt.models_context.planned
        assert planned is not None and planned.bundle_id == rt.store.session(one.epoch).model["bundle_id"]
        assert rt.continue_view(one.epoch)["notes"] == [
            f"Scene {one.epoch} {OTHER}: its new segments use the ones chosen now (History notes it)."]
        rt.continue_scene(one.epoch)
        made = rig.published(rt.submit_instruction("he waves"))
        views = _history(client)
        assert views[made.revision]["model_files"] != views[made.revision]["scene_model"]["files"]
        assert views[made.revision]["scene_model"]["files"] == views[one.revision]["model_files"]
    assert rig.runtime.faults == []
