"""Identity LoRA binding (post-S13 I6): the rules, the trigger insertion and the fake-renderer contracts.

The pure part pins what is guaranteed (``domain/lora_bindings.py``): the trigger after every whole-word,
case-sensitive occurrence of the bound subject's label, else before the prompt; nothing in direct mode.
The API part runs the real runtime, coordinator, store and API with the fake director and renderer of
``test_api.py`` / ``test_references_api.py`` and reads the requests the GPU worker would get: bind, unbind
and rebind across segments, one LoRA per subject and one subject per LoRA, the per-revision record, the
trigger verbatim in the director-mode prompt and absent in direct mode, a LoRA no longer loaded after a
restart, and a schema-8 database migrated with a backup.

R1 (the Owner's decision of 2026-11-25): a LoRA comes into a scene only with its cast actor. A new binding on a
reference photo is refused (over the API too); unbinding stays allowed; a photo's binding an earlier build made
(:func:`_legacy_bind` puts one in place the way that build did) keeps applying exactly as before.
"""

import dataclasses
import json
import logging
import sqlite3
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.lora_bindings import bound_slots, insert_triggers
from i_am_the_director_now.domain.runtime import SceneRuntime, identity_loras_of
from i_am_the_director_now.domain.types import IdentityLora, ReferenceImage
from i_am_the_director_now.inference.protocol import encode
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.prompts import PromptCatalog

from .schema_undo import UNDO_V23, UNDO_V22, UNDO_V21, UNDO_V20, UNDO_V19, UNDO_V18, UNDO_V10, UNDO_V11, UNDO_V12, UNDO_V13, UNDO_V14, UNDO_V15, UNDO_V16, UNDO_V17
from .test_api import BASE, GPU, REPO, SEED, TIMEOUT, Rig
from .test_references_api import RefDirector, _add, _direct, _seed_refs

SHA = "a" * 64
ANNA = IdentityLora("anna-v1", "ohwx woman", "1" * 64, 0.8)
BEN = IdentityLora("ben-v2", "sks man", "2" * 64, 1.0)
PLAIN = IdentityLora("plain", None, "3" * 64, 0.5)  # no trigger: a binding only labels the subject


def _ref(n: int, label: str, role: str = "subject", lora: str | None = None, status: str = "ok",
         actor: str | None = None) -> ReferenceImage:  # fmt: skip
    return ReferenceImage(f"upload_{n:016x}", role, label, f"C:/m/uploads/upload_{n:016x}.png", f"{n:x}" * 64,
                          64, 64, status, lora, actor)  # fmt: skip


def _actor(n: int) -> str:
    return f"actor_{n:016x}"


# --- the prompt (pure) ------------------------------------------------------------------------------


def _slots(*pairs) -> list[dict]:
    return [{"ref_id": f"r{i}", "label": label, "lora": f"l{i}", "trigger": trigger}
            for i, (label, trigger) in enumerate(pairs)]  # fmt: skip


def test_the_trigger_follows_every_whole_word_occurrence_of_the_label() -> None:
    appearance = "Anna: a woman with dark hair; Ben: a bald man with a white beard."
    prompt = f"{appearance} Anna waves to Ben, and Ben laughs. Annabel and BEN are not names here."
    out, report = insert_triggers(prompt, appearance, _slots(("Anna", "ohwx woman"), ("Ben", "sks man")))
    assert out == ("Anna (ohwx woman): a woman with dark hair; Ben (sks man): a bald man with a white beard. "
                   "Anna (ohwx woman) waves to Ben (sks man), and Ben (sks man) laughs. Annabel and BEN are not "
                   "names here.")  # fmt: skip
    assert [(i["description"], i["action"], i["already"], i["prefix"]) for i in report["inserted"]] == [
        (1, 1, 0, False), (1, 2, 0, False)]  # fmt: skip
    assert report["mode"] == "director" and report["prompt_sha256"] != report["director_prompt_sha256"]


def test_a_longer_label_wins_and_inserted_text_is_never_matched_again() -> None:
    prompt = "Anna Lee: tall; Anna: short. Anna Lee hugs Anna."
    out, _ = insert_triggers(prompt, "Anna Lee: tall; Anna: short.", _slots(("Anna", "Anna x"), ("Anna Lee", "ohwx")))
    assert out == "Anna Lee (ohwx): tall; Anna (Anna x): short. Anna Lee (ohwx) hugs Anna (Anna x)."


def test_a_trigger_already_there_is_not_doubled_and_a_subject_named_nowhere_gets_a_prefix() -> None:
    prompt = "A woman and a man at a table. Anna (ohwx woman) smiles."
    out, report = insert_triggers(prompt, "A woman and a man at a table.",
                                  _slots(("Anna", "ohwx woman"), ("Ben", "sks man")))  # fmt: skip
    assert out == "Ben (sks man). A woman and a man at a table. Anna (ohwx woman) smiles."
    assert [(i["description"], i["action"], i["already"], i["prefix"]) for i in report["inserted"]] == [
        (0, 0, 1, False), (0, 0, 0, True)]  # fmt: skip


def test_no_trigger_or_too_long_a_result_leaves_the_prompt_unchanged() -> None:
    prompt = "Anna: a woman. Anna smiles."
    out, report = insert_triggers(prompt, "Anna: a woman.", _slots(("Anna", None)))
    assert out == prompt and report["inserted"] == [] and report["prompt_sha256"] == report["director_prompt_sha256"]
    long = "Anna " * 790
    out, report = insert_triggers(long, None, _slots(("Anna", "ohwx woman")))
    assert out == long and "exceed" in report["not_inserted"]


def test_usable_triggers() -> None:
    assert refs.usable_trigger("  ohwx woman ") == ("ohwx woman", None)
    for bad in (None, "  ", "x" * 81, "a\nb", "a<b>"):
        trigger, note = refs.usable_trigger(bad)
        assert trigger is None and "only labels the subject" in note


# --- the set's rules (pure) --------------------------------------------------------------------------


def test_one_lora_per_subject_one_subject_per_lora_never_a_background() -> None:
    # Since R1 a new binding is made on a cast actor's slot (the actor's LoRA); the set's rules are unchanged.
    anna, ben = _ref(1, "Anna", actor=_actor(1)), _ref(2, "Ben", actor=_actor(2))
    room = _ref(3, "Room", "background")
    loaded = ["anna-v1", "ben-v2"]
    bound = refs.bound((anna, ben, room), anna.ref_id, "anna-v1", loaded)
    assert [r.lora_id for r in bound] == ["anna-v1", None, None]
    rebound = refs.bound(bound, anna.ref_id, "ben-v2", loaded)  # one field: binding again replaces it
    assert [r.lora_id for r in rebound] == ["ben-v2", None, None]
    with pytest.raises(refs.ReferenceRejected, match="already bound to 'Anna'"):
        refs.bound(rebound, ben.ref_id, "ben-v2", loaded)
    with pytest.raises(refs.ReferenceRejected, match="only with its cast actor"):
        refs.bound(bound, room.ref_id, "ben-v2", loaded)  # a background is never an actor's slot
    with pytest.raises(refs.ReferenceRejected, match="only a subject"):
        refs.bound((dataclasses.replace(room, actor_id=_actor(3)),), room.ref_id, "ben-v2", loaded)
    with pytest.raises(refs.ReferenceRejected, match="not loaded in this launch"):
        refs.bound(bound, ben.ref_id, "carla", loaded)
    with pytest.raises(refs.ReferenceRejected, match="cannot be bound"):
        refs.relabelled(bound[:2], anna.ref_id, role="background")
    with pytest.raises(refs.ReferenceRejected, match="already bound"):
        refs.check_set((_ref(1, "Anna", lora="x"), _ref(2, "Ben", lora="x")))
    # Replacing the image keeps the slot's binding; an unloaded binding can be kept or removed.
    new = _ref(9, "ignored")
    assert refs.replaced(bound, anna.ref_id, new)[0].lora_id == "anna-v1"
    stale = (_ref(1, "Anna", lora="gone"), ben)
    assert refs.bound(stale, stale[0].ref_id, "gone", loaded)[0].lora_id == "gone"
    assert refs.bound(stale, stale[0].ref_id, None, loaded)[0].lora_id is None


def test_a_new_binding_only_on_a_cast_actor_and_unbinding_anywhere() -> None:
    """R1 (the Owner's decision of 2026-11-25): a LoRA comes into a scene only with its cast actor."""
    loaded = ["anna-v1", "ben-v2"]
    photo, wren = _ref(1, "Anna"), _ref(2, "Wren", actor=_actor(2))
    with pytest.raises(refs.ReferenceRejected) as refused:
        refs.bound((photo, wren), photo.ref_id, "anna-v1", loaded)
    assert str(refused.value) == refs.LORA_FROM_CAST_ONLY == (
        "a LoRA comes into a scene only with its cast actor: add the actor from the cast instead of binding a LoRA to "
        "a reference photo (an existing binding can still be removed)")  # fmt: skip
    assert [r.lora_id for r in refs.bound((photo, wren), wren.ref_id, "anna-v1", loaded)] == [None, "anna-v1"]

    # A photo's binding from an earlier build (every photo of the person carries it): kept as it is, never moved to
    # another LoRA, and removable (from all of the person's photos).
    legacy = (_ref(1, "Anna", lora="anna-v1"), _ref(3, "Anna", lora="anna-v1"), wren)
    assert refs.check_set(legacy) == legacy
    assert refs.bound(legacy, legacy[1].ref_id, "anna-v1", loaded) == legacy
    with pytest.raises(refs.ReferenceRejected, match="only with its cast actor"):
        refs.bound(legacy, legacy[0].ref_id, "ben-v2", loaded)
    assert [r.lora_id for r in refs.bound(legacy, legacy[0].ref_id, None, loaded)] == [None, None, None]

    # A photo named like the actor is one more photo of that person: it carries the actor's LoRA.
    pair = refs.labelled((dataclasses.replace(wren, lora_id="anna-v1"), _ref(4, "wren")))
    assert [(r.label, r.lora_id) for r in pair] == [("Wren", "anna-v1"), ("Wren", "anna-v1")]
    assert refs.check_set(pair) == pair


def test_the_record_keeps_each_binding_and_marks_a_binding_change() -> None:
    loras = {ANNA.id: ANNA, PLAIN.id: PLAIN}
    plain = (_ref(1, "Anna"), _ref(2, "Ben"))
    before = refs.record_for(plain, "C:/m/uploads/upload_0.png", SHA, None, loras=loras)
    assert "lora_bindings_sha256" not in before and all("lora" not in s for s in before["slots"])
    assert before == refs.record_for(plain, "C:/m/uploads/upload_0.png", SHA, None)  # as before I6

    bound = (_ref(1, "Anna", lora="anna-v1"), _ref(2, "Ben", lora="plain"), _ref(3, "Carla", lora="gone"),
             _ref(4, "Dora", lora="ben-v2", status="missing"))  # fmt: skip
    record = refs.record_for(bound, "x", SHA, before["set_sha256"], loras=loras)
    by_label = {s["label"]: s.get("lora") for s in record["slots"]}
    assert by_label["Anna"] == {"id": "anna-v1", "trigger": "ohwx woman", "sha256": ANNA.sha256, "status": "bound"}
    assert by_label["Ben"]["status"] == "bound" and by_label["Ben"]["trigger"] is None and "labels" in by_label["Ben"]["note"]
    assert by_label["Carla"]["status"] == "unavailable" and "not loaded in this launch" in by_label["Carla"]["reason"]
    assert record["unavailable"][0]["label"] == "Dora" and record["unavailable"][0]["lora_id"] == "ben-v2"
    assert record["change"] == "user_supplied"
    assert [s["label"] for s in bound_slots(record)] == ["Anna", "Ben"]

    # Same images, only a binding changed: still a user-supplied change; the same bindings again: none.
    same_set = refs.record_for(plain, "x", SHA, before["set_sha256"], previous_bindings=None, loras=loras)
    assert same_set["change"] is None
    rebound = (_ref(1, "Anna", lora="plain"), _ref(2, "Ben"))
    changed = refs.record_for(rebound, "x", SHA, before["set_sha256"], previous_bindings=None, loras=loras)
    assert changed["change"] == "user_supplied"
    again = refs.record_for(rebound, "x", SHA, before["set_sha256"], previous_bindings=changed["lora_bindings_sha256"],
                            loras=loras)  # fmt: skip
    assert again["change"] is None


def test_the_launch_lists_only_its_identity_loras() -> None:
    @dataclasses.dataclass
    class Lora:
        id: str
        kind: str
        trigger: str | None
        sha256: str
        strength: float

    # Post-S13 L1: the identity LoRAs a selection loaded are its cast_loras (fused per segment cast, never in loras).
    bundle = type("Bundle", (), {"loras": (Lora("licon-msr-v2", "reference-adapter", None, SHA, 1.0),),
                                 "cast_loras": (Lora("anna-v1", "identity", "ohwx woman", SHA, 0.8),
                                                Lora("zero", "identity", None, SHA, 0.0))})()  # fmt: skip
    assert identity_loras_of(bundle) == (IdentityLora("anna-v1", "ohwx woman", SHA, 0.8), IdentityLora("zero", None, SHA, 0.0))
    assert identity_loras_of(object()) == ()


# --- the fake-renderer contracts (the requests the GPU worker gets) ------------------------------------


class LoraRig(Rig):
    """The references rig with identity LoRAs "loaded" at launch (``loras``)."""

    def __init__(self, root: Path, loras=(ANNA, BEN, PLAIN)) -> None:
        super().__init__(root)
        self.director = RefDirector()
        self.loras = tuple(loras)

    def factory(self, settings):
        store = SqliteSceneStore.open(settings.state_db_file, MediaRoots.of(self.media)) if self.persistent else None
        prompts = PromptCatalog.open(settings.config_dir, REPO / "config" / "director.system.default.md")
        self.runtime = SceneRuntime(director=self.director, renderer=self.renderer, media=self.media, gpu_bundle_id=GPU,
                                    store=store, prompts=prompts, identity_loras=self.loras)  # fmt: skip
        return self.runtime


@pytest.fixture
def rig(tmp_path):
    return LoraRig(tmp_path)


@pytest.fixture
def client(rig):
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        yield c
    assert rig.runtime is not None and rig.runtime.closed and rig.runtime.faults == []


def _bind(client, ref_id: str, lora: str | None):
    return client.put(f"/api/references/{ref_id}/lora", json={"lora": lora})


def _legacy_bind(rig, ref_id: str, lora: str | None) -> None:
    """Bind a reference photo (and the rest of its person) the way a build before R1 did through the panel.

    Since R1 the API refuses a new binding on a photo (a LoRA comes with its cast actor), but a scene saved with one
    keeps it: this puts such a binding in place through the runtime's own reference writer (so the coordinator, the
    store and every later revision see it exactly as that build left it).
    """
    def bind(now):
        person = refs.person_key(next(r for r in now if r.ref_id == ref_id).label)
        return refs.check_set([dataclasses.replace(r, lora_id=lora)
                               if r.role == refs.ROLE_SUBJECT and refs.person_key(r.label) == person else r
                               for r in now])  # fmt: skip

    rig.runtime._change_references("lora", bind)


def _ids(client) -> dict[str, str]:
    return {s["label"]: s["ref_id"] for s in client.get("/api/references").json()["slots"]}


def _scene(client, rig) -> dict[str, str]:
    response = _seed_refs(client, [("Anna", "subject"), ("Ben", "subject"), ("Room", "background")])
    assert response.status_code == 202, response.text
    rig.wait_published(response.json()["revision"])
    return _ids(client)


def test_a_legacy_binding_applies_rebinds_and_unbinds_across_segments(client, rig, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    ids = _scene(client, rig)
    view = client.get("/api/references").json()
    assert [(x["id"], x["trigger"]) for x in view["loras"]] == [("anna-v1", "ohwx woman"), ("ben-v2", "sks man"),
                                                                ("plain", None)]  # fmt: skip
    assert view["lora_note"] == refs.LORA_EFFECT_NOTE and all(s["lora"] is None for s in view["slots"])
    assert "(ohwx woman)" not in rig.renderer.requests[0].prompt  # the opening: nothing bound

    refused = _bind(client, ids["Anna"], "anna-v1")  # R1: a photo takes no new LoRA
    assert refused.status_code == 409 and refused.json()["detail"] == refs.LORA_FROM_CAST_ONLY
    _legacy_bind(rig, ids["Anna"], "anna-v1")  # a scene saved with an earlier build's binding
    assert client.get("/api/references").json()["slots"][0]["lora"] == {"id": "anna-v1", "trigger": "ohwx woman",
                                                                         "sha256": ANNA.sha256, "status": "bound"}  # fmt: skip
    one = _direct(rig, client, "Anna waves to Ben")
    prompt = rig.renderer.requests[-1].prompt
    # Verbatim in the labelled description and where the director's prompt names her; Ben is unbound.
    assert prompt.startswith("Anna (ohwx woman): a person; Ben: a person; Room: a person.")
    assert "Test prompt for: Anna (ohwx woman) waves to Ben." in prompt and prompt.count("ohwx woman") == 2
    assert json.loads(encode(rig.renderer.requests[-1]))["prompt"] == prompt  # the bytes the worker reads
    assert one.resolved_prompt == prompt and one.references["change"] == "user_supplied"
    assert one.references["triggers"]["inserted"] == [{"ref_id": ids["Anna"], "lora": "anna-v1",
                                                       "trigger": "ohwx woman", "description": 1, "action": 1,
                                                       "already": 0, "prefix": False}]  # fmt: skip
    assert one.references["triggers"]["director_prompt_sha256"] != one.references["triggers"]["prompt_sha256"]
    # The director never sees a trigger (its scene description is the plain one).
    assert all("ohwx" not in str(kw) for _, kw in rig.director.kwargs)

    same = _direct(rig, client, "Anna sits down")  # every segment of the scene keeps it
    assert rig.renderer.requests[-1].prompt.startswith("Anna (ohwx woman):") and same.references["change"] is None

    # Rebound (as an earlier build could): Anna to the other LoRA (one per subject: it replaces the old), Ben to hers.
    _legacy_bind(rig, ids["Anna"], "ben-v2")
    _legacy_bind(rig, ids["Ben"], "anna-v1")
    two = _direct(rig, client, "Ben nods")
    prompt = rig.renderer.requests[-1].prompt
    assert prompt.startswith("Anna (sks man): a person; Ben (ohwx woman): a person; Room: a person.") and "Ben (ohwx woman) nods" in prompt
    assert [s["lora"]["id"] for s in two.references["slots"][:2]] == ["ben-v2", "anna-v1"]
    assert two.references["change"] == "user_supplied"

    # Unbind both: the next prompt is the director's own again.
    assert _bind(client, ids["Anna"], None).status_code == 200 and _bind(client, ids["Ben"], None).status_code == 200
    three = _direct(rig, client, "they leave")
    assert rig.renderer.requests[-1].prompt == ("Anna: a person; Ben: a person; Room: a person. Test prompt for: they leave. "
                                                "The camera holds a static frame.")
    assert "triggers" not in three.references and "lora_bindings_sha256" not in three.references
    assert three.references["change"] == "user_supplied" and all("lora" not in s for s in three.references["slots"])
    # Logs carry ids and hashes only: neither a label nor a trigger reaches a log line.
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "ohwx" not in text and "sks man" not in text and "Anna" not in text


def test_a_binding_change_applies_from_the_next_segment(client, rig) -> None:
    ids = _scene(client, rig)
    _legacy_bind(rig, ids["Anna"], "anna-v1")
    rig.renderer.gates["continuation"] = gate = threading.Event()
    try:
        first = client.post("/api/scene", json={"instruction": "Anna smiles"}).json()["revision"]
        rig.runtime.wait_until(lambda s: s.active is not None and s.active.revision == first, TIMEOUT)
        second = client.post("/api/scene", json={"instruction": "Anna laughs"}).json()["revision"]
        assert _bind(client, ids["Anna"], None).status_code == 200  # unbound after the second was submitted
        third_text = "Anna stands up"
    finally:
        gate.set()
    rig.wait_published(first), rig.wait_published(second)
    assert ["ohwx" in r.prompt for r in rig.renderer.requests] == [False, True, True]  # opening, first, second
    third = _direct(rig, client, third_text)
    assert "ohwx" not in rig.renderer.requests[-1].prompt and "Anna stands up" in rig.renderer.requests[-1].prompt
    assert "lora" not in third.references["slots"][0] and third.references["change"] == "user_supplied"


def test_a_reference_photo_takes_no_new_lora_over_the_api(client, rig) -> None:
    """R1: every new binding on a photo is refused with the reason (a LoRA comes with its cast actor)."""
    ids = _scene(client, rig)
    for ref, lora in (("Anna", "anna-v1"), ("Ben", "plain"), ("Room", "ben-v2"), ("Ben", "carla")):
        refused = _bind(client, ids[ref], lora)
        assert refused.status_code == 409 and refused.json()["detail"] == refs.LORA_FROM_CAST_ONLY, (ref, lora)
    assert all(s["lora"] is None for s in client.get("/api/references").json()["slots"])
    assert client.put(f"/api/references/{ids['Ben']}/lora", json={"lora": ["a", "b"]}).status_code == 422
    assert client.put("/api/references/upload_0000000000000000/lora", json={"lora": "ben-v2"}).status_code == 404
    assert _bind(client, ids["Ben"], None).status_code == 200  # unbinding is always allowed (nothing to unbind)

    # A scene with an earlier build's binding: it stays as it is (the same id again is no change), never moves to
    # another LoRA, and blocks the role change until it is removed.
    _legacy_bind(rig, ids["Anna"], "anna-v1")
    assert _bind(client, ids["Anna"], "anna-v1").status_code == 200
    moved = _bind(client, ids["Anna"], "ben-v2")
    assert moved.status_code == 409 and moved.json()["detail"] == refs.LORA_FROM_CAST_ONLY
    role = client.patch(f"/api/references/{ids['Anna']}", json={"role": "background"})
    assert role.status_code == 409  # unbind first
    slots = client.get("/api/references").json()["slots"]
    assert [None if s["lora"] is None else s["lora"]["id"] for s in slots] == ["anna-v1", None, None]
    # A binding without a trigger only labels the subject: the prompt is unchanged for it.
    _legacy_bind(rig, ids["Ben"], "plain")
    record = _direct(rig, client, "Ben waves")
    assert "Ben (" not in rig.renderer.requests[-1].prompt and "Anna (ohwx woman)" in rig.renderer.requests[-1].prompt
    assert record.references["slots"][1]["lora"]["trigger"] is None
    # Removing it over the API: the next segment is the director's own prompt for Anna again.
    assert _bind(client, ids["Anna"], None).status_code == 200
    _direct(rig, client, "Anna waves")
    assert "ohwx" not in rig.renderer.requests[-1].prompt


def test_the_trigger_is_absent_in_direct_mode(client, rig) -> None:
    ids = _scene(client, rig)
    _legacy_bind(rig, ids["Anna"], "anna-v1")
    typed = "Anna walks to the window"
    revision = client.post("/api/scene", json={"instruction": typed, "direct": True}).json()["revision"]
    record = rig.wait_published(revision)
    assert rig.renderer.requests[-1].prompt == typed == record.resolved_prompt  # exactly as typed
    assert record.references["triggers"]["mode"] == "direct" and record.references["triggers"]["inserted"] == []
    assert record.references["triggers"]["hint"] == [{"ref_id": ids["Anna"], "lora": "anna-v1", "trigger": "ohwx woman"}]
    # The page's hint comes from the references view: the bound subjects' triggers.
    slots = client.get("/api/state").json()["references"]["slots"]
    assert [(s["label"], s["lora"]["trigger"]) for s in slots if s["lora"]] == [("Anna", "ohwx woman")]


def test_a_lora_no_longer_loaded_after_a_restart_is_recorded_and_renders_continue(tmp_path) -> None:
    rig = LoraRig(tmp_path)
    rig.persistent = True
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        ids = _scene(c, rig)
        _legacy_bind(rig, ids["Anna"], "anna-v1")
        _legacy_bind(rig, ids["Ben"], "ben-v2")
        _direct(rig, c, "Anna waves")
    rig.loras = (BEN,)  # anna-v1 was removed from the LoRA slot before this launch
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        slots = c.get("/api/references").json()["slots"]
        anna = slots[0]["lora"]
        assert anna["id"] == "anna-v1" and anna["status"] == "unavailable" and "not loaded" in anna["reason"]
        assert slots[1]["lora"]["status"] == "bound"
        record = _direct(rig, c, "Anna and Ben sit down")
        prompt = rig.renderer.requests[-1].prompt
        assert "ohwx" not in prompt and prompt.startswith("Anna: a person; Ben (sks man): a person; Room: a person.")
        recorded = record.references["slots"][0]["lora"]
        assert recorded["status"] == "unavailable" and "renders continue without it" in recorded["reason"]
        assert record.references["change"] is None  # nothing the user changed
        # It can be unbound; a new binding to it (or, since R1, to any LoRA on a photo) is refused.
        assert _bind(c, ids["Ben"], "anna-v1").status_code == 409
        assert _bind(c, ids["Anna"], None).status_code == 200
        stored = rig.runtime.store.load_record(record.revision)
        assert stored.references == record.references


def _as_schema_8(db: Path) -> None:
    """Turn a database into the one the build before I6 wrote (same rows, migration 9 undone)."""
    conn = sqlite3.connect(db, isolation_level=None)
    try:
        assert conn.execute("SELECT COUNT(*) FROM scene_references WHERE lora_id IS NOT NULL").fetchone()[0] == 0
        for statement in (*UNDO_V23, *UNDO_V22, *UNDO_V21, *UNDO_V20, *UNDO_V19, *UNDO_V18, *UNDO_V17, *UNDO_V16, *UNDO_V15, *UNDO_V14, *UNDO_V13, *UNDO_V12, *UNDO_V11, *UNDO_V10, "ALTER TABLE scene_references DROP COLUMN lora_id",
                          "DELETE FROM schema_version WHERE version >= 9", "PRAGMA user_version = 8"):  # fmt: skip
            conn.execute(statement)
    finally:
        conn.close()


def test_a_schema_8_database_migrates_with_a_backup_and_holds_a_binding(tmp_path) -> None:
    rig = LoraRig(tmp_path)
    rig.persistent = True
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        ids = _scene(c, rig)
        _direct(rig, c, "Anna waves")
        before = c.get("/api/state").json()
    _as_schema_8(rig.settings.state_db_file)
    with TestClient(rig.app(web_dist=rig.settings.repo_root / "no-dist"), base_url=BASE) as c:
        assert c.get("/").status_code == 200
        state = c.get("/api/state").json()
        migration = state["recovery"]["store"]["migration"]
        assert migration["from_version"] == 8 and migration["applied"] == list(range(9, SCHEMA_VERSION + 1))
        assert migration["backup"].startswith("state.sqlite3.v8-")
        assert (rig.settings.state_db_file.parent / migration["backup"]).is_file()
        for key in ("epoch", "epoch_status", "segments", "references"):
            assert state[key] == before[key], key
        assert [r["references"] for r in state["revisions"]] == [r["references"] for r in before["revisions"]]
        _legacy_bind(rig, ids["Anna"], "anna-v1")  # the migrated column holds a binding
        _direct(rig, c, "Anna smiles")
        assert rig.renderer.requests[-1].prompt.startswith("Anna (ohwx woman):")
