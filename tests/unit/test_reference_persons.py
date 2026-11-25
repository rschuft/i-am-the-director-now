"""Reference names (post-S13 U3, the Owner's request of 2026-11-24): optional, and the same name is the same person.

A blank label is filled ("Person <n>" by the person's place, "Background"), never colliding with a typed name;
subject photos with the same label (trimmed, case-insensitive) are one person: one spelling, one identity LoRA,
counted once against the subject cap (the image cap still counts images), next to each other for identity hold,
named once in the scene description and in the trigger insertion. The actor rule is unchanged.
"""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.lora_bindings import bound_slots, insert_triggers
from i_am_the_director_now.domain.types import IdentityLora, ReferenceImage
from i_am_the_director_now.media import reference_sheet as sheets
from i_am_the_director_now.steering.director import compose_reference_appearance


def _ref(n: int, label: str = "", role: str = "subject", **kw) -> ReferenceImage:
    sha = hashlib.sha256(f"image {n}".encode()).hexdigest()
    return ReferenceImage(f"upload_{n:016x}", role, label, f"C:\\m\\uploads\\upload_{n:016x}.png", sha, 640, 480, **kw)


def _labels(items) -> list[str]:
    return [r.label for r in items]


# --- optional names --------------------------------------------------------------------------------


def test_a_blank_label_is_accepted_and_filled_by_the_persons_place() -> None:
    assert refs.checked_label("   ", blank=True) == ""
    with pytest.raises(refs.ReferenceRejected):
        refs.checked_label("   ")  # without blank=True (a cast actor's name, a stored label) it is still required
    with pytest.raises(refs.ReferenceRejected):
        refs.checked_label("<b>", blank=True)
    seed = [_ref(1), _ref(2, "Anna"), _ref(3), _ref(4, role="background")]
    assert _labels(refs.check_set(refs.labelled(seed))) == ["Person 1", "Anna", "Person 3", "Background"]
    # Two photos of Anna are one person: the blank after them is the second person.
    seed = [_ref(1, "Anna"), _ref(2, "anna"), _ref(3)]
    assert _labels(refs.check_set(refs.labelled(seed))) == ["Anna", "Anna", "Person 2"]
    with pytest.raises(refs.ReferenceRejected, match="label"):
        refs.check_set(seed[2:])  # a stored label is never blank


def test_auto_labels_never_take_a_typed_name() -> None:
    assert _labels(refs.labelled([_ref(1, "Person 1"), _ref(2)])) == ["Person 1", "Person 2"]
    assert _labels(refs.labelled([_ref(1), _ref(2, "person 1")])) == ["Person 2", "person 1"]
    assert _labels(refs.labelled([_ref(1), _ref(2), _ref(3, "Person 2")])) == ["Person 1", "Person 3", "Person 2"]
    assert _labels(refs.labelled([_ref(1, "Background"), _ref(2, role="background")])) == ["Background", "Background 2"]
    # Typing an auto label for another photo is allowed: then it is that person's photo.
    two = refs.added(refs.check_set(refs.labelled([_ref(1)])), _ref(2, "Person 1"))
    assert _labels(two) == ["Person 1", "Person 1"] and len(refs.persons(two)) == 1


def test_adding_or_relabelling_blank_names_it_again() -> None:
    start = refs.check_set(refs.labelled([_ref(1, "Anna"), _ref(5, "Kitchen", "background")]))
    added = refs.added(start, _ref(2))
    assert _labels(added) == ["Anna", "Kitchen", "Person 2"]
    renamed = refs.relabelled(added, _ref(1).ref_id, label="")
    assert _labels(renamed) == ["Person 1", "Kitchen", "Person 2"]
    background = refs.relabelled(start, _ref(5).ref_id, label=" ")
    assert _labels(background) == ["Anna", "Background"]


# --- the same name is the same person --------------------------------------------------------------


def test_the_same_label_is_one_person_with_one_spelling() -> None:
    items = refs.check_set(refs.labelled([_ref(1, "Anna"), _ref(2, "Ben"), _ref(3, " ANNA ")]))
    assert _labels(items) == ["Anna", "Ben", "Anna"]  # the person's first photo gives the spelling
    assert [[r.ref_id for r in group] for group in refs.persons(items)] == [
        [_ref(1).ref_id, _ref(3).ref_id], [_ref(2).ref_id]]  # fmt: skip
    # Renaming one photo with another spelling of the same name respells the person.
    respelled = refs.relabelled(items, _ref(3).ref_id, label="ANNA")
    assert _labels(respelled) == ["ANNA", "Ben", "ANNA"]
    # Another name moves the photo to (or makes) another person; the others keep theirs.
    moved = refs.relabelled(items, _ref(3).ref_id, label="ben")
    assert _labels(moved) == ["Anna", "Ben", "Ben"]
    with pytest.raises(refs.ReferenceRejected, match="same spelling"):
        refs.check_set([_ref(1, "Anna"), _ref(2, "anna")])  # check_set takes only normalized sets


def test_caps_count_images_and_persons() -> None:
    five_photos = [_ref(1, "Anna"), _ref(2, "Anna"), _ref(3, "Ben"), _ref(4, "Carla"), _ref(5, "Dora")]
    assert len(refs.persons(refs.check_set(five_photos))) == 4
    with pytest.raises(refs.ReferenceRejected, match="at most 5"):
        refs.added(five_photos, _ref(6, "Anna"))  # the image cap counts images, even of a known person
    four = [_ref(1, "Anna"), _ref(2, "Ben"), _ref(3, "Carla"), _ref(4, "Dora")]
    assert len(refs.added(four, _ref(5, "ben"))) == 5  # a fifth photo of a known person fits
    with pytest.raises(refs.ReferenceRejected, match="4 subjects"):
        refs.added(four, _ref(5, "Emil"))  # a fifth person does not
    with pytest.raises(refs.ReferenceRejected, match="4 subjects"):
        refs.added(four, _ref(5))  # a blank name is a new person
    with pytest.raises(refs.ReferenceRejected, match="like a person"):
        refs.added(four, _ref(5, "anna", "background"))
    with pytest.raises(refs.ReferenceRejected, match="one background"):
        refs.added([_ref(1, "Room", "background")], _ref(2, "Garden", "background"))


def test_an_identity_lora_binds_once_per_person() -> None:
    # Since R1 a new binding is made on a cast actor's slot (here Anna's and Ben's first photos are the actors').
    items = refs.check_set([_ref(1, "Anna", actor_id="actor_1"), _ref(2, "Ben", actor_id="actor_2"), _ref(3, "Anna")])
    bound = refs.bound(items, _ref(1).ref_id, "anna-v1", ["anna-v1", "ben-v1"])
    assert [r.lora_id for r in bound] == ["anna-v1", None, "anna-v1"]  # every photo of Anna
    with pytest.raises(refs.ReferenceRejected, match="already bound to 'Anna'"):
        refs.bound(bound, _ref(2).ref_id, "anna-v1", ["anna-v1"])
    # A new photo of Anna takes her binding; a photo moving to Ben leaves it with her other photos.
    more = refs.added(bound, _ref(4, "anna"))
    assert [(r.label, r.lora_id) for r in more][-1] == ("Anna", "anna-v1")
    moved = refs.relabelled(more, _ref(3).ref_id, label="Ben")
    assert [(r.label, r.lora_id) for r in moved] == [("Anna", "anna-v1"), ("Ben", None), ("Ben", None),
                                                     ("Anna", "anna-v1")]  # fmt: skip
    # Renaming Anna's only photo keeps the binding (the person was renamed); unbinding one photo unbinds the person.
    single = refs.check_set([_ref(1, "Anna", lora_id="anna-v1"), _ref(2, "Ben")])
    assert [r.lora_id for r in refs.relabelled(single, _ref(1).ref_id, label="Ann")] == ["anna-v1", None]
    assert [r.lora_id for r in refs.bound(more, _ref(4).ref_id, None, [])] == [None, None, None, None]
    # One person may not carry two LoRAs, nor two persons one.
    with pytest.raises(refs.ReferenceRejected, match="different identity LoRAs"):
        refs.check_set(refs.labelled([_ref(1, "Anna", lora_id="a"), _ref(2, "Anna", lora_id="b")]))
    with pytest.raises(refs.ReferenceRejected, match="different identity LoRAs"):
        refs.relabelled(refs.check_set([_ref(1, "Anna", lora_id="a"), _ref(2, "Ben", lora_id="b")]),
                        _ref(2).ref_id, label="Anna")  # fmt: skip


def test_the_actor_rule_is_unchanged_and_an_actor_is_one_person() -> None:
    ben = _ref(1, "Ben", actor_id="actor_1", lora_id="ben-v1")
    with pytest.raises(refs.ReferenceRejected, match="an actor appears once"):
        refs.check_set([ben, _ref(2, "Benjamin", actor_id="actor_1")])
    with pytest.raises(refs.ReferenceRejected, match="cannot be the background"):
        refs.check_set([_ref(1, "Ben", "background", actor_id="actor_1")])
    with pytest.raises(refs.ReferenceRejected, match="two cast actors"):
        refs.check_set(refs.labelled([ben, _ref(2, "ben", actor_id="actor_2")]))
    # A photo named like the actor is one more photo of that person: the actor's spelling, the actor's LoRA.
    joined = refs.check_set(refs.labelled([_ref(2, "BEN"), ben]))
    assert [(r.label, r.lora_id, r.actor_id) for r in joined] == [("Ben", "ben-v1", None), ("Ben", "ben-v1", "actor_1")]


# --- each path: record, MSR, reference sheet, director, triggers -------------------------------------------------


def _grouped() -> tuple[ReferenceImage, ...]:
    return refs.check_set(refs.labelled([_ref(1, "Anna"), _ref(2, "Ben"), _ref(3, "anna"),
                                         _ref(4, "Kitchen", "background")]))  # fmt: skip


def test_the_revision_record_keeps_one_slot_per_photo_with_the_persons_name() -> None:
    record = refs.record_for(_grouped(), "C:\\m\\uploads\\upload_00000000000000aa.png", "a" * 64, None)
    assert [(s["slot"], s["role"], s["label"]) for s in record["slots"]] == [
        (1, "subject", "Anna"), (2, "subject", "Ben"), (3, "subject", "Anna"), (4, "background", "Kitchen")]  # fmt: skip
    assert set(record) == {"source", "set_sha256", "change", "attached", "adapter", "slots"}  # no new keys


def test_msr_sends_one_slot_per_photo_with_a_persons_photos_together() -> None:
    items = _grouped()
    user = [(SimpleNamespace(path=r.path), r) for r in items]
    slots = refs.msr_slots(user, None)
    assert [(s["slot"], s["label"], s["ref_id"]) for s in slots] == [
        (1, "Anna", _ref(1).ref_id), (2, "Anna", _ref(3).ref_id), (3, "Ben", _ref(2).ref_id),
        (4, "Kitchen", _ref(4).ref_id)]  # fmt: skip
    prompt, prefix = refs.reference_prompt("They talk.", slots)
    assert prefix == "Image 1: Anna. Image 2: Anna. Image 3: Ben. Image 4: the setting, Kitchen."
    assert prompt == f"{prefix} They talk."
    # Every label different: the slots are the subjects as given, then the background (as before U3).
    plain = refs.check_set([_ref(1, "Anna"), _ref(5, "Room", "background"), _ref(2, "Ben")])
    order = [s["ref_id"] for s in refs.msr_slots([(SimpleNamespace(path=r.path), r) for r in plain], None)]
    assert order == [_ref(1).ref_id, _ref(2).ref_id, _ref(5).ref_id]


def test_the_reference_sheet_shows_a_persons_photos_together_under_one_name() -> None:
    items = _grouped()
    slots = refs.msr_slots([(SimpleNamespace(path=r.path), r) for r in items], None)
    sources = [sheets.SheetSource.from_slot(s) for s in slots]
    assert sheets.sheet_description(sources) == (
        "Black background, no text. Panel 1: Anna, a close-up of the face. Panel 2: Anna, full view. "
        "Panel 3: Anna, a close-up of the face. Panel 4: Anna, full view. Panel 5: Ben, a close-up of the face. "
        "Panel 6: Ben, full view. Panel 7: the location, Kitchen.")  # fmt: skip


def test_the_scene_description_names_a_person_once_from_all_their_photos() -> None:
    parts = [("subject", "Anna", "A woman with red hair. The setting is a studio."),
             ("subject", "Ben", "A man with a beard."),
             ("subject", "Anna", "A woman in a green coat."),
             ("background", "Kitchen", "A small kitchen.")]  # fmt: skip
    assert compose_reference_appearance(parts) == (
        "Anna: A woman with red hair. A woman in a green coat; Ben: A man with a beard. Setting (Kitchen): A small kitchen.")
    unique = [("subject", "Anna", "A woman with red hair."), ("subject", "Ben", "A man with a beard.")]
    assert compose_reference_appearance(unique) == "Anna: A woman with red hair; Ben: A man with a beard."


def test_a_persons_trigger_is_inserted_once_per_mention() -> None:
    # A person bound by a build before R1 (one photo's binding is the person's): it applies as it did.
    items = refs.check_set(refs.labelled([r if r.ref_id != _ref(1).ref_id else replace(r, lora_id="anna-v1")
                                          for r in _grouped()]))  # fmt: skip
    loras = {"anna-v1": IdentityLora("anna-v1", "ohwx woman", "f" * 64, 1.0)}
    record = refs.record_for(items, "C:\\m\\uploads\\upload_00000000000000aa.png", "a" * 64, None, loras=loras)
    assert [s.get("lora", {}).get("id") for s in record["slots"]] == ["anna-v1", None, "anna-v1", None]
    slots = bound_slots(record)
    assert [(s["ref_id"], s["label"]) for s in slots] == [(_ref(1).ref_id, "Anna")]
    prompt, report = insert_triggers("Anna: a woman. Anna waves.", "Anna: a woman.", slots)
    assert prompt == "Anna (ohwx woman): a woman. Anna (ohwx woman) waves."
    assert [(i["description"], i["action"], i["prefix"]) for i in report["inserted"]] == [(1, 1, False)]
