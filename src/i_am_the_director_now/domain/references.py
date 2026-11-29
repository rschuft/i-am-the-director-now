"""A scene's reference images: the set's rules, its operations and its per-revision record.

Pure values and functions (no I/O); the coordinator and the runtime share them.

A scene has up to :data:`MAX_REFERENCES` ordered slots (images): up to :data:`MAX_SUBJECTS` persons and at most
one background. Each slot holds one user-supplied image (a managed upload, normalized without metadata),
a short label and a role. The slot number is the image's 1-based position: the index a later
prompt uses ("Image 1: Anna ..."). References are always the user's inputs, never model outputs or
frames of the scene, and the scene's A0 stays the opening render's last frame.

**Names** (the Owner's request of 2026-11-24). The label is optional: the name the user calls the
person by in directions. A blank label is filled when the set changes (:func:`labelled`): subjects "Person 1",
"Person 2", ... by the person's place among the set's persons (a number a typed label already uses is skipped),
the background "Background"; it is then stored like a typed label, so the director and every record see it.
**The same label means the same person**: subject slots whose labels match (trimmed, case-insensitive) are one
person with several photos (:func:`persons`), stored with one spelling. The image cap counts slots, the subject cap
persons; a person is bound to one identity LoRA at most (every one of its slots carries it), holds at most one cast
actor, and the background's label is never a person's. Sets whose labels are all different read exactly as before.

**Default.** With no references supplied, the starting image is implicitly reference 1 (a subject,
labelled :data:`IMPLICIT_LABEL`): the scene's appearance description is written from it exactly as
before references existed, and nothing extra reaches the GPU worker. A reference that is missing or no
longer matches its SHA-256 (startup re-verification) is left out of every revision, which records why;
with none left, the default applies again.

**Changes** (add, label, replace, remove, reorder) apply from the next submitted revision, which records
the set as a user-supplied change (:func:`record_for`). A requested appearance change never edits or
drops a reference.

**Identity hold**. With the Settings switch on and a usable MSR reference adapter loaded
(``models/reference_adapter.py``), every new segment's render is conditioned on the revision's references
through the adapter (:func:`msr_slots`, :func:`reference_prompt`): exactly the user's usable set, or, with
none, the starting image as reference 1. Off, or with no adapter, references feed the scene's appearance
description only and the worker request carries them in its optional ``references`` key, which the worker
ignores. :func:`identity_hold_status` is the panel's plain status line.

**Identity hold mechanisms**. Identity hold runs through one of :data:`HOLD_MECHANISMS`:
``ingredients`` (Lightricks' IC-LoRA Ingredients: the same references composed into one reference sheet,
``media/reference_sheet.py``) or ``msr`` (the Licon MSR adapter above). With both installed the Owner chooses
(:data:`IDENTITY_HOLD_MECHANISM_KEY`); Ingredients is preferred when present. :func:`recipe_record` records which
ran (``reference_mode``).

**Identity LoRA binding**. A subject slot may be bound to one identity LoRA the launch
loaded (``ReferenceImage.lora_id``, the LoRA slot folder name); a LoRA is bound to at most one subject
and a background is never bound (:func:`check_set`, :func:`bound`). A LoRA given to a cast actor is fused
only into the renders whose reference set holds that actor (``lora_bindings.cast_lora_ids``); L1b: a loaded LoRA given
to no actor is fused into every render. A binding on a pre-R1 photo only adds the trigger. A binding applies from the
next submitted revision, like any other reference change, and that revision's record keeps it per slot
(:func:`record_for`: ``lora`` with ``status`` ``bound``, or ``unavailable`` and why when the LoRA is no
longer loaded); what it does to the prompt is ``domain/lora_bindings.py``. Since R1 (the Owner's decision of
2026-11-25: a LoRA comes into a scene only with its cast actor) a *new* binding is made only on a cast actor's slot
(:func:`bound`); a loose photo's binding made earlier is kept (its trigger is added; the photo does not
make its LoRA fused: that LoRA is fused into every render only when no actor has it, L1b), and can be removed.

**Actors**. A subject may be filled from a cast actor (``ReferenceImage.actor_id``): its image is
the actor's primary crop (a managed upload like any other), its label the actor's name, and ``views`` the actor's
crops by view kind, which the reference sheet uses (:func:`msr_slots` carries them as the slot's ``views``). An
actor appears at most once in a set and is always a subject. A revision's record keeps each such slot's actor and
view fingerprints (:func:`record_for`); without actors the record is exactly what it was before.

**Person** (the Owner's request of 2026-11-27: "pick a face from multiple people"). When a subject's picture is added,
the Cast's face detector looks for faces in it (``ReferenceImage.person``; the same detection as a cast photo). One
face: it is chosen at once; several: the Owner clicks the person the picture is for, and until then the whole picture
is used, as before, with the hint :data:`PICK_HINT` (it never blocks a direction); none (or no detector): the Owner can
draw a box. The chosen face gives the Cast's *full body* proposal (``cast/geometry.choose_box``, the box kept clear of
the other faces); a drawn box follows the Cast's rules for a drawn box. The **person crop** cut from it (a managed
upload of its own) is what the director describes and identity hold uses (:func:`as_used`): they see only that person.
A cast actor's slot is already the actor's crop: it gets no person crop, only the actor's face (for Face only). A
pick or a new box is a reference-set change: it applies from the next segment.

**Face only** (the Owner's request of 2026-11-27: "just preserving the face ... if I don't want the outfits to bleed
into the scene"). A subject's switch, off by default. On, the director describes only the person's face, hair, age,
build and glasses (a request of its own, ``director.FACE_ONLY_ROLE``, and the code rule ``steering/clothing.py`` that
strips any clothing it still writes), and identity hold uses the **face crop**: the chosen face widened to hold the
hair (``cast/geometry.face_and_hair``), without the actor's other views (they show the outfit). The switch and the
pick are kept with the set, so each revision records them (:func:`record_for`: ``person``, ``face_only``,
``used_sha256``); without them the record is exactly what it was before.

**Face & hair, set when adding** (W30, the Owner: "I can specify Subject for reference images, but not Face & Hair."):
the page names the switch "Face & hair" (:data:`FACE_HAIR`; the field, the API keys and the record keys stay
``face_only``, so old records and saved scenes read as before). A subject can be added with it on (a reference image or
a cast actor added during a scene, and each reference and actor a new scene starts with): the same as switching it on
right after adding, with the same set, crops and records. A picture with no face found keeps the switch on: the
director still describes only the face and hair (its own request and the clothing rule), while identity hold, with no
face crop to use, uses the person's box or the whole picture; the reference card and the panel's summary say so.

**Faces of the starting image** (W27, the Owner's decision of 2026-11-28: "should we preserve the faces from the same
image to keep the face stable?" - yes). When a scene starts with identity hold on (and usable) and the user supplied no
references, each face the face detector finds in the starting image (at or above its acceptance threshold, at most
:data:`MAX_SUBJECTS`, the most confident first: :func:`starting_faces`) becomes a subject reference of its own, Face
only on, its face the detector's box, in left-to-right order and named like any blank label (``Person 1``, ...). Its
picture is the starting image itself (``ReferenceImage.from_start``: no file of its own; its person and face crops are
cut like any pick's). They are ordinary references of the scene's set from then on: removed, given another box or
switched like any other, from the next segment; the default is applied only when a scene starts, so a set the user
emptied stays empty. No face, no detector, or identity hold off: the starting image is reference 1, exactly as before.
Each revision records such a slot (``from_start``), and identity hold's recipe names it (:data:`SOURCE_START_FACE`)
with the face box and the crop it held (:func:`msr_slots`).

**Face & hair under the reference adapter** (W34, the Owner: "they appear as a giant zoomed in head instead of the
scene that started the segment"). The adapter was trained on landscape character sheets (a face panel about half the
frame height on a light background, one sheet per slot); the tight face crop alone, fitted to the frame, filled it and
the renders copied that framing. So for MSR every person held by Face & hair gets ONE slot whose image is a face sheet
(:func:`msr_face_slots`, composed by ``media/reference_sheet.py``): the face crops of the person's photos (and an
actor's further head views, ``ReferencePerson.view_heads``) side by side on white at the render's size, the head
about half its height; the prompt names the role (``Image 1: Anna's face and hair.``, :func:`reference_prompt`).
The director's description (:func:`as_described`), the Ingredients sheet and the revision's reference record are
unchanged; the recipe's slot records the sheet (``used_sha256``, ``face_sheet``).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from i_am_the_director_now.domain.types import IdentityLora, ReferenceCrop, ReferenceImage, ReferencePerson
from i_am_the_director_now.steering.scene_context import reference_key, reference_set_sha256

MAX_REFERENCES = 5
MAX_SUBJECTS = 4
MAX_BACKGROUNDS = 1
MAX_LABEL_CHARS = 40
ROLE_SUBJECT = "subject"
ROLE_BACKGROUND = "background"
ROLES = (ROLE_SUBJECT, ROLE_BACKGROUND)
STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_ALTERED = "altered"
IMPLICIT_LABEL = "Starting image"
AUTO_SUBJECT_LABEL = "Person {n}"  # a blank subject label
AUTO_BACKGROUND_LABEL = "Background"  # a blank background label
LABEL_HELP = ("Optional: the name you'll use for this person in your directions; use the same name for more photos "
              "of them.")  # fmt: skip
SOURCE_USER = "user"
SOURCE_IMPLICIT = "implicit"
SOURCE_START_FACE = "starting_image_face"  # W27: an identity-hold slot made from a face of the starting image
FROM_START_NOTE = "From the starting image"  # W27: what the reference card says of such a reference
CHANGE_USER = "user_supplied"
ADAPTER_NONE = "none"
USE_NOTE = "Used for the scene description; identity hold needs the reference adapter"
# Identity hold's default when the user never chose: ON only if the I5 measurement passed.
# It did not (identity/ageing thresholds and the seam gate failed; docs/build-provenance.md "Identity hold
#"), so the switch ships OFF.
IDENTITY_HOLD_DEFAULT = False
IDENTITY_HOLD_KEY = "identity_hold"  # its preferences key
IDENTITY_HOLD_MECHANISM_KEY = "identity_hold_mechanism"  # the Owner's choice of mechanism
MECHANISM_INGREDIENTS, MECHANISM_MSR = "ingredients", "msr"
HOLD_MECHANISMS = (MECHANISM_INGREDIENTS, MECHANISM_MSR)  # preference order: Ingredients first when present
MECHANISM_LABELS = {MECHANISM_INGREDIENTS: "Reference sheet (IC-LoRA Ingredients)",
                    MECHANISM_MSR: "Reference adapter (Licon MSR)"}  # fmt: skip


def mechanism_label(mechanism: str, experimental: bool = False) -> str:
    """The Settings label of a mechanism, marked when it is offered as experimental."""
    return MECHANISM_LABELS[mechanism] + (" - experimental" if experimental else "")
PROMPT_CONVENTION = "msr-image-slots-v1"
MAX_PROMPT_CHARS = 4000  # recipe.MAX_LTX_PROMPT_CHARS (kept torch- and inference-free here; a test pins it)
CHANGES = ("add", "label", "replace", "remove", "reorder", "lora", "person", "face_only")
# The person a subject's picture is for (see the module): the hints the reference card shows.
PICK_HINT = "Several people: pick the one this is for"
DRAW_HINT = "No face found: draw a box around the person"
NO_DETECTOR_HINT = "Draw a box around the person (no face detector)"
ORIGIN_PROPOSED, ORIGIN_USER, ORIGIN_CAST = "proposed", "user", "cast"
# W30: the page's one name for the Face only switch (the field, API keys and records keep ``face_only``).
FACE_HAIR = "Face & hair"
FACE_ONLY_ON_OFF = f"{FACE_HAIR} is on or off"
NOT_A_SUBJECT = f"only a person (a subject) has a face to pick or a {FACE_HAIR} switch"
ACTOR_PICK = "an actor's picture is already the actor's crop: choose the actor's box in the Cast"
_REF_ID_RE = re.compile(r"^upload_[0-9a-f]{16}$")
_LORA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,63}$")  # models/lora.py: a LoRA slot folder name
# R1 (the Owner's decision of 2026-11-25): why a new LoRA binding on a reference photo is refused.
LORA_FROM_CAST_ONLY = ("a LoRA comes into a scene only with its cast actor: add the actor from the cast instead of "
                       "binding a LoRA to a reference photo (an existing binding can still be removed)")  # fmt: skip
LORA_BOUND = "bound"
LORA_UNAVAILABLE = "unavailable"
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f  ]")


class ReferenceRejected(ValueError):
    """A reference change cannot be accepted (nothing changed)."""


def checked_label(label: Any, *, blank: bool = False) -> str:
    """A label as stored: trimmed, 1..:data:`MAX_LABEL_CHARS` characters, no control characters.

    ``blank``: an empty label is accepted and returned as ``""`` (:func:`labelled` fills it).
    """
    if not isinstance(label, str):
        raise ReferenceRejected("a reference needs a label")
    text = " ".join(label.split())
    if not text:
        if blank:
            return ""
        raise ReferenceRejected("a reference needs a short label, for example a name")
    if len(text) > MAX_LABEL_CHARS:
        raise ReferenceRejected(f"a reference label is at most {MAX_LABEL_CHARS} characters")
    if _CONTROL_RE.search(text) or any(ch in text for ch in "<>{}"):
        raise ReferenceRejected("a reference label must not contain control characters or <>{}")
    return text


def checked_role(role: Any) -> str:
    if role not in ROLES:
        raise ReferenceRejected(f"a reference role is one of {', '.join(ROLES)}")
    return str(role)


def checked_face_only(face_only: Any, role: str) -> bool:
    """A Face only switch given with a new reference: on or off, and on only for a subject."""
    if not isinstance(face_only, bool):
        raise ReferenceRejected(FACE_ONLY_ON_OFF)
    if face_only and role != ROLE_SUBJECT:
        raise ReferenceRejected(f"a background has no {FACE_HAIR} switch: only a person (a subject) has one")
    return face_only


def person_key(label: str) -> str:
    """What makes two subject labels the same person: trimmed, whitespace collapsed, case-folded."""
    return " ".join(label.split()).casefold()


def persons(references: Sequence[ReferenceImage]) -> list[list[ReferenceImage]]:
    """The subjects grouped by person, persons in order of their first slot, photos in slot order.

    A blank label (not yet filled by :func:`labelled`) is a person of its own.
    """
    groups: dict[str, list[ReferenceImage]] = {}
    for n, r in enumerate(references):
        if r.role == ROLE_SUBJECT:
            groups.setdefault(person_key(r.label) or f"\x00{n}", []).append(r)
    return list(groups.values())


def labelled(references: Sequence[ReferenceImage], *, spelling_from: str | None = None,
             newcomer: str | None = None) -> tuple[ReferenceImage, ...]:  # fmt: skip
    """The set with every blank label filled and each person's slots made consistent; not checked.

    Blank subject labels become ``Person <n>``, ``n`` the person's place among the set's persons (skipping a number
    whose label is already in the set); a blank background label becomes ``Background`` (``Background 2`` ... if a
    person is called that). A person's slots take one spelling: that of ``spelling_from`` (the slot just edited)
    when it is one of them, else that of its first slot other than ``newcomer`` (a photo just added joins the
    person as it is named); a cast actor's slot keeps the actor's spelling. A person whose slots name one identity LoRA between them has it on all of them.
    """
    items = list(references)
    used = {person_key(r.label) for r in items if r.label}
    filled: dict[str, str] = {}
    for place, group in enumerate(persons(items), 1):
        if group[0].label:
            continue
        n = place
        while person_key(AUTO_SUBJECT_LABEL.format(n=n)) in used:
            n += 1
        label = AUTO_SUBJECT_LABEL.format(n=n)
        used.add(person_key(label))
        filled[group[0].ref_id] = label
    for r in items:
        if r.role == ROLE_BACKGROUND and not r.label:
            n, label = 1, AUTO_BACKGROUND_LABEL
            while person_key(label) in used:
                n += 1
                label = f"{AUTO_BACKGROUND_LABEL} {n}"
            used.add(person_key(label))
            filled[r.ref_id] = label
    items = [replace(r, label=filled[r.ref_id]) if r.ref_id in filled else r for r in items]
    changes: dict[str, dict[str, Any]] = {}
    for group in persons(items):
        source = next((r for r in group if r.ref_id == spelling_from), None)
        source = source or next((r for r in group if r.actor_id is not None), None)  # a cast actor's name as cast
        source = source or next((r for r in group if r.ref_id != newcomer), group[0])
        loras = {r.lora_id for r in group if r.lora_id is not None}
        for r in group:
            change: dict[str, Any] = {}
            if r.label != source.label:
                change["label"] = source.label
            if len(loras) == 1 and r.lora_id is None:
                change["lora_id"] = next(iter(loras))
            if change:
                changes[r.ref_id] = change
    return tuple(replace(r, **changes[r.ref_id]) if r.ref_id in changes else r for r in items)


def check_set(references: Sequence[ReferenceImage]) -> tuple[ReferenceImage, ...]:
    """The set as given, if it satisfies every rule (else :class:`ReferenceRejected`)."""
    items = tuple(references)
    if len(items) > MAX_REFERENCES:
        raise ReferenceRejected(f"a scene has at most {MAX_REFERENCES} references")
    backgrounds = sum(1 for r in items if r.role == ROLE_BACKGROUND)
    if backgrounds > MAX_BACKGROUNDS:
        raise ReferenceRejected("a scene has at most one background reference")
    ids = set()
    for r in items:
        if not isinstance(r, ReferenceImage):
            raise ReferenceRejected("not a reference image")
        checked_role(r.role)
        if checked_label(r.label) != r.label:
            raise ReferenceRejected("a reference label must be stored trimmed")
        if not _REF_ID_RE.match(r.ref_id) or not _SHA_RE.match(r.sha256) or not r.path:
            raise ReferenceRejected("a reference needs its managed upload id, path and SHA-256")
        if r.status not in (STATUS_OK, STATUS_MISSING, STATUS_ALTERED):
            raise ReferenceRejected(f"unknown reference status {r.status!r}")
        if r.ref_id in ids:
            raise ReferenceRejected("a reference image appears twice in the set")
        ids.add(r.ref_id)
    people = persons(items)
    if len(people) > MAX_SUBJECTS:
        raise ReferenceRejected(f"a scene has at most {MAX_SUBJECTS} subjects (people: photos with the same name are "
                                "one person)")  # fmt: skip
    names = {person_key(group[0].label) for group in people}
    for r in items:
        if r.role == ROLE_BACKGROUND and person_key(r.label) in names:
            raise ReferenceRejected(f"the background is labelled {r.label!r} like a person; give it another name")
    for group in people:
        if len({r.label for r in group}) > 1:
            raise ReferenceRejected(f"the photos of {group[0].label!r} must carry the same spelling of the name")
    _check_bindings(items)
    _check_actors(items)
    _check_persons(items)
    return items


def _check_persons(items: Sequence[ReferenceImage]) -> None:
    """Face only is a subject's switch; a pick names a face that was found; each crop is a managed upload."""
    for r in items:
        if r.face_only and r.role != ROLE_SUBJECT:
            raise ReferenceRejected(f"the background {r.label!r} has no {FACE_HAIR} switch")
        p = r.person
        if p is None:
            continue
        if p.face is not None and not 0 <= p.face < len(p.faces):
            raise ReferenceRejected("no such face in this picture")
        for crop in p.crops():
            if not _REF_ID_RE.match(crop.ref_id) or not _SHA_RE.match(crop.sha256) or not crop.path:
                raise ReferenceRejected("a reference's crop needs its managed upload id, path and SHA-256")


def _check_actors(items: Sequence[ReferenceImage]) -> None:
    """An actor fills one subject at most; views belong to a subject."""
    actors: set[str] = set()
    for r in items:
        if r.actor_id is None and not r.views:
            continue
        if r.role != ROLE_SUBJECT:
            raise ReferenceRejected(f"{r.label!r} comes from the cast and is a subject; it cannot be the background")
        if r.actor_id is not None:
            if r.actor_id in actors:
                raise ReferenceRejected(f"{r.label!r} is already in this scene; an actor appears once")
            actors.add(r.actor_id)
        kinds = [v.kind for v in r.views]
        if len(set(kinds)) != len(kinds) or not all(_SHA_RE.match(v.sha256) and v.path for v in r.views):
            raise ReferenceRejected("an actor's views are one per kind, each with its file and SHA-256")
    for group in persons(items):  # one person is at most one cast actor
        if len({r.actor_id for r in group if r.actor_id is not None}) > 1:
            raise ReferenceRejected(f"two cast actors are named {group[0].label!r}; a name is one person")


def _check_bindings(items: Sequence[ReferenceImage]) -> None:
    """One identity LoRA per person (on each of its slots), one person per LoRA, never a background."""
    owner: dict[str, str] = {}
    for r in items:
        if r.lora_id is None:
            continue
        if not isinstance(r.lora_id, str) or not _LORA_ID_RE.match(r.lora_id):
            raise ReferenceRejected("an identity LoRA is named by its LoRA folder name")
        if r.role != ROLE_SUBJECT:
            raise ReferenceRejected(f"the background {r.label!r} cannot be bound to an identity LoRA; unbind it first")
        if r.lora_id in owner and person_key(owner[r.lora_id]) != person_key(r.label):
            raise ReferenceRejected(f"identity LoRA {r.lora_id!r} is already bound to {owner[r.lora_id]!r}; a LoRA is "
                                    "bound to one person at a time (unbind it there first)")
        owner.setdefault(r.lora_id, r.label)
    for group in persons(items):  # every photo of a person carries the person's binding
        if len({r.lora_id for r in group}) > 1:
            raise ReferenceRejected(f"the photos of {group[0].label!r} are bound to different identity LoRAs; "
                                    "unbind one first")


# --- operations (each returns the complete new set; the coordinator checks it again) -------------


def _index(references: Sequence[ReferenceImage], ref_id: str) -> int:
    for i, r in enumerate(references):
        if r.ref_id == ref_id:
            return i
    raise KeyError(ref_id)


def added(references: Sequence[ReferenceImage], new: ReferenceImage,
          position: int | None = None) -> tuple[ReferenceImage, ...]:  # fmt: skip
    """``new`` appended (or inserted at 1-based ``position``)."""
    items = list(references)
    if len(items) >= MAX_REFERENCES:
        raise ReferenceRejected(f"a scene has at most {MAX_REFERENCES} references")
    at = len(items) if position is None else max(0, min(len(items), int(position) - 1))
    items.insert(at, new)
    return check_set(labelled(items, newcomer=new.ref_id))


def relabelled(references: Sequence[ReferenceImage], ref_id: str, label: str | None = None,
               role: str | None = None) -> tuple[ReferenceImage, ...]:  # fmt: skip
    """Slot ``ref_id`` renamed (blank: named again automatically) or given another role.

    A photo leaving a person who keeps other photos leaves the person's identity LoRA with them; it takes the
    binding and the spelling of the person it joins. Another spelling of the same name respells the person.
    """
    items = list(references)
    i = _index(items, ref_id)
    old = items[i]
    changes: dict[str, Any] = {}
    if label is not None:
        changes["label"] = checked_label(label, blank=True)
    if role is not None:
        changes["role"] = checked_role(role)
        if changes["role"] != ROLE_SUBJECT:
            changes["face_only"] = False  # a background has no face to keep
    moved_out =(old.role == ROLE_SUBJECT and (person_key(changes.get("label", old.label)) != person_key(old.label)
                                               or changes.get("role", old.role) != ROLE_SUBJECT))  # fmt: skip
    if moved_out and old.lora_id is not None:
        stays = [r for r in items if r.ref_id != ref_id and r.role == ROLE_SUBJECT
                 and person_key(r.label) == person_key(old.label)]  # fmt: skip
        if stays:
            changes["lora_id"] = None
    items[i] = replace(old, **changes)
    if moved_out:  # joining a person: that person's spelling; else a new spelling of the same person's name
        return check_set(labelled(items, newcomer=ref_id))
    return check_set(labelled(items, spelling_from=ref_id))


def replaced(references: Sequence[ReferenceImage], ref_id: str, new: ReferenceImage) -> tuple[ReferenceImage, ...]:
    """The image of slot ``ref_id`` replaced by ``new``'s (the slot keeps its label, role and Face only switch; the
    faces found and the pick are the new picture's)."""
    items = list(references)
    i = _index(items, ref_id)
    items[i] = replace(new, label=items[i].label, role=items[i].role, lora_id=items[i].lora_id,
                       face_only=items[i].face_only)  # fmt: skip
    return check_set(items)


def with_person(references: Sequence[ReferenceImage], ref_id: str,
                person: ReferencePerson) -> tuple[ReferenceImage, ...]:  # fmt: skip
    """Subject ``ref_id``'s picture with ``person`` (a pick, a drawn box, or the faces found again)."""
    items = list(references)
    i = _index(items, ref_id)
    if items[i].role != ROLE_SUBJECT:
        raise ReferenceRejected(NOT_A_SUBJECT)
    items[i] = replace(items[i], person=person)
    return check_set(items)


def with_face_only(references: Sequence[ReferenceImage], ref_id: str, on: bool) -> tuple[ReferenceImage, ...]:
    """Subject ``ref_id``'s Face only switch turned on or off."""
    items = list(references)
    i = _index(items, ref_id)
    if items[i].role != ROLE_SUBJECT:
        raise ReferenceRejected(NOT_A_SUBJECT)
    items[i] = replace(items[i], face_only=bool(on))
    return check_set(items)


def removed(references: Sequence[ReferenceImage], ref_id: str) -> tuple[ReferenceImage, ...]:
    items = list(references)
    del items[_index(items, ref_id)]
    return check_set(items)


def reordered(references: Sequence[ReferenceImage], order: Sequence[str]) -> tuple[ReferenceImage, ...]:
    items = {r.ref_id: r for r in references}
    if sorted(order) != sorted(items) or len(set(order)) != len(order):
        raise ReferenceRejected("a new order must name every current reference exactly once")
    return check_set([items[ref_id] for ref_id in order])


def bound(references: Sequence[ReferenceImage], ref_id: str, lora_id: str | None,
          loaded: Sequence[str]) -> tuple[ReferenceImage, ...]:  # fmt: skip
    """Subject ``ref_id`` bound to identity LoRA ``lora_id`` (``None``: unbound).

    ``loaded``: the ids of the identity LoRAs this launch loaded. A new binding must name one of them; a
    binding that is no longer loaded (after a restart) can be kept as it is or removed.

    R1 (the Owner's decision of 2026-11-25): a LoRA comes into a scene only with its cast actor, so a new binding is
    made only on a cast actor's slot (:data:`LORA_FROM_CAST_ONLY` otherwise). Unbinding stays allowed everywhere, and
    a loose photo's binding made by an earlier build is kept as it is until it is removed.
    """
    items = list(references)
    i = _index(items, ref_id)
    if lora_id is not None and lora_id != items[i].lora_id and items[i].actor_id is None:
        raise ReferenceRejected(LORA_FROM_CAST_ONLY)
    if lora_id is not None and lora_id != items[i].lora_id and lora_id not in loaded:
        raise ReferenceRejected(f"identity LoRA {lora_id!r} is not loaded in this launch; the loaded ones are: "
                                + (", ".join(repr(x) for x in loaded) or "none"))  # fmt: skip
    if lora_id is not None and items[i].role != ROLE_SUBJECT:
        raise ReferenceRejected("only a subject reference can be bound to an identity LoRA")
    if items[i].role != ROLE_SUBJECT:
        items[i] = replace(items[i], lora_id=lora_id)
        return check_set(items)
    person = person_key(items[i].label)  # the binding is the person's (all of its photos)
    items = [replace(r, lora_id=lora_id) if r.role == ROLE_SUBJECT and person_key(r.label) == person else r
             for r in items]  # fmt: skip
    return check_set(items)


# --- the effective set of a revision ----------------------------------------------------------


def usable(references: Sequence[ReferenceImage]) -> tuple[ReferenceImage, ...]:
    """The references a revision uses: those whose image verified (``ok``), in slot order."""
    return tuple(r for r in references if r.status == STATUS_OK)


def face_only(r: ReferenceImage) -> bool:
    """Whether ``r`` is described and held by its face only (a subject with the switch on)."""
    return r.face_only and r.role == ROLE_SUBJECT


def as_used(r: ReferenceImage) -> ReferenceImage:
    """``r`` as the director and identity hold use it: a subject's face crop when Face only is on and a face is known,
    else its person crop when one was chosen, else its picture; Face only also drops an actor's other views (they show
    the outfit). The slot keeps its id, label, role, LoRA and actor. Without a pick or the switch: ``r`` itself."""
    if r.role != ROLE_SUBJECT or (r.person is None and not r.face_only):
        return r
    crop = None
    if r.person is not None:
        crop = r.person.head if r.face_only and r.person.head is not None else r.person.person
    out = r if crop is None else replace(r, path=crop.path, sha256=crop.sha256, width=crop.width, height=crop.height)
    return replace(out, views=()) if r.face_only else out


def used(references: Sequence[ReferenceImage]) -> tuple[ReferenceImage, ...]:
    """The usable references as a revision's renders use them (:func:`as_used`), in slot order."""
    return tuple(as_used(r) for r in usable(references))


def as_described(r: ReferenceImage) -> ReferenceImage:
    """``r`` as the director describes it: :func:`as_used`, except a Face only subject (W17): its person crop, else its
    picture, never the face crop alone. Seeing only the face, the director misread an adult's age ("the girl", and she
    rendered younger); with the whole person it reads the apparent age and build too, while Face only's own request
    and the clothing rule (``steering/clothing.py``) keep everything the person wears out of the description. Identity
    hold still uses the face crop (:func:`as_used`)."""
    if not face_only(r):
        return as_used(r)
    p = r.person
    out = r if p is None or p.person is None else replace(r, path=p.person.path, sha256=p.person.sha256,
                                                          width=p.person.width, height=p.person.height)  # fmt: skip
    return replace(out, views=())


def described(references: Sequence[ReferenceImage]) -> tuple[ReferenceImage, ...]:
    """The usable references as a revision's director describes them (:func:`as_described`), in slot order."""
    return tuple(as_described(r) for r in usable(references))


def face_heads(r: ReferenceImage) -> tuple[ReferenceCrop, ...]:
    """W34: the face-and-hair crops a Face & hair subject is held by: its face crop, then an actor's further head views
    (empty: Face & hair is off, or no face is known, so the subject is held by its picture as before)."""
    p = r.person
    if not face_only(r) or p is None or p.head is None:
        return ()
    return (p.head, *p.view_heads)


def starting_faces(faces: Sequence[Any], floor: float, limit: int = MAX_SUBJECTS) -> list[int]:
    """W27: which faces found in the starting image become its references (see the module): the indices of the faces
    at or above the detector's acceptance threshold ``floor``, the most confident first (at an equal score the larger),
    at most ``limit``, returned in left-to-right order (by the centre of the face). Each face has ``x``, ``w``, ``h``
    and ``score`` (``cast.geometry.Face``)."""
    kept = [i for i, f in enumerate(faces) if f.score >= floor]
    kept.sort(key=lambda i: (-faces[i].score, -(faces[i].w * faces[i].h), i))
    return sorted(kept[: max(0, limit)], key=lambda i: (faces[i].x + faces[i].w / 2, i))


def _key(r: ReferenceImage) -> str:
    return reference_key(as_used(r).sha256, face_only(r))


def set_sha256(references: Sequence[ReferenceImage]) -> str:
    """The fingerprint of an effective set (role, label, image SHA-256 per slot, in order). The image is the one used
    (a person or face crop), marked when Face only is on: a pick or the switch is a change of the set."""
    return reference_set_sha256((r.role, r.label, _key(r)) for r in references)


def implicit_slot(upload_path: str, upload_sha256: str) -> dict[str, Any]:
    """The default reference 1: the starting image (no references supplied)."""
    stem = upload_path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return {"slot": 1, "ref_id": stem, "role": ROLE_SUBJECT, "label": IMPLICIT_LABEL, "sha256": upload_sha256,
            "description_sha256": None}  # fmt: skip


def effective_sha256(references: Sequence[ReferenceImage], upload_sha256: str) -> str:
    """The fingerprint of what a revision uses: its usable references, else the implicit reference 1."""
    use = usable(references)
    if use:
        return set_sha256(use)
    return reference_set_sha256(((ROLE_SUBJECT, IMPLICIT_LABEL, upload_sha256),))


_REASONS = {
    STATUS_MISSING: "its image is missing (checked at startup); the revision continues without it",
    STATUS_ALTERED: "its image no longer matches its SHA-256 (checked at startup); the revision continues without it",
}

# --- identity LoRA bindings ----------------------------------------------------------

MAX_TRIGGER_CHARS = 80
# The Owner's decision "a LoRA enters a scene only with its cast actor": an actor's LoRA shapes only
# the segments that actor is in.
LORA_EFFECT_NOTE = ("An actor's LoRA is used only in the segments that actor is in (adding or removing such an actor "
                    "reloads the video model once, before the next segment); binding adds the trigger to that "
                    "person's description (director on).")  # fmt: skip
UNAVAILABLE_LORA = ("identity LoRA {id!r} is not loaded in this launch (removed, refused or disabled); renders "
                    "continue without it and its trigger is not added")  # fmt: skip


def usable_trigger(trigger: Any) -> tuple[str | None, str | None]:
    """``(trigger, None)`` as the prompt takes it (trimmed, otherwise verbatim), or ``(None, why not)``.

    A trigger is 1..:data:`MAX_TRIGGER_CHARS` characters without control characters or ``<>{}`` (the
    label's rules). None, blank or unusable: a binding then only labels the subject.
    """
    if trigger is None:
        return None, "its manifest has no trigger: the binding only labels the subject"
    text = str(trigger).strip()
    if not text:
        return None, "its manifest trigger is blank: the binding only labels the subject"
    if len(text) > MAX_TRIGGER_CHARS or _CONTROL_RE.search(text) or any(ch in text for ch in "<>{}"):
        return None, (f"its manifest trigger is not usable (at most {MAX_TRIGGER_CHARS} characters, no control "
                      "characters or <>{}): the binding only labels the subject")  # fmt: skip
    return text, None


def binding_record(lora_id: str, loras: Mapping[str, IdentityLora]) -> dict[str, Any]:
    """One slot's binding as a revision records it (and the panel shows it)."""
    lora = loras.get(lora_id)
    if lora is None:
        reason = UNAVAILABLE_LORA.format(id=lora_id)
        return {"id": lora_id, "trigger": None, "status": LORA_UNAVAILABLE, "reason": reason}
    trigger, note = usable_trigger(lora.trigger)
    record: dict[str, Any] = {"id": lora_id, "trigger": trigger, "sha256": lora.sha256, "status": LORA_BOUND}
    if note:
        record["note"] = note
    return record


def bindings_sha256(references: Sequence[ReferenceImage]) -> str | None:
    """The fingerprint of the usable references' bindings (``None``: no usable reference is bound)."""
    pairs = [(r.ref_id, r.lora_id) for r in usable(references) if r.lora_id is not None]
    if not pairs:
        return None
    return hashlib.sha256("\n".join(f"{ref}\t{lora}" for ref, lora in pairs).encode("utf-8")).hexdigest()


def views_sha256(references: Sequence[ReferenceImage]) -> str | None:
    """The fingerprint of the usable references' actors and views (``None``: no usable reference is an actor's)."""
    rows = [f"{r.ref_id}\t{r.actor_id or ''}\t" + ",".join(f"{v.kind}:{v.sha256}" for v in r.views)
            for r in usable(references) if r.actor_id is not None or r.views]  # fmt: skip
    if not rows:
        return None
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def record_for(references: Sequence[ReferenceImage], upload_path: str, upload_sha256: str,
               previous_sha256: str | None, *, previous_bindings: str | None = None,
               loras: Mapping[str, IdentityLora] | None = None, previous_views: str | None = None) -> dict[str, Any]:  # fmt: skip
    """A revision's effective reference set, as its session record keeps it (``references_json``).

    ``previous_sha256``: the set fingerprint the scene's previous revision recorded (None: this is the
    scene's first revision, or none was recorded): a different set is a user-supplied change, and so are
    different bindings (``previous_bindings``). ``loras``: the identity LoRAs this launch
    loaded, by id; a bound slot records its ``lora`` (bound, or unavailable and why). Without bindings the
    record is exactly what it was before I6.
    """
    loras = loras or {}
    use = usable(references)
    if use:
        slots = [{"slot": i, "ref_id": r.ref_id, "role": r.role, "label": r.label, "sha256": r.sha256,
                  "description_sha256": None} for i, r in enumerate(use, 1)]  # fmt: skip
        for slot, r in zip(slots, use, strict=True):
            if r.lora_id is not None:
                slot["lora"] = binding_record(r.lora_id, loras)
            if r.actor_id is not None:
                slot["actor_id"] = r.actor_id
            if r.views:
                slot["views"] = [{"kind": v.kind, "sha256": v.sha256} for v in r.views]
            if r.from_start:
                slot["from_start"] = True  # W27: its picture is the starting image (a face found in it)
            slot.update(person_record(r))
        source = SOURCE_USER
    else:
        slots = [implicit_slot(upload_path, upload_sha256)]
        source = SOURCE_IMPLICIT
    fingerprint = effective_sha256(references, upload_sha256)
    binding_fp = bindings_sha256(references)
    views_fp = views_sha256(references)
    changed = previous_sha256 is not None and (previous_sha256 != fingerprint or previous_bindings != binding_fp
                                               or previous_views != views_fp)  # fmt: skip
    record: dict[str, Any] = {
        "source": source,
        "set_sha256": fingerprint,
        "change": CHANGE_USER if changed else None,
        "attached": False,  # never attached to the render in this build (no reference adapter)
        "adapter": ADAPTER_NONE,
        "slots": slots,
    }
    if binding_fp is not None:
        record["lora_bindings_sha256"] = binding_fp
    if views_fp is not None:
        record["views_sha256"] = views_fp
    unavailable = [
        {"ref_id": r.ref_id, "role": r.role, "label": r.label, "sha256": r.sha256, "status": r.status,
         "reason": _REASONS.get(r.status, r.status)}
        for r in references if r.status != STATUS_OK
    ]  # fmt: skip
    for entry, r in zip(unavailable, [r for r in references if r.status != STATUS_OK], strict=True):
        if r.lora_id is not None:
            entry["lora_id"] = r.lora_id  # its binding is kept on the slot but unused while the image is
    if unavailable:
        record["unavailable"] = unavailable
    return record


def person_record(r: ReferenceImage) -> dict[str, Any]:
    """A slot's pick and Face only switch as a revision records them (empty without either: the slot as before).

    ``person``: the chosen face (its index among ``faces`` found, None for a drawn box), how it was chosen, the box
    and its crop's SHA-256 (none while nobody is picked: the whole picture); ``face_only`` with the face crop's box and
    SHA-256 when a face is known; ``used_sha256``: the image the director and identity hold used, when it is not the
    picture itself."""
    out: dict[str, Any] = {}
    p = r.person if r.role == ROLE_SUBJECT else None
    if p is not None and (p.person is not None or len(p.faces) > 1):
        out["person"] = {"faces": len(p.faces), "face": p.face, "origin": p.origin,
                         "box": None if p.person is None else list(p.person.box),
                         "sha256": None if p.person is None else p.person.sha256}  # fmt: skip
    if face_only(r):
        head = None if p is None else p.head
        out["face_only"] = {"box": None if head is None else list(head.box),
                            "sha256": None if head is None else head.sha256}  # fmt: skip
    used_sha = as_used(r).sha256
    if used_sha != r.sha256:
        out["used_sha256"] = used_sha
    described_sha = as_described(r).sha256
    if described_sha != used_sha:  # W17: Face only: the director described the person, identity hold used the face
        out["described_sha256"] = described_sha
    return out


def pick_hint(r: ReferenceImage) -> str | None:
    """What the reference card asks of the Owner about the person, or None (nothing to do)."""
    p = r.person
    if r.role != ROLE_SUBJECT or r.actor_id is not None or p is None or p.person is not None:
        return None
    if len(p.faces) > 1:
        return PICK_HINT
    if not p.faces:
        return DRAW_HINT if p.detector is not None else NO_DETECTOR_HINT
    return None


def person_view(r: ReferenceImage) -> dict[str, Any]:
    """A reference's person as the page shows it: the faces found, the face picked, the boxes, the Face only switch and
    the hint (boxes ``{x, y, w, h}`` in the picture's pixels)."""
    p = r.person

    def box(values: Sequence[float] | None) -> dict[str, float] | None:
        return None if values is None else {"x": values[0], "y": values[1], "w": values[2], "h": values[3]}

    return {
        "faces": [] if p is None else [box(f) for f in p.faces],
        "face": None if p is None else p.face,
        "origin": None if p is None else p.origin,
        "box": None if p is None or p.person is None else box(p.person.box),
        "head": None if p is None or p.head is None else box(p.head.box),
        "detected": p is not None and p.detector is not None,
        "hint": pick_hint(r),
        "face_only": face_only(r),
        "uses": "face" if face_only(r) and p is not None and p.head is not None
        else "person" if p is not None and p.person is not None and r.actor_id is None else "picture",
    }  # fmt: skip


def with_descriptions(record: dict[str, Any] | None, descriptions: dict[str, str] | None) -> dict[str, Any] | None:
    """``record`` with each slot's description fingerprint (by the SHA-256 of the image described) the director
    reported."""
    if record is None or not descriptions:
        return record
    slots = [{**slot, "description_sha256": descriptions.get(
        slot.get("described_sha256", slot.get("used_sha256", slot["sha256"])), slot.get("description_sha256"))}
             for slot in record.get("slots", ())]  # fmt: skip
    return {**record, "slots": slots}


# --- identity hold -----------------------------------------------------------------


def identity_hold_status(enabled: bool, available: bool, note: str, mechanism: str | None = None) -> str:
    """The reference panel's plain status line for the identity-hold state."""
    if not available:
        reason = note.removeprefix("Identity hold is unavailable: ").removeprefix("Identity hold (Ingredients) is unavailable: ")
        return f"Identity hold is unavailable: {reason}".rstrip(".") + "."
    if enabled and mechanism == MECHANISM_INGREDIENTS:
        return ("Identity hold is on: these references (with none, the starting image) are composed into a reference "
                "sheet that conditions every new segment.")
    if enabled:
        return ("Identity hold is on: these references condition every new segment through the reference adapter "
                "(with none, the starting image does).")
    return "Identity hold is off: references describe the scene only; turn it on to condition renders on them."


def reload_note(seconds: float) -> str:
    """What switching identity hold costs, in plain words."""
    return (f"Switching reloads the video model: the next segment takes about {round(seconds)} s longer (the scene keeps "
            "playing).")


def msr_slots(user: Sequence[tuple[Any, ReferenceImage]], starting: tuple[str, str] | None) -> list[dict[str, Any]]:
    """The references identity hold sends, in MSR slot order (subjects as given, the background last).

    ``user``: ``(item, image)`` per verified user-supplied reference, in the scene's slot order (``item``
    is what the request carries, e.g. a protocol ``ReferenceInput``). ``starting``: ``(path, sha256)`` of the
    verified starting image, sent as reference 1 only when there is no user reference. Each slot:
    ``{"slot", "source", "role", "label", "path", "ref_id", "sha256"}``; empty: nothing to send.
    """
    if user:
        # A person's photos next to each other (persons in order of their first photo); with every
        # label different this is the subjects as given.
        subjects = [u for u in user if u[1].role == ROLE_SUBJECT]
        order = {id(image): n for n, group in enumerate(persons([image for _, image in subjects]))
                 for image in group}  # fmt: skip
        subjects = sorted(subjects, key=lambda u: order[id(u[1])])  # stable: slot order within a person
        ordered = subjects + [u for u in user if u[1].role == ROLE_BACKGROUND]
        slots = [{"slot": n, "source": SOURCE_USER, "role": image.role, "label": image.label, "path": str(item.path),
                  "ref_id": image.ref_id, "sha256": image.sha256} for n, (item, image) in enumerate(ordered, 1)]  # fmt: skip
        for slot, (_, image) in zip(slots, ordered, strict=True):
            views = getattr(image, "views", ())
            if views:  # an actor's views (the reference sheet's panels)
                slot["views"] = [{"kind": v.kind, "path": v.path, "sha256": v.sha256} for v in views]
            if getattr(image, "from_start", False):  # W27: a face of the starting image, and the boxes it holds
                slot["source"] = SOURCE_START_FACE
                slot["start_face"] = start_face_record(image)
        return slots
    if starting is None:
        return []
    path, sha = starting
    stem = path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return [{"slot": 1, "source": SOURCE_IMPLICIT, "role": ROLE_SUBJECT, "label": IMPLICIT_LABEL, "path": path,
             "ref_id": stem, "sha256": sha}]  # fmt: skip


def msr_face_slots(slots: Sequence[dict[str, Any]], images: Mapping[str, ReferenceImage], limit: int
                   ) -> list[dict[str, Any]]:  # fmt: skip
    """W34, the reference adapter only: :func:`msr_slots` with each Face & hair person held by ONE face sheet.

    ``images``: the slots' reference images by ``ref_id`` (as used). A Face & hair subject's slot is marked
    ``face_only`` (its prompt names the role, :func:`reference_prompt`). One held by its face (:func:`face_heads`)
    carries ``faces``: ``{"path", "sha256", "ref_id"}`` per face crop of the person's every such photo, in slot order,
    duplicates dropped, at most ``limit``; the person's further such photos are merged into that slot (``merged``: their
    ref ids). Slots are numbered 1..N again. Without Face & hair the slots are returned unchanged.
    """
    out: list[dict[str, Any]] = []
    held: dict[str, dict[str, Any]] = {}
    for slot in slots:
        image = images.get(slot["ref_id"]) if slot["role"] == ROLE_SUBJECT else None
        if image is None or not face_only(image):
            out.append(dict(slot))
            continue
        heads = face_heads(image)
        key = person_key(image.label)
        if heads and key in held:
            first = held[key]
            first["merged"].append(slot["ref_id"])
        else:
            first = {**slot, "face_only": True}
            out.append(first)
            if not heads:
                continue  # held by its picture (no face known); the prompt still names the role
            first.update(faces=[], merged=[])
            held[key] = first
        for crop in heads:
            if len(first["faces"]) < limit and crop.sha256 not in {f["sha256"] for f in first["faces"]}:
                first["faces"].append({"path": crop.path, "sha256": crop.sha256, "ref_id": crop.ref_id})
    for n, slot in enumerate(out, 1):
        slot["slot"] = n
    return out


def start_face_record(r: ReferenceImage) -> dict[str, Any]:
    """W27: what identity hold's recipe records of a reference made from a face of the starting image: the face's box
    (``face_box``, in the starting image's pixels; None: a box the user drew), the box of the crop it held
    (``crop_box``: the face and hair with Face only on, else the person; None: the whole picture) and how the box was
    chosen (``origin``: ``proposed`` by the app, or ``user``)."""
    p = r.person
    if p is None:
        return {"face_box": None, "crop_box": None, "origin": None}
    face = list(p.faces[p.face]) if p.face is not None and 0 <= p.face < len(p.faces) else None
    crop = p.head if face_only(r) and p.head is not None else p.person
    return {"face_box": face, "crop_box": None if crop is None else list(crop.box), "origin": p.origin}


def _hold_slot(slot: Mapping[str, Any]) -> dict[str, Any]:
    """One identity-hold slot as the recipe records it: ids and SHA-256 (W27: and a starting-image face's boxes)."""
    out = {k: slot[k] for k in ("slot", "source", "role", "ref_id", "sha256")}
    if "start_face" in slot:
        out["start_face"] = slot["start_face"]
    for key in ("face_only", "used_sha256", "face_sheet", "merged"):  # W34: a Face & hair person's face sheet
        if slot.get(key):
            out[key] = slot[key]
    return out


def reference_prompt(prompt: str, slots: Sequence[dict[str, Any]]) -> tuple[str, str | None]:
    """The LTX prompt with the MSR slot convention, and the prefix it added (``None``: unchanged).

    The adapter's card asks for each reference to be named in the prompt by its slot index ("Use consistent
    labels such as Image 1, Image 2"; the sample workflow writes "Image 1: <description>" paragraphs before
    the shot). The scene's description already names each user reference by its label ("Anna: ...",
    "Setting (Kitchen): ...", director.compose_reference_appearance), so the prefix maps index to label:
    ``Image 1: Anna. Image 2: the setting, Kitchen.``. A Face & hair subject (W34, :func:`msr_face_slots`) is named
    with its role: ``Image 1: Anna's face and hair.`` (the card and the plugin's sample prompts say what each image
    provides). With the implicit reference (the starting image) the prompt's own appearance description is that
    image's description: ``Image 1: <prompt>``. A composition longer than the prompt bound is not made (the prompt goes
    unchanged).
    """
    if not slots:
        return prompt, None
    if len(slots) == 1 and slots[0]["source"] == SOURCE_IMPLICIT:
        prefix = "Image 1:"
    else:
        prefix = " ".join(
            f"Image {s['slot']}: the setting, {s['label']}." if s["role"] == ROLE_BACKGROUND
            else f"Image {s['slot']}: {s['label']}'s face and hair." if s.get("face_only")
            else f"Image {s['slot']}: {s['label']}." for s in slots
        )  # fmt: skip
    composed = f"{prefix} {prompt}"
    if len(composed) > MAX_PROMPT_CHARS:
        return prompt, None
    return composed, prefix


def recipe_record(*, mode: str, identity_hold: bool, available: bool, adapter: dict[str, Any] | None = None,
                  slots: Sequence[dict[str, Any]] = (), prefix: str | None = None, frames: int | None = None,
                  strength: float | None = None, stage_2_sigmas: Sequence[float] | None = None,
                  reason: str | None = None, placement: str | None = None, sheet: dict[str, Any] | None = None,
                  prompt_convention: str | None = None) -> dict[str, Any]:  # fmt: skip
    """A revision's render recipe record (``scenes.recipe_json``): which reference mode ran and with what.

    ``mode``: ``msr`` (identity hold through the adapter), ``ingredients`` (identity hold through the reference
    sheet, ``adapter`` is the IC-LoRA, ``sheet`` the composed sheet's SHA-256, key and panels,
    ``frames`` the static reference video's length, ``render`` = the whole render), ``guide`` (the scene reference
    guide) or ``none``.
    Slots carry ids and SHA-256 only (labels are the user's words, kept in ``references_json``).
    ``stage_2_sigmas``: only when they differ from upstream's (``None``: unchanged).
    """
    record: dict[str, Any] = {"reference_mode": mode, "identity_hold": bool(identity_hold),
                              "adapter_available": bool(available)}  # fmt: skip
    if mode == "msr":
        record.update({
            "adapter": adapter,
            "slots": [_hold_slot(s) for s in slots],
            "reference_frames": frames, "strength": strength, "placement": placement,
            "prompt_convention": PROMPT_CONVENTION,
            "prompt_prefix": prefix, "stage_2_sigmas": None if stage_2_sigmas is None else list(stage_2_sigmas),
        })  # fmt: skip
    if mode == MECHANISM_INGREDIENTS:
        record.update({
            "adapter": adapter,
            "slots": [_hold_slot(s) for s in slots],
            "sheet": sheet, "reference_frames": frames, "strength": strength, "stages": "both",
            "prompt_convention": prompt_convention, "prompt_prefix": prefix,
        })  # fmt: skip
    if reason:
        record["reason"] = reason
    return record
