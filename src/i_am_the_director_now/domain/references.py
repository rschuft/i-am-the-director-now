"""A scene's reference images (post-S13 I4): the set's rules, its operations and its per-revision record.

Pure values and functions (no I/O); the coordinator and the runtime share them.

A scene has up to :data:`MAX_REFERENCES` ordered slots (images): up to :data:`MAX_SUBJECTS` persons and at most
one background. Each slot holds one user-supplied image (a managed upload, normalized without metadata),
a short label and a role. The slot number is the image's 1-based position: the index a later
prompt uses ("Image 1: Anna ..."). References are always the user's inputs, never model outputs or
frames of the scene, and the scene's A0 stays the opening render's last frame.

**Names** (post-S13 U3, the Owner's request of 2026-11-24). The label is optional: the name the user calls the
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

**Identity hold** (post-S13 I5). With the Settings switch on and a usable MSR reference adapter loaded
(``models/reference_adapter.py``), every new segment's render is conditioned on the revision's references
through the adapter (:func:`msr_slots`, :func:`reference_prompt`): exactly the user's usable set, or, with
none, the starting image as reference 1. Off, or with no adapter, references feed the scene's appearance
description only and the worker request carries them in its optional ``references`` key, which the worker
ignores. :func:`identity_hold_status` is the panel's plain status line.

**Identity hold mechanisms** (post-S13 I7). Identity hold runs through one of :data:`HOLD_MECHANISMS`:
``ingredients`` (Lightricks' IC-LoRA Ingredients: the same references composed into one reference sheet,
``media/reference_sheet.py``) or ``msr`` (the Licon MSR adapter above). With both installed the Owner chooses
(:data:`IDENTITY_HOLD_MECHANISM_KEY`); Ingredients is preferred when present. :func:`recipe_record` records which
ran (``reference_mode``).

**Identity LoRA binding** (post-S13 I6). A subject slot may be bound to one identity LoRA the launch
loaded (``ReferenceImage.lora_id``, the LoRA slot folder name); a LoRA is bound to at most one subject
and a background is never bound (:func:`check_set`, :func:`bound`). Post-S13 L1: a LoRA given to a cast actor is fused
only into the renders whose reference set holds that actor (``lora_bindings.cast_lora_ids``); L1b: a loaded LoRA given
to no actor is fused into every render. A binding on a pre-R1 photo only adds the trigger. A binding applies from the
next submitted revision, like any other reference change, and that revision's record keeps it per slot
(:func:`record_for`: ``lora`` with ``status`` ``bound``, or ``unavailable`` and why when the LoRA is no
longer loaded); what it does to the prompt is ``domain/lora_bindings.py``. Since R1 (the Owner's decision of
2026-11-25: a LoRA comes into a scene only with its cast actor) a *new* binding is made only on a cast actor's slot
(:func:`bound`); a loose photo's binding made earlier is kept (its trigger is added; post-S13 L1 the photo does not
make its LoRA fused: that LoRA is fused into every render only when no actor has it, L1b), and can be removed.

**Actors** (post-S13 L1a). A subject may be filled from a cast actor (``ReferenceImage.actor_id``): its image is
the actor's primary crop (a managed upload like any other), its label the actor's name, and ``views`` the actor's
crops by view kind, which the reference sheet uses (:func:`msr_slots` carries them as the slot's ``views``). An
actor appears at most once in a set and is always a subject. A revision's record keeps each such slot's actor and
view fingerprints (:func:`record_for`); without actors the record is exactly what it was before.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from i_am_the_director_now.domain.types import IdentityLora, ReferenceImage
from i_am_the_director_now.steering.scene_context import reference_set_sha256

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
AUTO_SUBJECT_LABEL = "Person {n}"  # post-S13 U3: a blank subject label
AUTO_BACKGROUND_LABEL = "Background"  # post-S13 U3: a blank background label
LABEL_HELP = ("Optional: the name you'll use for this person in your directions; use the same name for more photos "
              "of them.")  # fmt: skip
SOURCE_USER = "user"
SOURCE_IMPLICIT = "implicit"
CHANGE_USER = "user_supplied"
ADAPTER_NONE = "none"
USE_NOTE = "Used for the scene description; identity hold needs the reference adapter"
# Identity hold's default when the user never chose (post-S13 I5): ON only if the I5 measurement passed.
# It did not (identity/ageing thresholds and the seam gate failed; docs/build-provenance.md "Identity hold
# (post-S13 I5)"), so the switch ships OFF.
IDENTITY_HOLD_DEFAULT = False
IDENTITY_HOLD_KEY = "identity_hold"  # its preferences key
IDENTITY_HOLD_MECHANISM_KEY = "identity_hold_mechanism"  # post-S13 I7: the Owner's choice of mechanism
MECHANISM_INGREDIENTS, MECHANISM_MSR = "ingredients", "msr"
HOLD_MECHANISMS = (MECHANISM_INGREDIENTS, MECHANISM_MSR)  # preference order: Ingredients first when present
MECHANISM_LABELS = {MECHANISM_INGREDIENTS: "Reference sheet (IC-LoRA Ingredients)",
                    MECHANISM_MSR: "Reference adapter (Licon MSR)"}  # fmt: skip


def mechanism_label(mechanism: str, experimental: bool = False) -> str:
    """The Settings label of a mechanism (post-S13 I7), marked when it is offered as experimental."""
    return MECHANISM_LABELS[mechanism] + (" - experimental" if experimental else "")
PROMPT_CONVENTION = "msr-image-slots-v1"
MAX_PROMPT_CHARS = 4000  # recipe.MAX_LTX_PROMPT_CHARS (kept torch- and inference-free here; a test pins it)
CHANGES = ("add", "label", "replace", "remove", "reorder", "lora")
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

    ``blank``: an empty label is accepted and returned as ``""`` (post-S13 U3: :func:`labelled` fills it).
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


def person_key(label: str) -> str:
    """What makes two subject labels the same person (post-S13 U3): trimmed, whitespace collapsed, case-folded."""
    return " ".join(label.split()).casefold()


def persons(references: Sequence[ReferenceImage]) -> list[list[ReferenceImage]]:
    """The subjects grouped by person (post-S13 U3), persons in order of their first slot, photos in slot order.

    A blank label (not yet filled by :func:`labelled`) is a person of its own.
    """
    groups: dict[str, list[ReferenceImage]] = {}
    for n, r in enumerate(references):
        if r.role == ROLE_SUBJECT:
            groups.setdefault(person_key(r.label) or f"\x00{n}", []).append(r)
    return list(groups.values())


def labelled(references: Sequence[ReferenceImage], *, spelling_from: str | None = None,
             newcomer: str | None = None) -> tuple[ReferenceImage, ...]:  # fmt: skip
    """The set with every blank label filled and each person's slots made consistent (post-S13 U3); not checked.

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
    return items


def _check_actors(items: Sequence[ReferenceImage]) -> None:
    """An actor fills one subject at most; views belong to a subject (post-S13 L1a)."""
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
    for group in persons(items):  # post-S13 U3: one person is at most one cast actor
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
    for group in persons(items):  # post-S13 U3: every photo of a person carries the person's binding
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
    """Slot ``ref_id`` renamed (blank: named again automatically) or given another role (post-S13 U3).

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
    moved_out = (old.role == ROLE_SUBJECT and (person_key(changes.get("label", old.label)) != person_key(old.label)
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
    """The image of slot ``ref_id`` replaced by ``new``'s (the slot keeps its label and role)."""
    items = list(references)
    i = _index(items, ref_id)
    items[i] = replace(new, label=items[i].label, role=items[i].role, lora_id=items[i].lora_id)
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
    """Subject ``ref_id`` bound to identity LoRA ``lora_id`` (``None``: unbound) (post-S13 I6).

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
    person = person_key(items[i].label)  # post-S13 U3: the binding is the person's (all of its photos)
    items = [replace(r, lora_id=lora_id) if r.role == ROLE_SUBJECT and person_key(r.label) == person else r
             for r in items]  # fmt: skip
    return check_set(items)


# --- the effective set of a revision ----------------------------------------------------------


def usable(references: Sequence[ReferenceImage]) -> tuple[ReferenceImage, ...]:
    """The references a revision uses: those whose image verified (``ok``), in slot order."""
    return tuple(r for r in references if r.status == STATUS_OK)


def set_sha256(references: Sequence[ReferenceImage]) -> str:
    """The fingerprint of an effective set (role, label, image SHA-256 per slot, in order)."""
    return reference_set_sha256((r.role, r.label, r.sha256) for r in references)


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

# --- identity LoRA bindings (post-S13 I6) ----------------------------------------------------------

MAX_TRIGGER_CHARS = 80
# Post-S13 L1 (the Owner's decision R1, "a LoRA enters a scene only with its cast actor"): an actor's LoRA shapes only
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
    different bindings (``previous_bindings``, post-S13 I6). ``loras``: the identity LoRAs this launch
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


def with_descriptions(record: dict[str, Any] | None, descriptions: dict[str, str] | None) -> dict[str, Any] | None:
    """``record`` with each slot's description fingerprint (by image SHA-256) the director reported."""
    if record is None or not descriptions:
        return record
    slots = [{**slot, "description_sha256": descriptions.get(slot["sha256"], slot.get("description_sha256"))}
             for slot in record.get("slots", ())]  # fmt: skip
    return {**record, "slots": slots}


# --- identity hold (post-S13 I5) -----------------------------------------------------------------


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
    return "Identity hold is off: references describe the scene only; turn it on in Settings → Identity and look to condition renders on them."


def reload_note(seconds: float) -> str:
    """What switching identity hold costs, in plain words (post-S13 I5b)."""
    return (f"Switching reloads the video model before the next segment, so that segment takes about {round(seconds)} s "
            "longer; the scene keeps playing meanwhile.")


def msr_slots(user: Sequence[tuple[Any, ReferenceImage]], starting: tuple[str, str] | None) -> list[dict[str, Any]]:
    """The references identity hold sends, in MSR slot order (subjects as given, the background last).

    ``user``: ``(item, image)`` per verified user-supplied reference, in the scene's slot order (``item``
    is what the request carries, e.g. a protocol ``ReferenceInput``). ``starting``: ``(path, sha256)`` of the
    verified starting image, sent as reference 1 only when there is no user reference. Each slot:
    ``{"slot", "source", "role", "label", "path", "ref_id", "sha256"}``; empty: nothing to send.
    """
    if user:
        # Post-S13 U3: a person's photos next to each other (persons in order of their first photo); with every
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
            if views:  # post-S13 L1a: an actor's views (the reference sheet's panels)
                slot["views"] = [{"kind": v.kind, "path": v.path, "sha256": v.sha256} for v in views]
        return slots
    if starting is None:
        return []
    path, sha = starting
    stem = path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return [{"slot": 1, "source": SOURCE_IMPLICIT, "role": ROLE_SUBJECT, "label": IMPLICIT_LABEL, "path": path,
             "ref_id": stem, "sha256": sha}]  # fmt: skip


def reference_prompt(prompt: str, slots: Sequence[dict[str, Any]]) -> tuple[str, str | None]:
    """The LTX prompt with the MSR slot convention, and the prefix it added (``None``: unchanged).

    The adapter's card asks for each reference to be named in the prompt by its slot index ("Use consistent
    labels such as Image 1, Image 2"; the sample workflow writes "Image 1: <description>" paragraphs before
    the shot). The scene's description already names each user reference by its label ("Anna: ...",
    "Setting (Kitchen): ...", director.compose_reference_appearance), so the prefix maps index to label:
    ``Image 1: Anna. Image 2: the setting, Kitchen.``. With the implicit reference (the starting image) the
    prompt's own appearance description is that image's description: ``Image 1: <prompt>``. A composition
    longer than the prompt bound is not made (the prompt goes unchanged).
    """
    if not slots:
        return prompt, None
    if len(slots) == 1 and slots[0]["source"] == SOURCE_IMPLICIT:
        prefix = "Image 1:"
    else:
        prefix = " ".join(
            f"Image {s['slot']}: the setting, {s['label']}." if s["role"] == ROLE_BACKGROUND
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
    sheet, post-S13 I7: ``adapter`` is the IC-LoRA, ``sheet`` the composed sheet's SHA-256, key and panels,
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
            "slots": [{k: s[k] for k in ("slot", "source", "role", "ref_id", "sha256")} for s in slots],
            "reference_frames": frames, "strength": strength, "placement": placement,
            "prompt_convention": PROMPT_CONVENTION,
            "prompt_prefix": prefix, "stage_2_sigmas": None if stage_2_sigmas is None else list(stage_2_sigmas),
        })  # fmt: skip
    if mode == MECHANISM_INGREDIENTS:
        record.update({
            "adapter": adapter,
            "slots": [{k: s[k] for k in ("slot", "source", "role", "ref_id", "sha256")} for s in slots],
            "sheet": sheet, "reference_frames": frames, "strength": strength, "stages": "both",
            "prompt_convention": prompt_convention, "prompt_prefix": prefix,
        })  # fmt: skip
    if reason:
        record["reason"] = reason
    return record
