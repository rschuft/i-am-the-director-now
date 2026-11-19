"""A scene's reference images (post-S13 I4): the set's rules, its operations and its per-revision record.

Pure values and functions (no I/O); the coordinator and the runtime share them.

A scene has up to :data:`MAX_REFERENCES` ordered slots: up to :data:`MAX_SUBJECTS` subjects and at most
one background. Each slot holds one user-supplied image (a managed upload, normalized without metadata),
a mandatory short label and a role. The slot number is the image's 1-based position: the index a later
prompt uses ("Image 1: Anna ..."). References are always the user's inputs, never model outputs or
frames of the scene, and the scene's A0 stays the opening render's last frame.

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
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from i_am_the_director_now.domain.types import ReferenceImage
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
PROMPT_CONVENTION = "msr-image-slots-v1"
MAX_PROMPT_CHARS = 4000  # recipe.MAX_LTX_PROMPT_CHARS (kept torch- and inference-free here; a test pins it)
CHANGES = ("add", "label", "replace", "remove", "reorder")
_REF_ID_RE = re.compile(r"^upload_[0-9a-f]{16}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f  ]")


class ReferenceRejected(ValueError):
    """A reference change cannot be accepted (nothing changed)."""


def checked_label(label: Any) -> str:
    """A label as stored: trimmed, 1..:data:`MAX_LABEL_CHARS` characters, no control characters."""
    if not isinstance(label, str):
        raise ReferenceRejected("a reference needs a label")
    text = " ".join(label.split())
    if not text:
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


def check_set(references: Sequence[ReferenceImage]) -> tuple[ReferenceImage, ...]:
    """The set as given, if it satisfies every rule (else :class:`ReferenceRejected`)."""
    items = tuple(references)
    if len(items) > MAX_REFERENCES:
        raise ReferenceRejected(f"a scene has at most {MAX_REFERENCES} references")
    subjects = sum(1 for r in items if r.role == ROLE_SUBJECT)
    backgrounds = sum(1 for r in items if r.role == ROLE_BACKGROUND)
    if subjects > MAX_SUBJECTS:
        raise ReferenceRejected(f"a scene has at most {MAX_SUBJECTS} subject references")
    if backgrounds > MAX_BACKGROUNDS:
        raise ReferenceRejected("a scene has at most one background reference")
    ids, labels = set(), set()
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
        if r.label.casefold() in labels:
            raise ReferenceRejected(f"two references are labelled {r.label!r}; labels tell them apart")
        ids.add(r.ref_id)
        labels.add(r.label.casefold())
    return items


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
    return check_set(items)


def relabelled(references: Sequence[ReferenceImage], ref_id: str, label: str | None = None,
               role: str | None = None) -> tuple[ReferenceImage, ...]:  # fmt: skip
    items = list(references)
    i = _index(items, ref_id)
    changes: dict[str, str] = {}
    if label is not None:
        changes["label"] = checked_label(label)
    if role is not None:
        changes["role"] = checked_role(role)
    items[i] = replace(items[i], **changes)
    return check_set(items)


def replaced(references: Sequence[ReferenceImage], ref_id: str, new: ReferenceImage) -> tuple[ReferenceImage, ...]:
    """The image of slot ``ref_id`` replaced by ``new``'s (the slot keeps its label and role)."""
    items = list(references)
    i = _index(items, ref_id)
    items[i] = replace(new, label=items[i].label, role=items[i].role)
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


def record_for(references: Sequence[ReferenceImage], upload_path: str, upload_sha256: str,
               previous_sha256: str | None) -> dict[str, Any]:  # fmt: skip
    """A revision's effective reference set, as its session record keeps it (``references_json``).

    ``previous_sha256``: the set fingerprint the scene's previous revision recorded (None: this is the
    scene's first revision, or none was recorded): a different set is a user-supplied change.
    """
    use = usable(references)
    if use:
        slots = [{"slot": i, "ref_id": r.ref_id, "role": r.role, "label": r.label, "sha256": r.sha256,
                  "description_sha256": None} for i, r in enumerate(use, 1)]  # fmt: skip
        source = SOURCE_USER
    else:
        slots = [implicit_slot(upload_path, upload_sha256)]
        source = SOURCE_IMPLICIT
    fingerprint = effective_sha256(references, upload_sha256)
    record: dict[str, Any] = {
        "source": source,
        "set_sha256": fingerprint,
        "change": CHANGE_USER if previous_sha256 is not None and previous_sha256 != fingerprint else None,
        "attached": False,  # never attached to the render in this build (no reference adapter)
        "adapter": ADAPTER_NONE,
        "slots": slots,
    }
    unavailable = [
        {"ref_id": r.ref_id, "role": r.role, "label": r.label, "sha256": r.sha256, "status": r.status,
         "reason": _REASONS.get(r.status, r.status)}
        for r in references if r.status != STATUS_OK
    ]  # fmt: skip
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


def identity_hold_status(enabled: bool, available: bool, note: str) -> str:
    """The reference panel's plain status line for the identity-hold state."""
    if not available:
        return f"Identity hold is unavailable: {note.removeprefix('Identity hold is unavailable: ')}".rstrip(".") + "."
    if enabled:
        return ("Identity hold is on: these references condition every new segment through the reference adapter "
                "(with none, the starting image does).")
    return "Identity hold is off: references describe the scene only; turn it on in Settings to condition renders on them."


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
        ordered = [u for u in user if u[1].role == ROLE_SUBJECT] + [u for u in user if u[1].role == ROLE_BACKGROUND]
        return [{"slot": n, "source": SOURCE_USER, "role": image.role, "label": image.label, "path": str(item.path),
                 "ref_id": image.ref_id, "sha256": image.sha256} for n, (item, image) in enumerate(ordered, 1)]  # fmt: skip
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
                  reason: str | None = None, placement: str | None = None) -> dict[str, Any]:  # fmt: skip
    """A revision's render recipe record (``scenes.recipe_json``): which reference mode ran and with what.

    ``mode``: ``msr`` (identity hold through the adapter), ``guide`` (the scene reference guide) or ``none``.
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
    if reason:
        record["reason"] = reason
    return record
