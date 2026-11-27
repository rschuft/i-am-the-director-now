"""End-frame hold (post-S13 H1): whether a render is held, from which reference, and what its recipe records.

A held direction gets an END STILL before its render: the scene's *hold reference* edited by the installed image
model (FLUX.2 [klein], ``imagegen/still.py``) into the direction's *end state* (one sentence the CPU director writes,
``steering/director.py`` ``end_state``), keeping the reference's lighting, look and framing. The render then carries
that still as one more guide at its last frame (``inference/protocol.py``). Basis: DC arm CK2a
(``dev/darkness_dc/RESULTS.md``) with klein (``dev/anchor_am/RESULTS.md``).

**Switches** (the user's request, persisted: ``sessions.hold`` and ``scenes.hold_requested``): a per-scene "Hold"
switch, off by default and labelled experimental (:data:`SCENE_DEFAULT`, :data:`LABEL`), and a per-direction toggle
that defaults to the scene's switch. A direction whose toggle was not given follows the switch as it is when the
direction renders.

**Reference** (:func:`reference_for`): the scene's normalized starting image; but when a direction renders UNHELD
(its toggle off, or released below), the reference re-bases to that segment's committed anchor, so a change the
user deliberately let through persists into later held segments. Image-model output never becomes a reference, and
the still never becomes an anchor: the canonical A0 / anchor rules are untouched (the still is a guide target
only; it is never published as a frame and never recorded as an observed change).

**Release** (:data:`REASONS`): a requested hold renders exactly as an unheld direction, with the reason recorded and
shown, when the direction is not held; it is a direct prompt or a director fallback (no end state); the director
wrote no usable end state; identity hold (MSR or Ingredients) is active (the two holds are not combined yet); the
reference does not verify; no hold-capable image model is installed; the memory does not fit; or the still job
fails; or (post-S13 W1e) the scene's description counts nobody: the end state is a person's final pose and the edit
keeps "the same person", so a people-free scene would only get an invented person. There is no automatic accept check of the still (the Owner's planned segment redo is the safety net).

Every render's choice is recorded under ``recipe_json["hold"]`` (:func:`record`). Pure: stdlib only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

RECORD_KEY = "hold"
SCENE_DEFAULT = False  # experimental: off until the Owner switches it on for a scene
# User-facing name (Owner decision 2026-11-23): the UI calls the end-frame hold "Preserve styling".
LABEL = "Preserve styling"
TOOLTIP = ("Ends each segment on a frame matched to the scene's look, so lighting, faces and clothes don't drift. "
           "Turn it off for a direction that should change them.")
EXPERIMENTAL = True
NOTE = (
    "Experimental. With Preserve styling on, the app makes an end picture of the scene before each direction (the "
    "starting image edited into the direction's end pose by the image model) and the render is guided toward it, so "
    "the light, the face and the framing stay put. A direction you render with it off lets its change through: later "
    "directions with it on keep that change. Costs about 3-4 s per direction once the image model is loaded (about "
    "20 s more the first time)."
)

# Release reasons (codes recorded in the recipe; the text is shown with the direction).
NOT_HELD = "not_held"
DIRECT_PROMPT = "direct_prompt"
DIRECTOR_FALLBACK = "director_fallback"
NO_END_STATE = "no_end_state"
IDENTITY_HOLD = "identity_hold"
REFERENCE_UNVERIFIED = "reference_unverified"
NO_IMAGE_MODEL = "no_image_model"
MEMORY = "memory"
STILL_FAILED = "still_failed"
PINNED_END = "pinned_end"  # post-S13 R1: a body redo keeps the old take's last frames
NO_PERSON = "no_person"  # post-S13 W1e: the scene's description counts nobody (no pose to end on)
REASONS = {
    NO_PERSON: "Styling not preserved: nobody is in this scene, and the end picture is made from a person's end pose.",
    PINNED_END: "Styling not preserved: this redo keeps the segment's own end, so no end picture is needed.",
    NOT_HELD: "Styling not preserved: Preserve styling was off for this direction.",
    DIRECT_PROMPT: "Styling not preserved: a direct prompt (director off) has no end state.",
    DIRECTOR_FALLBACK: "Styling not preserved: the director fell back to your words, so there is no end state.",
    NO_END_STATE: "Styling not preserved: the director wrote no usable end state.",
    IDENTITY_HOLD: "Styling not preserved: identity hold is on; the two are not combined yet.",
    REFERENCE_UNVERIFIED: "Styling not preserved: the scene's reference picture is missing or changed.",
    NO_IMAGE_MODEL: "Styling not preserved: no image model that can preserve styling (FLUX.2 [klein]) is installed.",
    MEMORY: "Styling not preserved: the image model does not fit in memory beside the render right now.",
    STILL_FAILED: "Styling not preserved: making the end picture failed.",
}

# Reference sources.
SOURCE_START = "start"  # the scene's normalized starting image
SOURCE_ANCHOR = "anchor"  # the committed anchor of a segment that rendered unheld (a re-base)

# Garments and worn things the end-state sentence must not name unless the direction does: naming one pulled a
# lowered hood back up in LP and LS (dev/anchor_lp, dev/anchor_ls). Matched as whole words, singular or plural.
GARMENTS = (
    "hood", "hoodie", "jacket", "coat", "parka", "anorak", "shirt", "t-shirt", "blouse", "sweater", "jumper",
    "cardigan", "pullover", "vest", "waistcoat", "scarf", "shawl", "hat", "cap", "beanie", "helmet", "headband",
    "glasses", "sunglasses", "goggles", "glove", "mitten", "dress", "skirt", "trousers", "pants", "jeans", "shorts",
    "shoe", "boot", "sneaker", "sock", "tie", "apron", "uniform", "robe", "gown", "suit", "collar", "sleeve",
    "hijab", "veil", "mask", "earring", "necklace", "bracelet", "wristwatch", "backpack", "bag", "belt", "zip", "zipper",
    "button", "pocket",
)  # fmt: skip
_GARMENT_RE = re.compile(r"\b(" + "|".join(re.escape(g) for g in sorted(GARMENTS, key=len, reverse=True))
                         + r")(?:e?s)?\b", re.IGNORECASE)  # fmt: skip


def requested(toggle: bool | None, scene_switch: bool) -> bool:
    """Whether the direction asked to be held: its own toggle, else the scene's switch."""
    return scene_switch if toggle is None else bool(toggle)


def garments_named(text: str) -> set[str]:
    return {m.group(1).lower() for m in _GARMENT_RE.finditer(text or "")}


def garment_conflict(end_state: str, direction: str) -> str | None:
    """A garment the end state names that the direction does not (the sentence must not name one), else ``None``."""
    extra = sorted(garments_named(end_state) - garments_named(direction))
    return extra[0] if extra else None


def end_state_clause(text: str) -> str:
    """The director's sentence as the edit prompt's clause (lower-case start, no final period; AM's rule)."""
    t = " ".join((text or "").split()).strip().rstrip(".").strip()
    return t[:1].lower() + t[1:] if t else t


@dataclass(frozen=True)
class HoldReference:
    """The image a held direction's end still is edited from (never an image-model output)."""

    path: str
    sha256: str
    source: str  # SOURCE_START | SOURCE_ANCHOR
    revision: int | None  # the revision whose committed anchor it is (SOURCE_ANCHOR), else None
    note: str

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "source": self.source, "revision": self.revision,
                "note": self.note}  # fmt: skip


def reference_for(
    *,
    opening: bool,
    starting: tuple[str, str] | None,
    anchor: tuple[str, str] | None,
    previous_kind: str | None,
    previous_revision: int | None,
    previous_hold: Mapping[str, Any] | None,
) -> HoldReference | None:
    """The hold reference of a render (see the module), or ``None`` when there is none to use.

    ``starting``: the scene's normalized starting image (path, SHA-256). ``anchor``: the committed anchor this render
    starts from (a continuation). ``previous_*``: the revision that committed that anchor (its kind, revision and
    ``recipe["hold"]`` record; ``None``: not found, or a render of an earlier build without one).
    """
    if opening or previous_kind == "literal_anchor":  # an image-only scene's A0 IS the starting image
        if starting is None:
            return None
        return HoldReference(starting[0], starting[1], SOURCE_START, None, "the scene's starting image")
    if previous_hold is not None and previous_hold.get("held"):
        ref = previous_hold.get("reference") or {}
        if isinstance(ref.get("path"), str) and isinstance(ref.get("sha256"), str):
            return HoldReference(ref["path"], ref["sha256"], str(ref.get("source") or SOURCE_START),
                                 ref.get("revision"), str(ref.get("note") or "kept from the previous held segment"))  # fmt: skip
    if previous_revision is None:
        # No record of the segment that committed this anchor: nothing says a change was let through.
        if starting is None:
            return None
        return HoldReference(starting[0], starting[1], SOURCE_START, None, "the scene's starting image")
    if anchor is None:
        return None
    return HoldReference(anchor[0], anchor[1], SOURCE_ANCHOR, previous_revision,
                         f"re-based to the last frame of direction #{previous_revision}, which rendered unheld")  # fmt: skip


def record(*, requested_hold: bool, scene_switch: bool, toggle: bool | None, held: bool, reason: str | None = None,
           detail: str | None = None, **extra: Any) -> dict[str, Any]:  # fmt: skip
    """The render's ``recipe_json["hold"]`` record."""
    out: dict[str, Any] = {"requested": requested_hold, "scene_switch": scene_switch, "toggle": toggle, "held": held,
                           "reason": reason, "reason_text": None if reason is None else REASONS[reason]}  # fmt: skip
    if detail:
        out["detail"] = detail[:500]
    out.update(extra)
    return out


def view_of(rec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """What the page shows about one render's hold (no paths)."""
    if not rec:
        return None
    return {"requested": bool(rec.get("requested")), "held": bool(rec.get("held")), "reason": rec.get("reason"),
            "reason_text": rec.get("reason_text"), "detail": rec.get("detail"), "end_state": rec.get("end_state"),
            "reference": None if not rec.get("reference") else {
                k: rec["reference"].get(k) for k in ("source", "revision", "note")},
            "residency": (rec.get("still") or {}).get("residency")}  # fmt: skip
