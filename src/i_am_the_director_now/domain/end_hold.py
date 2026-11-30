"""The end-frame hold's records, as an earlier build wrote them (post-S13 H1, superseded by W41's keyframe directions).

H1 ("Preserve styling" in the UI) made an end still before a held direction's render: the CPU director wrote the end
state, FLUX.2 [klein] edited the scene's hold reference into it and the render was guided toward it at its last frame.
Post-S13 W41 replaced it with keyframe directions (``application/runtime_keyframes.py``): the Owner makes the end keyframe
and approves it with the words; nothing makes one automatically. The switches are gone (``sessions.hold`` and
``scenes.hold_requested`` are read as recorded and never written or acted on); what an earlier build's render did
stays in its ``recipe_json["hold"]`` and still reads (:func:`view_of`), and its stills under ``<media>\\holds`` live as
long as their segment's media (``media/hold_stills.py``).

The codes below are those records' release reasons; :data:`NO_IMAGE_MODEL` and :data:`MEMORY` are also the image
model's own refusals (``imagegen/still.py`` ``StillUnavailable``). Pure: stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

RECORD_KEY = "hold"
# User-facing name (Owner decision 2026-11-23): the UI called the end-frame hold "Preserve styling".
LABEL = "Preserve styling"

# Release reasons (codes an earlier build recorded; the text was recorded with them and is shown as recorded).
NOT_HELD = "not_held"
DIRECT_PROMPT = "direct_prompt"
DIRECTOR_FALLBACK = "director_fallback"
NO_END_STATE = "no_end_state"
IDENTITY_HOLD = "identity_hold"
REFERENCE_UNVERIFIED = "reference_unverified"
NO_IMAGE_MODEL = "no_image_model"
MEMORY = "memory"
STILL_FAILED = "still_failed"
PINNED_END = "pinned_end"
NO_PERSON = "no_person"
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


def view_of(rec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """What the page shows about one earlier render's hold (no paths); None: the render had no hold record."""
    if not rec:
        return None
    reason = rec.get("reason")
    return {"requested": bool(rec.get("requested")), "held": bool(rec.get("held")), "reason": reason,
            "reason_text": rec.get("reason_text") or REASONS.get(str(reason)), "detail": rec.get("detail"),
            "end_state": rec.get("end_state"),
            "reference": None if not rec.get("reference") else {
                k: rec["reference"].get(k) for k in ("source", "revision", "note")},
            "residency": (rec.get("still") or {}).get("residency")}  # fmt: skip
