"""Hold opening look (post-S13 T1): which anchor look a render is held to, and what its recipe records.

The switch is a server-side preference (``preferences`` key :data:`PREFERENCE_KEY`, default :data:`DEFAULT`),
applied from the next dispatched render; it needs no worker reload (the request's optional ``tone_hold`` key
carries the anchor look, ``media/tone.py``). The anchor look is tracked whether the switch is on or off, so
switching it on later holds the scene to the right look:

* the seeded opening (and, for an image-only scene, its first segment): the normalized upload's statistics;
* a continuation: the anchor look its previous segment (the one that committed its starting anchor) recorded,
  unless that segment carried out a requested lighting change - then the look it ended on, i.e. the statistics
  of this render's starting anchor (that segment's last frame), is the anchor look from now on;
* no earlier record (a scene from before T1): the starting image's statistics, else the starting anchor's.

A direction that REQUESTS a lighting or colour change (the director's ``lighting_requested``, director mode
only) is not held: the change must happen, and its segment's last frame becomes the new anchor look. A direct
prompt (director off) is held as typed: the app does not interpret its words, so a lighting change typed with
the director off is held back toward the scene's look (the page says so; switch the hold off for it).

Every render's choice is recorded under ``recipe_json["tone_hold"]``: ``enabled``, ``action`` (``hold`` |
``off`` | ``reanchor`` | ``unmeasured``: a still that cannot be read is never held and never fails a render),
the ``anchor`` statistics and their ``anchor_source``, and, for a held render, what the worker ``applied`` (its
``tone`` report). Restart-safe: the next plan reads only stored records and the committed anchor files.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from i_am_the_director_now.media.tone import ToneStats

PREFERENCE_KEY = "tone_hold"
# Off by default: the T1 acceptance FAILED (docs/build-provenance.md "Hold opening look (post-S13 T1)"): the whole
# frame was held, but faces still darkened (on the table fixture far more than without the hold).
DEFAULT = False
RECORD_KEY = "tone_hold"

HOLD = "hold"
OFF = "off"
REANCHOR = "reanchor"
UNMEASURED = "unmeasured"  # the anchor look could not be measured (an unreadable still): never held, never fatal

NOTE_ON = (
    "On: every new segment's overall brightness and colour are pulled back toward the scene's opening look (a "
    "small, bounded correction per segment). A direction that asks for a lighting change (director on) is not held "
    "back: its new look becomes the one held."
)
NOTE_OFF = "Off: segments are shown as rendered; their brightness and colour can drift from segment to segment."
CAVEAT = (
    "Experimental, off by default: in its measurement it kept the whole picture's brightness and colour at the opening "
    "look, but faces still darkened from segment to segment, on one scene much more than without it, because it "
    "cannot tell a scene that really changed (a bright window coming into view) from drift."
)
DIRECT_NOTE = (
    "Hold opening look is on: with the director off, a lighting change you type is held back toward the scene's "
    "look. Turn the director on for it, or switch the hold off in Settings → Identity and look."
)


@dataclass(frozen=True)
class Plan:
    """One render's tone hold: the anchor to send (``None``: no ``tone_hold`` key) and the recipe record."""

    anchor: ToneStats | None
    record: dict[str, Any]


def anchor_for(
    *,
    opening: bool,
    previous: dict[str, Any] | None,
    previous_revision: int | None,
    measure_start: Callable[[], ToneStats],
    measure_upload: Callable[[], ToneStats | None],
) -> tuple[ToneStats, dict[str, Any]]:
    """The anchor look in force for a render and where it comes from (module docstring).

    ``previous``: the tone record of the segment that committed this render's starting anchor (None: none);
    ``measure_start``: statistics of the render's starting image (the upload for an opening, else the anchor);
    ``measure_upload``: statistics of the scene's starting image, None when it is not available.
    """
    if opening:
        return measure_start(), {"kind": "upload"}
    if previous is not None and previous.get("action") == REANCHOR:
        return measure_start(), {"kind": "relit", "revision": previous_revision}
    if previous is not None and isinstance(previous.get("anchor"), dict):
        try:
            return ToneStats.from_json(previous["anchor"]), dict(previous.get("anchor_source") or {"kind": "recorded"})
        except ValueError:
            pass  # an unreadable record: measured again below
    upload = measure_upload()
    if upload is not None:
        return upload, {"kind": "upload"}
    return measure_start(), {"kind": "start", "revision": previous_revision}


def plan(
    *,
    enabled: bool,
    opening: bool,
    lighting_requested: bool,
    previous: dict[str, Any] | None,
    previous_revision: int | None,
    measure_start: Callable[[], ToneStats],
    measure_upload: Callable[[], ToneStats | None],
) -> Plan:
    """The tone hold of one render (module docstring). A still that cannot be measured never fails the render."""
    try:
        anchor, source = anchor_for(opening=opening, previous=previous, previous_revision=previous_revision,
                                    measure_start=measure_start, measure_upload=measure_upload)  # fmt: skip
    except (OSError, ValueError) as exc:
        return Plan(None, {"enabled": enabled, "action": UNMEASURED, "reason": f"{type(exc).__name__}: {exc}"[:300]})
    anchor = ToneStats.from_json(anchor.to_json())  # exactly the recorded values, whether measured now or read back
    record: dict[str, Any] = {"enabled": enabled, "anchor": anchor.to_json(), "anchor_source": source}
    if lighting_requested and not opening:
        record["action"] = REANCHOR
        record["reason"] = "the direction requests a lighting change: not held; its last frame is the new anchor look"
        return Plan(None, record)
    record["action"] = HOLD if enabled else OFF
    return Plan(anchor if enabled else None, record)


def view(enabled: bool) -> dict[str, Any]:
    """The switch as Settings (and the direction hint) show it."""
    return {
        "enabled": enabled,
        "default": DEFAULT,
        "applies_to": "the next segment",
        "note": NOTE_ON if enabled else NOTE_OFF,
        "caveat": CAVEAT,
        "direct_note": DIRECT_NOTE if enabled else None,
    }
