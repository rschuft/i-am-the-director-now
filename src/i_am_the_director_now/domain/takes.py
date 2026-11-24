"""Takes of a segment (post-S13 R1): which take of each slot plays, and the take lists the page shows (pure).

A segment's SLOT is the revision that first published it (``SessionRecord.slot_id``); every redo of it is another
TAKE of that slot. One take per slot is active (``active``: slot -> revision, absent = the slot's own revision):
playback, the timeline, the history's segment numbers and the export use the active takes, in slot order. A take of
the scene's latest segment can be made active freely; in an earlier segment only a take that ends on the same anchor
as the active one (its next segment continues from that frame), which every body redo guarantees.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from i_am_the_director_now.domain.types import Phase, RevisionKind, SessionRecord


def is_published_take(record: SessionRecord) -> bool:
    return record.status is Phase.PUBLISHED and bool(record.result.bundle_id)


def active_segments(records: Sequence[SessionRecord], active: Mapping[int, int]) -> list[SessionRecord]:
    """Each slot's active take that carries a segment (an image-only opening has no video), in slot order."""
    found = [r for r in records if is_published_take(r) and r.kind is not RevisionKind.LITERAL_ANCHOR
             and r.revision == active.get(r.slot_id, r.slot_id)]  # fmt: skip
    return sorted(found, key=lambda r: r.slot_id)


def slot_views(records: Sequence[SessionRecord], active: Mapping[int, int], head_slot: int | None, *,
               live: bool) -> list[dict[str, Any]]:  # fmt: skip
    """Per segment slot, in order: its position, whether it is the scene's latest, and its published takes.

    ``live``: the scene can be changed (the current scene); an earlier scene's takes are listed, never switchable.
    """
    by_slot: dict[int, list[SessionRecord]] = {}
    for record in sorted(records, key=lambda r: r.revision):
        if is_published_take(record) and record.kind is not RevisionKind.LITERAL_ANCHOR:
            by_slot.setdefault(record.slot_id, []).append(record)
    views = []
    for position, slot in enumerate(sorted(by_slot), 1):
        takes = by_slot[slot]
        chosen = active.get(slot, slot)
        current = next((t for t in takes if t.revision == chosen), takes[0])
        latest = slot == head_slot
        items = []
        for number, take in enumerate(takes, 1):
            same_end = take.result.next_anchor_sha256 == current.result.next_anchor_sha256
            items.append({
                "revision": take.revision, "take": number, "bundle_id": take.result.bundle_id,
                "instruction": take.instruction, "redo": None if take.redo is None else take.redo.get("mode"),
                "active": take.revision == current.revision, "same_end": same_end,
                "switchable": live and take.revision != current.revision and (latest or same_end),
            })  # fmt: skip
        views.append({"slot": slot, "position": position, "latest": latest, "active": current.revision,
                      "takes": items})  # fmt: skip
    return views
