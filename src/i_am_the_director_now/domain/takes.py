"""Takes of a segment: which take of each slot plays, and the take lists the page shows (pure).

A segment's SLOT is the revision that first published it (``SessionRecord.slot_id``); every redo of it is another
TAKE of that slot. One take per slot is active (``active``: slot -> revision, absent = the slot's own revision):
playback, the timeline, the history's segment numbers and the export use the active takes, in slot order. A take of
the scene's latest segment can be made active freely; in an earlier segment only a take that ends on the same anchor
as the active one (its next segment continues from that frame), which every body redo guarantees.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from i_am_the_director_now.domain.types import Phase, RevisionKind, SessionRecord


@dataclass(frozen=True)
class TakeRow:
    """What a take list shows of one published take that carries a segment (W46b, F8: the state view reads only
    these columns, ``SqliteSceneStore.published_takes``, never whole records)."""

    revision: int
    slot_id: int
    bundle_id: str
    instruction: str | None
    end_sha256: str | None  # the take's last frame (its next anchor)
    redo_mode: str | None


def is_published_take(record: SessionRecord) -> bool:
    return record.status is Phase.PUBLISHED and bool(record.result.bundle_id)


def take_rows(records: Iterable[SessionRecord]) -> list[TakeRow]:
    """The published takes among ``records`` that carry a segment (an image-only opening has no video)."""
    return [TakeRow(r.revision, r.slot_id, r.result.bundle_id or "", r.instruction, r.result.next_anchor_sha256,
                    None if r.redo is None else r.redo.get("mode"))
            for r in records if is_published_take(r) and r.kind is not RevisionKind.LITERAL_ANCHOR]  # fmt: skip


def active_segments(records: Sequence[SessionRecord], active: Mapping[int, int]) -> list[SessionRecord]:
    """Each slot's active take that carries a segment (an image-only opening has no video), in slot order."""
    found = [r for r in records if is_published_take(r) and r.kind is not RevisionKind.LITERAL_ANCHOR
             and r.revision == active.get(r.slot_id, r.slot_id)]  # fmt: skip
    return sorted(found, key=lambda r: r.slot_id)


def slot_views(rows: Sequence[TakeRow], active: Mapping[int, int], head_slot: int | None, *,
               live: bool) -> list[dict[str, Any]]:  # fmt: skip
    """Per segment slot, in order: its position, whether it is the scene's latest, and its published takes
    (``rows``: :func:`take_rows`, or the store's ``published_takes``).

    ``live``: the scene can be changed (the current scene); an earlier scene's takes are listed, never switchable.
    """
    by_slot: dict[int, list[TakeRow]] = {}
    for row in sorted(rows, key=lambda r: r.revision):
        by_slot.setdefault(row.slot_id, []).append(row)
    views = []
    for position, slot in enumerate(sorted(by_slot), 1):
        takes = by_slot[slot]
        chosen = active.get(slot, slot)
        current = next((t for t in takes if t.revision == chosen), takes[0])
        latest = slot == head_slot
        items = []
        for number, take in enumerate(takes, 1):
            same_end = take.end_sha256 == current.end_sha256
            items.append({
                "revision": take.revision, "take": number, "bundle_id": take.bundle_id,
                "instruction": take.instruction, "redo": take.redo_mode,
                "active": take.revision == current.revision, "same_end": same_end,
                "switchable": live and take.revision != current.revision and (latest or same_end),
            })  # fmt: skip
        views.append({"slot": slot, "position": position, "latest": latest, "active": current.revision,
                      "takes": items})  # fmt: skip
    return views
