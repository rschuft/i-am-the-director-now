// Takes of a segment, pure helpers for the history's Redo control and take lists.
//
// A segment's slot is the revision that first published it; each redo of it is another take. One take per slot plays
// (the active take). The scene's latest segment is redone freely; an earlier one keeps its start and its end (its last
// frames are kept exactly), so only its middle is made again.

import type { HistoryRevision, RedoInfo, SlotView, StateSnapshot, TakeItem } from "./api";
import { pausedNext } from "./storyboardRules";

/** The slot view a history entry belongs to, when it is its slot's active take (where the Redo control sits). */
export function activeSlotOf(r: HistoryRevision, slots: SlotView[] | undefined): SlotView | null {
  if (!slots || r.status !== "published" || r.kind === "literal_anchor") return null;
  const slot = slots.find((s) => s.slot === (r.slot ?? r.revision));
  return slot && slot.active === r.revision ? slot : null;
}

/** The take item of a published entry (its number among its slot's takes), or null. */
export function takeOf(r: HistoryRevision, slots: SlotView[] | undefined): TakeItem | null {
  const slot = slots?.find((s) => s.slot === (r.slot ?? r.revision));
  return slot?.takes.find((t) => t.revision === r.revision) ?? null;
}

/** Whether another take of ``slot`` can be chosen now. Nothing is rendered for it, so a pause does not matter. */
export function takeLocked(snapshot: StateSnapshot | null, slot: SlotView): boolean {
  return !slot.latest && redoBlocked(snapshot && { ...snapshot, renders_paused: null }, slot) !== null;
}

/** Why a redo cannot be submitted now (null: it can). The server decides; this only explains a disabled button. */
export function redoBlocked(snapshot: StateSnapshot | null, slot: SlotView): string | null {
  // W47s: the specific fact and what to do (it said "The scene is not ready yet.").
  if (!snapshot) return "The scene is still loading: redo a segment once it shows.";
  if (snapshot.epoch_status === "initializing") return "The scene's opening is being made: redo a segment after it is published.";
  if (snapshot.epoch_status === "failed") return "The scene's opening failed: start it again first.";
  if (snapshot.epoch_status !== "ready") return "There is no scene yet: add a starting image first.";
  if (snapshot.renders_paused) return pausedNext(snapshot.renders_paused);
  const r = snapshot.rendering;
  // A latest redo runs before the waiting directions (they continue from the new take); a render in
  // progress is never interrupted, and one redo waits at a time.
  if (slot.latest && r.active !== null) return "A segment is being made: redo the latest segment after it is published.";
  const waiting = snapshot.queue?.waiting ?? [];
  if (slot.latest && waiting.some((e) => e.redo !== null)) return "A redo already waits: remove it from the queue first.";
  const queued = (snapshot.queued_revisions?.length ?? 0) > 0 || (snapshot.queue?.held ?? null) !== null;
  if (!slot.latest && (r.active !== null || r.director_busy || r.pending_revision !== null || queued)) {
    return "A direction is queued or being made: redo an earlier segment after it is published.";
  }
  return null;
}

/** The note under an earlier segment's redo form (both ends pinned). */
export function bodyNote(info: RedoInfo | undefined): string {
  const note = info?.body_note ?? "The start and the end of this segment stay exactly as they are.";
  return info?.body_experimental ? `Experimental. ${note}` : note;
}

/** The history entry's heading for a redo take. */
export function redoKind(r: HistoryRevision): string | null {
  if (!r.redo) return null;
  return r.redo.mode === "body"
    ? `Redo of segment ${r.redo.position} (start and end kept)`
    : `Redo of segment ${r.redo.position}`;
}

/** A take chip's label. */
export function takeLabel(t: TakeItem): string {
  return `Take ${t.take}${t.redo === "body" ? " (end kept)" : ""}`;
}

/** Why a take cannot be chosen (null: it can, or it is the active one). */
export function switchNote(t: TakeItem, slot: SlotView): string | null {
  if (t.active || t.switchable) return null;
  if (!slot.latest && !t.same_end) return "Ends on another frame than the next segment continues from";
  return "Not switchable now";
}
