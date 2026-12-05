// The direction queue (the Owner's decision "Several entered directions should queue"), pure helpers.
//
// Directions wait first in, first out: each becomes its own segment, in the order typed. The page shows the waiting
// directions near the direction bar (their words, their place in line, a Remove control), the failed direction the
// queue waits behind, and how many waiting directions a Stop, a new scene, going on with another scene or a delete
// cleared (playback never clears the queue). The server decides everything; these helpers only word it.

import type { QueueCleared, QueueEntry, QueueView, QueueWait } from "./api";

export type EntryState = "next" | "directing" | "ready" | "waiting";

// Why the queue let waiting directions go (it never rendered them), for every reason the server sends
// (``domain/coordinator_records.py`` CLEAR_REASONS): the page's one wording of them (#148), in the queue's notice, the
// History's notes and a cut-off direction's note.
const REASON_TEXT: Record<string, string> = {
  stop: "Stop",
  new_scene: "a new scene started",
  delete: "the scene was deleted",
  opening_failed: "the opening failed",
  other_scene: "you went on with another scene",
};

/** Why the queue let a direction go, in words ("Stop", "a new scene started"). */
export function clearedReason(reason: string): string {
  return REASON_TEXT[reason] ?? reason;
}

/** Something waits in line (or a failed direction holds the queue). */
export function queueHasWork(view: QueueView | null | undefined): boolean {
  return !!view && (view.waiting.length > 0 || view.held !== null);
}

/** Whether Stop is offered and sent: something waits in line, or (W66) a restored queue waits, which may be only the
 * re-run of a direction the app's stop cut off (not in the line; the app's Stop takes it back too). */
export function stopHasWork(view: QueueView | null | undefined, wait: QueueWait | null | undefined): boolean {
  return queueHasWork(view) || Boolean(wait);
}

export function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/** What one waiting entry is doing: the first one is next (or being directed / ready for the GPU), the rest wait. */
export function entryState(entry: QueueEntry): EntryState {
  if (entry.status === "directing") return "directing";
  if (entry.status === "directed") return entry.place === 1 ? "ready" : "waiting";
  return entry.place === 1 ? "next" : "waiting";
}

export const ENTRY_STATE_TEXT: Record<EntryState, string> = {
  next: "next",
  directing: "directing",
  ready: "next",
  waiting: "waiting",
};

/** The words shown for a waiting entry. */
export function entryText(entry: QueueEntry): string {
  const words = entry.instruction ?? "";
  if (entry.redo) return `Redo of segment ${entry.redo.position}: “${words}”`;
  return `“${words}”`;
}

/** "part 2 of 3" for a waiting part of a split direction. */
export function entryPart(entry: QueueEntry): string | null {
  return entry.part ? `part ${entry.part.index} of ${entry.part.count}` : null;
}

/** The queue's heading count: "3 of 8 waiting". */
export function countText(view: QueueView): string {
  return `${view.count} of ${view.max} waiting`;
}

/** Shown under the direction bar when no further direction fits. */
export function fullText(view: QueueView | null | undefined): string | null {
  if (!view || !view.full) return null;
  return `The queue is full (${view.max} waiting). Your words stay in the box: send them when one starts rendering, or remove one.`;
}

/** What to do about the failed direction that holds the queue. While rendering is ``paused`` the app refuses Retry. */
export function heldNext(paused: boolean): string {
  return paused ? "remove it, or retry it later" : "retry it or remove it to go on";
}

/** The failed direction the queue waits behind (until it is retried or removed). */
export function heldText(view: QueueView, paused = false): string | null {
  const held = view.held;
  if (!held) return null;
  const what = held.interrupted ? "was interrupted again" : "failed";
  const behind =
    view.count > 0 ? `${plural(view.count, "direction")} ${view.count === 1 ? "waits" : "wait"} behind it` : "nothing waits behind it";
  const next = heldNext(paused);
  return `“${held.instruction ?? ""}” ${what}: ${behind}. ${next.charAt(0).toUpperCase()}${next.slice(1)}.`;
}

/** The notice after the queue was cleared (null: nothing was waiting). */
export function clearedText(cleared: QueueCleared | null | undefined): string | null {
  if (!cleared || cleared.count <= 0) return null;
  const why = REASON_TEXT[cleared.reason] ?? cleared.label ?? cleared.reason;
  if (cleared.reason === "opening_failed") return `The opening failed: ${plural(cleared.count, "waiting direction")} could not be made.`;
  return `Cleared ${plural(cleared.count, "waiting direction")} (${why}).`;
}

/** W53: when the page first showed a clear's notice: the clear's ``seq`` and the scene's place then (``sceneMark``). */
export interface ClearShown {
  seq: number;
  scene: string;
}

/** The scene's place for the clear's notice: which scene, and the segment playing as its newest. */
export function sceneMark(epoch: number | null | undefined, current: number | null | undefined): string {
  return `${epoch ?? ""}|${current ?? ""}`;
}

/** W53: whether a clear's notice still says something current: nothing waits again since (it would no longer be true),
 * and the scene has not moved on since the page first showed it (a segment made, another scene). */
export function clearedCurrent(
  cleared: QueueCleared | null,
  view: QueueView | null | undefined,
  shown: ClearShown | null,
  scene: string,
): boolean {
  if (!cleared || queueHasWork(view)) return false;
  if (!shown || shown.seq !== cleared.seq) return true; // just cleared: shown now
  return shown.scene === scene;
}

/** A clear newer than the page's baseline (the clears this page has not shown or dismissed yet). */
export function freshCleared(view: QueueView | null | undefined, seen: number | null): QueueCleared | null {
  const cleared = view?.cleared ?? null;
  if (!cleared || seen === null || cleared.seq <= seen || cleared.count <= 0) return null;
  return cleared;
}

/** The acknowledgement under the direction bar once a direction is accepted. */
/** W6b: whether the acknowledgement only says the direction's place in the queue (the queue strip shows that). */
export function queuedNote(place: number | null | undefined, held: boolean, waits = false): boolean {
  return Boolean(place && (place > 1 || held || waits));
}

/** ``waits`` (W66): a restored queue waits for the user's answer (the queue strip says what for). */
export function submittedNote(place: number | null | undefined, initializing: boolean, held: boolean, waits = false): string {
  if (held && place) return `Queued #${place}: it waits until the failed direction is retried or removed.`;
  if (waits && place) return `Queued #${place}: it waits with the queue, which says what for.`;
  if (!place || place <= 1) {
    return initializing ? "Queued: it starts as soon as the opening is ready." : "Directing: it joins the scene as soon as it is ready.";
  }
  const before = place - 1;
  return `Queued #${place}: it is made after the ${before === 1 ? "direction" : `${before} directions`} before it.`;
}
