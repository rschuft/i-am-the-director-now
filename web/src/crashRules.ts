// A render cut off by a GPU worker crash or an app stop, Retry, and plain failure words (pure).
//
// A render the video worker's crash (or the app's stop) cut off has not failed: the app restarts the worker at once
// and runs the direction again by itself (once); that render loads the video model and its progress says so. The app
// says what the page may show of a failure (errorWords.ts); the rest is in the history's Details and in the log. A
// direction that really failed holds the queue until Retry or Remove; Retry makes it again, first in line.

import type { GpuRecovery, KeyframeJob, RevisionView, StateSnapshot } from "./api";
import { plainError, TRY_AGAIN, withoutTryAgain } from "./errorWords";
import { clearedReason } from "./queueRules";

export const RESTARTING_TEXT = "The video worker stopped unexpectedly. Restarting it…";
export const RUNS_AGAIN_TEXT = "Your direction will run again.";
const NOT_MADE = "It could not be made.";
export const OUT_OF_MEMORY_TEXT = "The GPU ran out of memory.";
// What may help when a video render ran out of the card's memory. Never promised: it also depends on what else uses the
// card, and at 768x448 on a 12 GiB cap the peak was in encoding the words, where 20 s took no more than 5 s (W64).
const CLOSE_PROGRAMS = "Close other programs that use the GPU";
const SEGMENT_HELP =
  "A lower Longest segment, or a smaller Render size for a new scene, may also help (Settings > General).";
const OPENING_HELP =
  "In Settings > General, a lower Longest segment may also help. So may a smaller Render size, if you choose the " +
  "image again: Start again keeps this scene's size.";

/** What a failed video render was: ``segment`` (a direction, a redo of the latest segment, a preview), ``opening`` (a
 * scene's, which Start again makes again at its own size), or ``fixed`` (a redo of an earlier segment, which keeps its
 * length and size, so no setting can help). */
export type FailedVideo = "segment" | "opening" | "fixed";

/** That a video render ran out of the card's memory, and what the user can try. ``again``: not on a storyboard's card,
 * whose Try again makes the end picture. */
export function outOfMemoryHelp(what: FailedVideo, again = true): string {
  const help = { segment: [SEGMENT_HELP], opening: [OPENING_HELP], fixed: [] }[what];
  return [OUT_OF_MEMORY_TEXT, `${CLOSE_PROGRAMS}${again ? " and try again" : ""}.`, ...help].join(" ");
}

/** What may help with a revision whose render ran out of the card's memory, by the server's word for it (the worker's
 * own code; the image model's failures never carry it); null for any other. */
export function outOfMemoryError(r: RevisionView): string | null {
  if (!r.out_of_memory) return null;
  return outOfMemoryHelp(r.redo?.mode === "body" ? "fixed" : r.redo || r.kind === "continuation" ? "segment" : "opening");
}

/** What the page says of a failed revision: the app's words for it, or that it could not be made. What can be tried is
 * said only for a ``live`` one (in the current scene) that was not already tried again, and not to try again while
 * rendering is ``paused``. */
export function revisionError(r: RevisionView, live: boolean, paused = false): string {
  const open = live && !r.queue?.retried_by;
  const said = (open ? outOfMemoryError(r) : null) ?? plainError(r.error_text) ?? (open ? `${NOT_MADE} ${TRY_AGAIN}` : NOT_MADE);
  return paused ? withoutTryAgain(said) : said;
}

/** A failed preview's error, as the app reports it, or what may help when it ran out of the card's memory. */
export function previewError(job: Pick<KeyframeJob, "error" | "out_of_memory">): string | null {
  return job.out_of_memory ? outOfMemoryHelp("segment") : job.error;
}

/** What the history says about a direction a crash or a stop cut off, and what became of it (null: it was not cut off).
 * #42: one fact, from its record: it ran again, it will run again, or it did not (cleared from the queue, so the
 * history's queue note says nothing of it; retried by the user, which that note says). */
export function interruptedNote(r: RevisionView): string | null {
  const q = r.queue;
  const cause = q?.interrupted;
  if (!q || !cause) return null;
  const what = cause === "crash" ? "The video worker stopped unexpectedly while this was being made" : "The app stopped while this was being made";
  if (q.rerun_by) return `${what}; it ran again as #${q.rerun_by}.`;
  if (q.cleared) return `${what}; it was cleared from the queue (${clearedReason(q.cleared)}) and not made again.`;
  if (q.retried_by) return `${what}.`;
  return `${what}; it will run again.`;
}

/** Whether the history offers Retry on this entry now (the server decides; this only shows the control). */
export function canRetry(r: RevisionView, snapshot: StateSnapshot | null): boolean {
  if (!snapshot || snapshot.epoch_status !== "ready" || r.epoch !== snapshot.epoch) return false;
  if (r.status !== "failed" || r.kind !== "continuation" || r.redo) return false;
  if (r.queue?.retried_by || r.queue?.rerun_by || r.instruction === null) return false;
  const held = snapshot.queue?.held ?? null;
  if (held) return held.revision === r.revision;
  return (snapshot.queue?.count ?? 0) === 0 && (snapshot.queue?.waiting.length ?? 0) === 0;
}

export interface RecoveryStatus {
  label: string;
  tone: "busy" | "error";
  detail: string | null;
}

/** The header status after a crash (null: no crash, or the re-run renders as usual). */
export function recoveryStatus(recovery: GpuRecovery | null | undefined): RecoveryStatus | null {
  if (!recovery) return null;
  const again = recovery.rerun !== null && recovery.rerun !== undefined ? RUNS_AGAIN_TEXT : null;
  if (recovery.phase === "restarting") return { label: RESTARTING_TEXT, tone: "busy", detail: again };
  if (recovery.phase === "failed") {
    return { label: "The video worker could not be restarted", tone: "error", detail: "Restart the app; the log has the details." };
  }
  return null;
}

/** "23 s" since ``since`` (epoch milliseconds), for the loading phase. */
export function elapsedText(since: number, now: number): string {
  return `${Math.max(0, Math.floor((now - since) / 1000))} s`;
}
