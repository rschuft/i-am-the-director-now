// A render cut off by a GPU worker crash or an app stop, Retry, and plain failure words (pure).
//
// A render the video worker's crash (or the app's stop) cut off has not failed: the app restarts the worker at once
// and runs the direction again by itself (once); that render loads the video model and its progress says so. The page says so in plain words; internal ids,
// exit codes and worker log lines stay out of the main text (they are in the history's Details and in the log). A
// direction that really failed holds the queue until Retry or Remove; Retry makes it again, first in line.

import type { GpuRecovery, RevisionView, StateSnapshot } from "./api";

export const CRASH_TEXT = "The video worker stopped unexpectedly.";
export const RESTARTING_TEXT = "The video worker stopped unexpectedly. Restarting it…";
export const RUNS_AGAIN_TEXT = "Your direction will run again.";
export const STOPPED_TEXT = "The app stopped before it was finished.";
export const OUT_OF_MEMORY_TEXT = "The GPU ran out of memory.";
// What may help when a video render ran out of the card's memory. Never promised: it also depends on what else uses the
// card, and at 768x448 on a 12 GiB cap the peak was in encoding the words, where 20 s took no more than 5 s (W64).
const CLOSE_PROGRAMS = "Close other programs that use the GPU";
const SEGMENT_HELP =
  "A lower Longest segment, or a smaller Render size for a new scene, may also help (Settings > General).";
const OPENING_HELP =
  "In Settings > General, a lower Longest segment may also help. So may a smaller Render size, if you choose the " +
  "image again: Start again keeps this scene's size.";

const JOB_ID = /\be\d{4,}-r\d{6,}-[a-z_]+\b/g;
const EXIT = /\s*\((?:[^()]|\([^()]*\))*\bexit\b(?:[^()]|\([^()]*\))*\)/g; // "(…, exit 15 (0x0000000F))"
const CLASS_PREFIX = /^[A-Z][A-Za-z]*(?:Error|Exception|Failure|Crashed|Timeout|Unavailable|Busy)\s*:\s*/;

/** The first line of an error in plain words: no exception class, job ids or exit codes. */
export function plainError(error: string | null | undefined): string | null {
  const first = (error ?? "").split(/\r?\n/).find((line) => line.trim() !== "")?.trim() ?? "";
  if (!first) return null;
  if (/^WorkerCrashed\b|GPU worker failed during|worker exited/i.test(first)) return CRASH_TEXT;
  if (/^interrupted\b/i.test(first)) return STOPPED_TEXT;
  if (/^WorkerTimeout\b|exceeded \d/i.test(first)) return "The video worker took too long and was stopped.";
  if (/^WorkerUnavailable\b/i.test(first)) return "The video worker could not start.";
  const bare = first.replace(CLASS_PREFIX, "");
  if (/^OOM\b/.test(bare)) return OUT_OF_MEMORY_TEXT;
  // The worker's error code ("INTERNAL:", "BAD_REQUEST:") is for the log, not the page.
  const text = bare.replace(/^[A-Z][A-Z_]{2,}\s*:\s*/, "").replace(JOB_ID, "this segment").replace(EXIT, "").trim();
  const sentence = text.charAt(0).toUpperCase() + text.slice(1);
  const short = sentence.length > 200 ? `${sentence.slice(0, 199)}…` : sentence;
  return /[.!?…]$/.test(short) ? short : `${short}.`;
}

/** What a failed video render was: ``segment`` (a direction, a redo of the latest segment, a preview), ``opening`` (a
 * scene's, which Start again makes again at its own size), or ``fixed`` (a redo of an earlier segment, which keeps its
 * length and size, so no setting can help). */
export type FailedVideo = "segment" | "opening" | "fixed";

/** Whether a video render's error says that it ran out of the card's memory (the worker's own code for it; the image
 * model's failures never carry it). */
export function outOfMemory(error: string | null | undefined): boolean {
  return plainError(error) === OUT_OF_MEMORY_TEXT;
}

/** That a video render ran out of the card's memory, and what the user can try. ``again``: not on a storyboard's card,
 * whose Try again makes the end picture. */
export function outOfMemoryHelp(what: FailedVideo, again = true): string {
  const help = { segment: [SEGMENT_HELP], opening: [OPENING_HELP], fixed: [] }[what];
  return [OUT_OF_MEMORY_TEXT, `${CLOSE_PROGRAMS}${again ? " and try again" : ""}.`, ...help].join(" ");
}

/** A failed revision's error in plain words, with what can be tried (only ``live``, in the current scene, and only when
 * it was not already tried again). */
export function revisionError(r: RevisionView, live: boolean): string | null {
  if (!live || r.queue?.retried_by || !outOfMemory(r.error)) return plainError(r.error);
  return outOfMemoryHelp(r.redo?.mode === "body" ? "fixed" : r.redo || r.kind === "continuation" ? "segment" : "opening");
}

/** A failed preview's error: as the app reports it, but in plain words when it ran out of the card's memory. */
export function previewError(error: string | null): string | null {
  return outOfMemory(error) ? outOfMemoryHelp("segment") : error;
}

/** What the history says about a direction a crash or a stop cut off (null: it was not cut off). */
export function interruptedNote(r: RevisionView): string | null {
  const cause = r.queue?.interrupted;
  if (!cause) return null;
  const what = cause === "crash" ? "The video worker stopped unexpectedly while this was being made" : "The app stopped while this was being made";
  const again = r.queue?.rerun_by ? `; it ran again as #${r.queue.rerun_by}.` : "; it will run again.";
  return `${what}${again}`;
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
