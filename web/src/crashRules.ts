// A render cut off by a GPU worker crash or an app stop, Retry, and plain failure words (pure; post-S13 W3).
//
// A render the video worker's crash (or the app's stop) cut off has not failed: the app restarts the worker at once,
// loads the video model and runs the direction again by itself (once). The page says so in plain words; internal ids,
// exit codes and worker log lines stay out of the main text (they are in the history's Details and in the log). A
// direction that really failed holds the queue until Retry or Remove; Retry makes it again, first in line.

import type { GpuRecovery, RevisionView, StateSnapshot } from "./api";

export const CRASH_TEXT = "The video worker stopped unexpectedly.";
export const RESTARTING_TEXT = "The video worker stopped unexpectedly. Restarting it…";
export const LOADING_TEXT = "Loading the video model…";
export const RUNS_AGAIN_TEXT = "Your direction will run again.";
export const STOPPED_TEXT = "The app stopped before it was finished.";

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
  if (/^OOM\b/.test(bare)) return "The GPU ran out of memory.";
  // The worker's error code ("INTERNAL:", "BAD_REQUEST:") is for the log, not the page.
  const text = bare.replace(/^[A-Z][A-Z_]{2,}\s*:\s*/, "").replace(JOB_ID, "this segment").replace(EXIT, "").trim();
  const sentence = text.charAt(0).toUpperCase() + text.slice(1);
  const short = sentence.length > 200 ? `${sentence.slice(0, 199)}…` : sentence;
  return /[.!?…]$/.test(short) ? short : `${short}.`;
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
export function recoveryStatus(recovery: GpuRecovery | null | undefined, rendering: boolean): RecoveryStatus | null {
  if (!recovery) return null;
  const again = recovery.rerun !== null && recovery.rerun !== undefined ? RUNS_AGAIN_TEXT : null;
  if (recovery.phase === "restarting") return { label: RESTARTING_TEXT, tone: "busy", detail: again };
  if (recovery.phase === "failed") {
    return { label: "The video worker could not be restarted", tone: "error", detail: "Restart the app; the log has the details." };
  }
  if (recovery.phase === "loading" && !rendering) return { label: LOADING_TEXT, tone: "busy", detail: again };
  return null;
}

/** "23 s" since ``since`` (epoch milliseconds), for the loading phase. */
export function elapsedText(since: number, now: number): string {
  return `${Math.max(0, Math.floor((now - since) / 1000))} s`;
}
