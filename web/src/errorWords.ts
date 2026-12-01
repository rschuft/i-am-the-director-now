// The words the page shows for an error (pure).
//
// The app says what the user may read of an error (src/i_am_the_director_now/page_errors.py): its own plain words, or
// nothing when the error is technical. The page shows those words, or says itself what failed and what to do next. An
// error caught in the page is the app's answer (its words), something the page itself says (PageError), or a defect,
// whose own message is never shown: it is in the browser's console.

import { ApiError } from "./apiCore";

/** An error the page throws itself: its message is written for the user. */
export class PageError extends Error {}

export const TRY_AGAIN = "Try again; if it fails again, restart the app.";
export const PAGE_FAILED = "This did not work. Reload the page, then try again.";

// "RuntimeError:", "WorkerJobError: INTERNAL:": labels with nothing said after them.
const ONLY_LABELS = /^(?:[A-Za-z_][\w.]*:\s*)+$/;

function firstLine(text: string | null | undefined): string | null {
  const first = (text ?? "").split(/\r?\n/).find((line) => line.trim() !== "")?.trim() ?? "";
  return /[\p{L}\p{N}]/u.test(first) && !ONLY_LABELS.test(first) ? first : null;
}

/** An error's words as one sentence; null when it has none (never an empty sentence, or one of only punctuation). */
export function plainError(text: string | null | undefined): string | null {
  const first = firstLine(text);
  if (first === null) return null;
  const sentence = first.charAt(0).toUpperCase() + first.slice(1);
  const short = sentence.length > 200 ? `${sentence.slice(0, 199)}…` : sentence;
  return /[.!?…]$/.test(short) ? short : `${short}.`;
}

/** What failed and, when there are any, its words: "The export failed: the disk is full." or "The export failed. Try
 * again." (``next``: what to do when there are none). */
export function failed(what: string, words: string | null | undefined, next: string): string {
  const said = firstLine(words)?.replace(/[.!?…\s]+$/, "");
  return said ? `${what}: ${said}.` : `${what}. ${next}`.trim();
}

/** An error's words without the "try again" the app ends many of them with: while rendering is paused, it would refuse
 * that. What else they say to do stays ("Close other programs, then try again." is "Close other programs."). */
export function withoutTryAgain(words: string): string {
  return words
    .split(/(?<=[.!?…])\s+/)
    .map((sentence) => sentence.replace(/(?:^|[,;:]?\s+(?:(?:and|then)\s+)?)try again\b.*?(?=[.!?…]*$)/i, ""))
    .filter((sentence) => /[\p{L}\p{N}]/u.test(sentence))
    .join(" ");
}

/** The words of an error caught in the page. */
export function errorText(err: unknown): string {
  const said = err instanceof ApiError || err instanceof PageError ? firstLine(err.message) : null;
  if (said === null) console.error(err);
  return said ?? PAGE_FAILED;
}
