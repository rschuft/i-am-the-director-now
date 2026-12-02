// W83 (ADR 0032): continuing another scene, pure helpers. The user's task: "I am directing scene 5 and want to add to
// scene 3." They watch scene 3 (the scene list's Watch, or the History's), and the scene on screen offers one obvious
// next action, "Continue this scene". The server says whether it can be continued (and the specific fact when not) and
// what would stop or is gone; a confirmation appears only when something does, one sentence each. These helpers only
// word what the server decided.

import type { ContinueView, SceneSummary } from "./apiTimeline";

/** The button on the scene on screen that makes it the one being directed. */
export function continueLabel(epoch: number): string {
  return `Continue Scene ${epoch}`;
}

/** Why the scene on screen cannot be continued (null: it can, or it is the current one). */
export function continueBlocked(scene: Pick<SceneSummary, "continue">): string | null {
  const offer = scene.continue;
  return offer && !offer.can ? offer.why : null;
}

/** Whether continuing needs the user's yes first: only when something stops or is gone. */
export function needsConfirmation(view: ContinueView): boolean {
  return view.can && view.notes.length > 0;
}

/** The banner's line over another scene on screen: which scene the directions go to now. */
export function watchingText(current: number | null): string {
  if (current === null || current <= 0) {
    return "You can watch it, play it from any segment and export it. Continue it to direct it again.";
  }
  return `New directions go to Scene ${current}, the scene you are directing. Continue this one to direct it instead.`;
}

/** The current scene's segments whose video the media cap removed (a scene continued after part of it was
 * reclaimed): the player skips them. Null: none. */
export function removedText(count: number | null | undefined): string | null {
  if (!count || count <= 0) return null;
  return count === 1
    ? "1 segment of this scene was removed to save space; it cannot be played."
    : `${count} segments of this scene were removed to save space; they cannot be played.`;
}
