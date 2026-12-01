// What the main screen shows at each moment (pure; W6, the Owner: "Clarity and brevity often go hand in hand").
//
// Without a scene there is nothing to direct: the direction bar is not shown and the starting-image panel is the one
// place for the director switch; with a scene the bar has it. A scene whose opening failed says why in plain words
// and offers "Start again" (a new scene from the same image, words and settings; the failed scene stays failed).

import type { StateSnapshot } from "./api";
import { plainError, revisionError } from "./crashRules";

export const START_AGAIN_TEXT = "Start again";
export const START_AGAIN_HINT = "A new scene from the same image, words and settings.";
export const FAILED_PREVIEW_NOTE = "The opening was not made.";
export const NEW_SCENE_LABEL = "New scene";

/** The direction bar is shown when there is a scene to direct, or an earlier scene on screen (it says why not). */
export function showsDirectionBar(hasScene: boolean, viewing: boolean): boolean {
  return hasScene || viewing;
}

/** The starting-image panel has its own director switch only while the direction bar (which has one) is not shown:
 * one switch on screen at a time. */
export function seedShowsDirector(barShown: boolean): boolean {
  return !barShown;
}

export interface FailedOpeningView {
  revision: number | null;
  reason: string;
}

/** The current scene's failed opening, in plain words (null: its opening did not fail). */
export function failedOpening(s: StateSnapshot | null | undefined): FailedOpeningView | null {
  if (!s || s.epoch_status !== "failed") return null;
  const opening = s.revisions.find((r) => r.epoch === s.epoch && r.kind !== "continuation" && r.status === "failed");
  const reason = (opening?.error ? revisionError(opening, true) : plainError(s.last_error)) ?? "It could not be made.";
  return { revision: opening?.revision ?? null, reason };
}
