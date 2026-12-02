// What the main screen shows at each moment (pure; W6, the Owner: "Clarity and brevity often go hand in hand").
//
// Without a scene there is nothing to direct: the direction bar is not shown and the starting-image panel is the one
// place for the director switch; with a scene the bar has it. A scene whose opening failed says why in plain words
// and offers "Start again" (a new scene from the same image, words and settings; the failed scene stays failed).

import type { StartAgainBoard, StateSnapshot } from "./api";
import { outOfMemoryError } from "./crashRules";
import { plainError } from "./errorWords";
import { beatList } from "./storyboardRules";

const START_AGAIN_TEXT = "Start again";
const START_AGAIN_HINT = "A new scene from the same image, words and settings.";
const OTHER_IMAGE = "Or choose another image below";
export const FAILED_PREVIEW_NOTE = "The opening was not made.";
export const NEW_SCENE_LABEL = "New scene";
const OPENING_NOT_MADE = "It could not be made. If Start again fails too, restart the app.";

/** The direction bar is shown when there is a scene to direct, or an earlier scene on screen (it says why not). */
export function showsDirectionBar(hasScene: boolean, viewing: boolean): boolean {
  return hasScene || viewing;
}

/** The starting-image panel has its own director switch only while the direction bar (which has one) is not shown:
 * one switch on screen at a time. */
export function seedShowsDirector(barShown: boolean): boolean {
  return !barShown;
}

/** W66: the button names the beats it sends to the video model, as Make the video does (without a storyboard, or with
 * none of its beats to send, it stays as it is). */
export function startAgainLabel(board: StartAgainBoard | null): string {
  const n = board?.beats.length ?? 0;
  return n === 0 ? START_AGAIN_TEXT : `${START_AGAIN_TEXT} (${n} ${n === 1 ? "beat" : "beats"})`;
}

/** W66: what happens to the storyboard, beat by beat, and what choosing another image does with it. */
export function startAgainHint(board: StartAgainBoard | null): string {
  if (!board) return `${START_AGAIN_HINT} ${OTHER_IMAGE}.`;
  const are = (beats: number[], one: string, more: string) =>
    beats.length ? ` ${beatList(beats).replace(/^b/, "B")} ${beats.length === 1 ? one : more}.` : "";
  const blocked = board.blocked ? ` Beat ${board.blocked.beat} is not sent: ${board.blocked.reason}.` : "";
  const planned = are(board.planned.filter((n) => n !== board.blocked?.beat), "stays planned", "stay planned");
  // W86 (ruling C1): a beat whose end picture is undone is sent without it (remake it on its card first to keep one).
  const bare = are(board.bare ?? [], "goes without its end picture, which is not done", "go without their end pictures, which are not done");
  return (
    `${START_AGAIN_HINT.slice(0, -1)}, with its storyboard.` +
    `${are(board.beats, "is sent to the video model", "are sent to the video model, in order")}${bare}${blocked}${planned}` +
    ` ${OTHER_IMAGE}: the storyboard then stays with this scene.`
  );
}

export interface FailedOpeningView {
  revision: number | null;
  reason: string;
}

/** The current scene's failed opening, in plain words (null: its opening did not fail). */
export function failedOpening(s: StateSnapshot | null | undefined): FailedOpeningView | null {
  if (!s || s.epoch_status !== "failed") return null;
  const opening = s.revisions.find((r) => r.epoch === s.epoch && r.kind !== "continuation" && r.status === "failed");
  const said = opening ? (outOfMemoryError(opening) ?? plainError(opening.error_text)) : plainError(s.last_error_text);
  // While rendering is paused Start again is refused: nothing then says to press it.
  return { revision: opening?.revision ?? null, reason: said ?? (s.renders_paused ? "It could not be made." : OPENING_NOT_MADE) };
}
