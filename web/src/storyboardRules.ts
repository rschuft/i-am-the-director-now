// Storyboards (post-S13 W42): what a beat card offers in each state, the panel's words and when it reads again (pure).
//
// The Owner, 2026-11-29: "I would make any required keyframes, approve them along with the text for what should happen
// between them, as a single action." A storyboard is that, ahead of time: beats (words + an optional end keyframe) that
// Render all sends into the direction queue in order.

import type { BeatState, BeatView, StoryboardView } from "./apiStoryboard";

export const STORYBOARD_TITLE = "Storyboard";
export const STATE_WORDS: Record<BeatState, string> = {
  draft: "Draft",
  queued: "Queued",
  rendering: "Rendering",
  done: "Done",
  failed: "Failed",
};

const SENT: BeatState[] = ["queued", "rendering"];

export interface BeatActions {
  edit: boolean;
  duplicate: boolean;
  remove: boolean;
  earlier: boolean;
  later: boolean;
  renderFromHere: boolean;
}

/** What a beat's card offers: a waiting beat can be edited or removed until it starts (not the opening on its way); a
 * beat being made is never changed; a made beat is duplicated to change it; only drafts move, past other drafts. */
export function beatActions(beats: BeatView[], index: number, scope: "new" | "scene", full: boolean): BeatActions {
  const beat = beats[index];
  const movable = (b: BeatView | undefined) => b !== undefined && (b.state === "draft" || b.state === "failed");
  const openingOnItsWay = beat.opening && SENT.includes(beat.state);
  return {
    edit: !openingOnItsWay && (beat.state === "draft" || beat.state === "failed" || beat.state === "queued"),
    duplicate: !full,
    remove: beat.state !== "rendering" && !openingOnItsWay,
    earlier: movable(beat) && movable(beats[index - 1]),
    later: movable(beat) && movable(beats[index + 1]),
    renderFromHere: scope === "scene" && !SENT.includes(beat.state),
  };
}

/** The Render all button's words (how many beats it sends). */
export function renderAllLabel(view: StoryboardView): string {
  const n = view.scope === "new" ? view.beats.length : view.render_all.length;
  if (n === 0) return "Render all";
  return `Render all (${n} ${n === 1 ? "beat" : "beats"})`;
}

/** Why Render all cannot run now (null: it can). */
export function renderAllBlocked(view: StoryboardView): string | null {
  if (view.beats.length === 0) return "Add a beat first.";
  if (view.scope === "new") {
    if (!view.start) return "Choose the starting picture first.";
    if (view.start.other_size) return `The starting picture is ${view.start.width}x${view.start.height}: set it again at the next scene's size.`;
  } else if (!view.can_render) return "The scene's opening failed: start it again first.";
  else if (view.render_all.length === 0) return "Every beat is waiting, being made or done.";
  const empty = view.beats.find((b) => !b.text.trim() && (view.scope === "new" || b.state === "draft" || b.state === "failed"));
  if (empty) return `Beat ${empty.index} has no words yet.`;
  const other = view.beats.find((b) => b.keyframe_other_size || b.keyframe_missing);
  if (other) return `Beat ${other.index}'s keyframe must be set again (${other.keyframe_missing ? "it is gone" : "another size"}).`;
  return null;
}

/** The card's line under the words: no keyframe renders freely. */
export function keyframeLine(beat: BeatView): string {
  if (beat.keyframe_missing) return "Its keyframe is gone: set it again.";
  if (beat.keyframe_other_size) return "Its keyframe is another size: set it again.";
  if (!beat.keyframe) return "No keyframe: it renders freely.";
  return `Ends on its keyframe (${beat.keyframe.source_label}).`;
}

/** What the panel reads again on: the scene, each revision's status and the queue (not every progress tick). */
export function storyboardRefreshKey(snapshot: { epoch: number; revisions: { revision: number; status: string }[]; queue?: { waiting?: { revision: number }[] } } | null): string {
  if (!snapshot) return "";
  const revisions = snapshot.revisions.map((r) => `${r.revision}:${r.status}`).join(",");
  const waiting = (snapshot.queue?.waiting ?? []).map((w) => w.revision).join(",");
  return `${snapshot.epoch}|${revisions}|${waiting}`;
}

/** The beat count beside the title. */
export function beatCount(view: StoryboardView): string {
  return `${view.beats.length}/${view.max_beats} beats`;
}
