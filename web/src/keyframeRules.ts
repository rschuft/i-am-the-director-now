// End keyframes (post-S13 W41): the slot's words and the frame picker's arithmetic (pure).
//
// The Owner, 2026-11-29: "I would make any required keyframes, approve them along with the text for what should
// happen between them, as a single action." The slot sits beside the direction's words; one submit sends both.

export type KeyframeSource = "edit" | "generate" | "upload" | "frame";

// W44: one term for the picture a segment ends on, on the direction bar, in the keyframe menu and in the storyboard.
export const KEYFRAME_ADD = "End picture…";
// W41b: the render moves toward the keyframe only as far as the words ask for movement (little movement in them: it stays
// put and the keyframe fades in over the last second), so the slot says so where it is offered.
export const KEYFRAME_TITLE =
  "Optional: the end picture, the picture this segment ends on. It is sent with your words; the video model renders " +
  "toward it. Describe the movement that leads to it in your words: with little movement the video stays put and the " +
  "picture fades in at the end.";

/** W86 (slice 3): why the end-picture place shows nothing it was asked for (null: nothing is undone), and whether
 * Remake can make it again (the place's recorded edit, resolved now). A result not used yet that is undone is only
 * left out. */
export function placeUndone(place: {
  keyframe: unknown;
  result: unknown;
  asked: { description: string } | null;
  undone?: { keyframe: "file" | "source" | null; request: "unfinished" | null } | null;
} | null): { text: string; remake: boolean; error: boolean } | null {
  const undone = place?.undone;
  if (!place || !undone) return null;
  const remake = place.asked !== null && place.asked.description.trim() !== "";
  const next = remake ? ": remake it, or choose another." : ": choose another.";
  if (undone.keyframe === "file") return { text: `The end picture's file is missing or changed${next}`, remake, error: true };
  if (undone.keyframe === "source") return { text: `The end picture was made from a picture that is gone${next}`, remake, error: true };
  if (undone.request === "unfinished" && place.keyframe === null && place.result === null) {
    return { text: `The end picture you asked for was not finished${next}`, remake, error: false }; // a note: nothing broke
  }
  return null;
}

/** The four ways to set a keyframe, in the menu's order. */
export const SOURCES: { id: KeyframeSource; label: string }[] = [
  { id: "edit", label: "Edit with the image model" },
  { id: "generate", label: "Generate with the image model" },
  { id: "upload", label: "Upload a picture" },
  { id: "frame", label: "Pick a frame" },
];

/** What an edit can start from: the current keyframe (when there is one), the previous segment's last frame (not for a
 * scene about to start), the starting image. */
export function editBases(opening: boolean, hasKeyframe: boolean): { id: string; label: string }[] {
  const out: { id: string; label: string }[] = [];
  if (hasKeyframe) out.push({ id: "keyframe", label: "This end picture" });
  if (!opening) out.push({ id: "last", label: "The last frame so far" });
  out.push({ id: "start", label: "The starting image" });
  return out;
}

/** The frame (0-based) a video's time shows, inside 0..frames-1. */
export function frameAt(timeS: number, fps: number, frames: number): number {
  if (!Number.isFinite(timeS) || fps <= 0 || frames <= 0) return 0;
  return Math.min(frames - 1, Math.max(0, Math.floor(timeS * fps + 1e-6)));
}

/** The time that shows frame ``frame`` (its middle, so a seek lands on it). */
export function timeOf(frame: number, fps: number): number {
  return fps > 0 ? (frame + 0.5) / fps : 0;
}

export interface FrameSourceLike {
  bundle_id: string;
  revision: number | null;
  frames: number;
  fps: number;
}

/** The segments a frame can be picked from (the scene's, oldest first), labelled by their place. */
export function frameChoices(segments: FrameSourceLike[]): { id: string; label: string; frames: number; fps: number }[] {
  return segments.map((s, i) => ({ id: s.bundle_id, label: `Segment ${i + 1}`, frames: s.frames, fps: s.fps }));
}

/** The slot's caption under its thumbnail: how the keyframe was made. */
export function keyframeCaption(k: { source_label: string; made?: { description?: string; frame?: number } } | null): string {
  if (!k) return "";
  if (k.made?.description) return `${k.source_label}: “${k.made.description}”`;
  if (k.made?.frame !== undefined) return `${k.source_label} (frame ${k.made.frame + 1})`;
  return k.source_label;
}

/** The history's words for a revision's keyframe. */
export function historyKeyframeText(k: { source_label: string | null; guided: boolean | null; reason: string | null } | null | undefined): string | null {
  if (!k) return null;
  const how = k.source_label ? `End picture (${k.source_label})` : "End picture";
  if (k.guided === false) return `${how}: not used${k.reason ? ` (${k.reason})` : ""}`;
  return how;
}

/** Whether an edit or preview job has finished (done or failed). */
export function jobFinished(state: string | null | undefined): boolean {
  return state === "done" || state === "failed";
}

/** #88: whether the edit panel's edit is still being made: its job has not ended and the picture it made is not shown
 * (the picture reaches the panel through its place, often before the job's next poll says done: the panel then shows
 * the picture with Redo and Use, never also the job's last line). #149: a picture is the edit's when it names the edit's
 * job (its seed is no identity here: a 63-bit seed is rounded in JavaScript, so two seeds can look the same). */
export function editRunning(job: { id: string; state: string } | null, shown: { made: { job?: string } } | null): boolean {
  if (job === null || jobFinished(job.state)) return false;
  return !(shown !== null && shown.made.job === job.id);
}

export const JOB_WORDS: Record<string, string> = {
  waiting: "Waiting for the GPU…",
  directing: "The director is writing the prompt…",
  unloading: "Unloading the video model for this picture; it loads again for the next segment…",
  editing: "The image model is editing…",
  rendering: "The video model is rendering the preview…",
};

/** W51: what an edit on a small card says while the image model works (it loads offloaded: slower). */
export const SLOW_EDITING = "The image model is editing (this card is small, so it takes longer)…";

/** ADR 0031: what a picture says when the video model was unloaded for it: what happens now and next (no times). */
export const SWAP_NOTE = "The video model is unloaded for it and loads again for the next segment.";

/** The status line of a running edit or preview job. */
export function jobWords(job: { state: string; slow?: boolean; swapped?: boolean }): string {
  const words = job.state === "editing" && job.slow ? SLOW_EDITING : (JOB_WORDS[job.state] ?? "Working…");
  return job.state === "editing" && job.swapped ? `${words} ${SWAP_NOTE}` : words;
}
