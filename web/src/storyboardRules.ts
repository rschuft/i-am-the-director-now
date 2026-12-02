// Storyboards (post-S13 W42, reworked around the user's tasks in W44): what a beat card says and offers in each state,
// the panel's status line, Make the video and when the panel reads again (pure).
//
// The storyboard exists so the user can plan and check the story cheaply in pictures (an end picture takes seconds),
// then spend video time once, on a plan they have already seen. The fast loop: write what happens -> see the picture it
// ends on -> write the next beat. Every line here states the current fact and what to do next, or says nothing.

import type { SlotView, StateSnapshot } from "./apiState";
import type { BeatView, StoryboardView, Undone } from "./apiStoryboard";
import { canRetry, outOfMemoryHelp } from "./crashRules";
import { failed, TRY_AGAIN, withoutTryAgain } from "./errorWords";
import { jobWords, SWAP_NOTE } from "./keyframeRules";

export const STORYBOARD_TITLE = "Storyboard";
export const MAKE_PICTURE = "Make the end picture";
export const MAKE_VIDEO = "Make the video";
export const MAKE_VIDEO_FROM_HERE = "Make the video from here";
export const UPLOAD_PICTURE = "Upload a picture"; // the keyframe menu's own words for the same source
export const REDO_SEGMENT = "Redo segment"; // the History's own words for the same control
/** The first end picture also loads the image model (no time: it depends on the PC and the card). */
export const LOADING_NOTE = "Loading the image model: the first end picture takes longer than the next ones.";
/** W51: what a beat says while its end picture is made on a small card (the image model loads offloaded: slower). */
export const SLOW_NOTE = "Making the end picture (this card is small, so it takes longer)…";
/** W48b2: the edit's code when the graphics card is too small for the image model even with nothing else on it. */
export const CARD_TOO_SMALL = "card_too_small";

const SENT = new Set(["queued", "rendering"]);
const PENDING = new Set(["waiting", "describing", "making"]);

export interface BeatActions {
  edit: boolean;
  picture: boolean; // its end picture can be made (again)
  duplicate: boolean;
  remove: boolean;
  earlier: boolean;
  later: boolean;
  renderFromHere: boolean;
}

/** What a beat's card offers: a waiting beat can be edited or removed until it starts (not the opening on its way); a
 * beat being made is never changed; a made beat is duplicated to change it; only drafts move, past other drafts; only a
 * beat not yet sent gets new end pictures. */
export function beatActions(beats: BeatView[], index: number, scope: "new" | "scene", full: boolean): BeatActions {
  const beat = beats[index];
  const movable = (b: BeatView | undefined) => b !== undefined && (b.state === "draft" || b.state === "failed");
  const openingOnItsWay = beat.opening && SENT.has(beat.state);
  return {
    edit: !openingOnItsWay && (beat.state === "draft" || beat.state === "failed" || beat.state === "queued"),
    picture: beat.state === "draft" || beat.state === "failed",
    duplicate: !full,
    remove: beat.state !== "rendering" && !openingOnItsWay,
    earlier: movable(beat) && movable(beats[index - 1]),
    later: movable(beat) && movable(beats[index + 1]),
    renderFromHere: scope === "scene" && !SENT.has(beat.state),
  };
}

export function picturePending(beat: BeatView): boolean {
  return beat.picture !== null && PENDING.has(beat.picture.state);
}

/** A beat card's one status line, with the control that fixes it (null: nothing to say). */
export interface CardLine {
  text: string;
  tone: "note" | "busy" | "error";
  action?: "make" | "retry" | "remake" | "undone" | "upload"; // upload: the card's Upload link is the fix (no Try again)
}

export interface VideoProgress {
  revision: number;
  fill: number; // 0..1 of the whole direction
  loading?: boolean;
}

/** About how long is left of a beat's video (an estimate from the measured time per 10 s of video at this size). */
export function secondsLeft(progress: VideoProgress, estimate: { seconds_per_10s: number } | null): number | null {
  if (!estimate || progress.loading || progress.fill <= 0) return null;
  return Math.max(1, Math.round(estimate.seconds_per_10s * (1 - Math.min(1, progress.fill))));
}

export function durationText(seconds: number): string {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`;
  const minutes = Math.round(seconds / 30) / 2;
  return `${minutes % 1 === 0 ? minutes.toFixed(0) : minutes.toFixed(1)} min`;
}

/** What can be done while a starting image or a training holds the GPU: wait. ``paused`` is the server's own reason; the
 * server refuses every render, scene start and end picture until it is done. The page says this once, in its pause line
 * (PauseLine.tsx), wherever the user is, and as the title of what is greyed out; so the lines here only say what they
 * know themselves, and name no step that is refused. */
export function pausedNext(paused: string): string {
  return `${paused} Wait for it to finish first.`;
}

// What can be done next about a beat whose video failed, where it can be done (``failedNext``).
const startAgainNext = (view: StoryboardView) =>
  `Press Start again: it makes ${view.start_again?.length ? beatList(view.start_again) : "the opening"} again, as a new scene.`;
// [Retry alone, with the other way too]. In the queue, the changed beat would go behind the waiting ones, which still
// wait for the failed direction: Stop takes back both.
const QUEUE_NEXT = [
  "Retry it in the queue.",
  "Retry it in the queue. To change it instead, press Stop there, then change the beat and make the video again.",
];
const HISTORY_NEXT = ["Retry it in History.", "Retry it in History, or change the beat and make the video again."];
const AGAIN_NEXT = "Make the video again (you can change the beat first).";
const NO_ROOM_NEXT = "The queue has too little room now: remove directions there, then make the video again.";

/** Whether the beat's video is the failed direction that holds the queue (its Retry is there, and in History too). */
function holdsQueue(beat: BeatView, snapshot: StateSnapshot | null): boolean {
  const held = snapshot?.queue?.held ?? null;
  return beat.state === "failed" && held !== null && held.revision === beat.revision;
}

/** The next step for a beat whose video failed: only one that exists now, named where it is. While rendering is paused
 * the server refuses them all, so there is none (""). A failed opening and the beats it took down with it are made again by Start again (the server says which, W66). Retry is where it is offered (:func:`canRetry`, the History's rule):
 * in the queue when the beat holds it, else in History. Offered nowhere (other directions wait, another one holds the
 * queue): Make the video sends the failed beat again, when the queue has room for what it sends. While something else
 * keeps Make the video greyed out (another beat has no words yet), that comes first, or only the Retry is named. */
export function failedNext(beat: BeatView, view: StoryboardView, snapshot: StateSnapshot | null): string {
  if (snapshot?.renders_paused) return "";
  if (beat.opening || !view.can_render) return startAgainNext(view);
  const record = snapshot?.revisions.find((r) => r.revision === beat.revision);
  const blocked = makeVideoBlocked(view);
  if (record && canRetry(record, snapshot)) return (holdsQueue(beat, snapshot) ? QUEUE_NEXT : HISTORY_NEXT)[blocked ? 0 : 1];
  if (blocked) return `${blocked} Then make the video again.`;
  const queue = snapshot?.queue;
  return queue && toSend(view).length > queue.max - queue.count ? NO_ROOM_NEXT : AGAIN_NEXT;
}

export function beatLine(beat: BeatView, view: StoryboardView, progress: VideoProgress | null = null, snapshot: StateSnapshot | null = null): CardLine | null {
  if (beat.state === "rendering") {
    if (progress && progress.revision === beat.revision) {
      if (progress.loading) return { text: "Video being made: the video model is loading first.", tone: "busy" };
      const left = secondsLeft(progress, view.video_estimate);
      if (left !== null) return { text: `Video being made: about ${durationText(left)} left.`, tone: "busy" };
    }
    return { text: "Video being made.", tone: "busy" };
  }
  if (beat.state === "queued") return { text: "In the video queue.", tone: "busy" };
  if (beat.state === "done") return { text: "Video made.", tone: "note" };
  const paused = snapshot?.renders_paused ?? null; // no end picture and no video can be started now
  if (beat.state === "failed") {
    const why = beat.out_of_memory ? `The video failed. ${outOfMemoryHelp(beat.opening ? "opening" : "segment", false)}` : failed("The video failed", beat.note, "");
    return { text: paused ? withoutTryAgain(why) : `${why} ${failedNext(beat, view, snapshot)}`, tone: "error" };
  }
  const picture = beat.picture;
  if (picture && picture.state === "waiting" && picture.after !== null) return { text: `Waits for beat ${picture.after}'s end picture.`, tone: "busy" };
  if (picture && picture.state === "describing") return { text: "The director is writing how this beat ends…", tone: "busy" };
  if (picture && (picture.state === "making" || picture.state === "waiting")) {
    if (picture.unloading) return { text: jobWords({ state: "unloading" }), tone: "busy" };
    const text = picture.slow ? SLOW_NOTE : picture.loading ? LOADING_NOTE : "Making the end picture…";
    return { text: picture.swapped ? `${text} ${SWAP_NOTE}` : text, tone: "busy" };
  }
  if (!beat.text.trim()) return { text: "No words yet: write what happens in this beat.", tone: "note" };
  if (picture && picture.state === "failed" && picture.error_code === CARD_TOO_SMALL && picture.error) {
    return { text: `${picture.error.charAt(0).toUpperCase()}${picture.error.slice(1)}.`, tone: "error", action: "upload" };
  }
  if (picture && picture.state === "failed") {
    const why = failed("The end picture failed", picture.error, TRY_AGAIN);
    return { text: paused ? withoutTryAgain(why) : why, tone: "error", action: "retry" };
  }
  if (beat.note) return { text: paused ? beat.note : `${beat.note} Make the video again when the story is ready.`, tone: "note" };
  // W86: an undone end picture (never stored: by lineage) is made again by one action, Remake.
  if (beat.undone) return { text: paused ? `${UNDONE_LINES[beat.undone]}.` : `${UNDONE_LINES[beat.undone]}: ${REMAKE_NEXT}`, tone: "error", action: "undone" };
  if (beat.stale) return { text: `${staleText(beat.stale)}: ${paused ? "keep it, or remake it later." : "remake it, or keep it."}`, tone: "note", action: "remake" };
  if (!beat.keyframe) {
    if (view.pictures_available) return { text: `${view.pictures_available} Without one, the video ends wherever the video model takes it.`, tone: "note" };
    if (paused) return { text: "No end picture.", tone: "note", action: "make" };
    return { text: "No end picture: make one, or the video ends wherever the video model takes it.", tone: "note", action: "make" };
  }
  return null;
}

/** W86: why an end picture is undone, as its card says it. */
export const UNDONE_LINES: Record<Undone, string> = {
  unfinished: "Its end picture was not finished",
  file: "Its end picture's file is missing or changed",
  source: "Its end picture was made from a picture that is gone",
};
/** W86: what Remake does (a new seed, with the image model chosen now; never by itself). */
export const REMAKE_NEXT = "remake it, or the video ends wherever the video model takes it.";
export const REMAKE_TITLE = "Make it again from what the beat starts from now: a new seed, with the image model chosen now";

/** What a marked end picture was made from, and what it follows now. */
export function staleText(stale: NonNullable<BeatView["stale"]>): string {
  const { beat, source, from_beat: fromBeat, from_start: fromStart } = stale;
  if (source === "beat" && beat !== null && fromBeat === beat) return `Made from beat ${beat}'s earlier end picture`;
  if (source === "beat" && beat !== null && fromBeat !== null) return `Made from beat ${fromBeat}'s end picture, but it follows beat ${beat} now`;
  if (source === "beat" && beat !== null && fromStart) return `Made from the starting picture, but it follows beat ${beat} now`;
  if (source === "start" && fromBeat !== null) return `Made from beat ${fromBeat}'s end picture, but it follows the starting picture now`;
  if (source === "start") return "Made from an earlier starting picture";
  return "Made from a picture that is no longer in the storyboard";
}

/** The "Ends on" line's note: why the words describe the end picture (null: the director's or the user's own). */
export function endNote(beat: BeatView): string | null {
  const end = beat.end;
  if (!end) return null;
  if (end.origin === "words" && end.failure) return `The director wrote no description this time (${end.failure}): your words describe the end picture.`;
  if (end.origin === "words") return "Director off: your words describe the end picture.";
  if (!end.current) return "Written for the beat's earlier words.";
  return null;
}

/** Where the picture history stands: the current picture's place (1-based) and how many there are. */
export function historyPlace(beat: BeatView): { at: number; of: number } | null {
  if (beat.pictures.length < 2) return null;
  const at = beat.pictures.findIndex((p) => p.current);
  return { at: at < 0 ? beat.pictures.length : at + 1, of: beat.pictures.length };
}

export function beatList(numbers: number[]): string {
  if (numbers.length === 1) return `beat ${numbers[0]}`;
  const run = numbers.every((n, i) => i === 0 || n === numbers[i - 1] + 1);
  if (run) return `beats ${numbers[0]}–${numbers[numbers.length - 1]}`;
  return `beats ${numbers.slice(0, -1).join(", ")} and ${numbers[numbers.length - 1]}`;
}

/** The beats Make the video sends (1-based). */
export function toSend(view: StoryboardView): number[] {
  if (view.scope === "new") return view.beats.map((b) => b.index);
  return view.beats.filter((b) => view.render_all.includes(b.id)).map((b) => b.index);
}

/** The Make the video button's words (how many beats it sends to the video model). */
export function makeVideoLabel(view: StoryboardView): string {
  const n = toSend(view).length;
  if (n === 0) return MAKE_VIDEO;
  return `${MAKE_VIDEO} (${n} ${n === 1 ? "beat" : "beats"})`;
}

/** Why Make the video cannot run now (null: it can): the specific fact and what to do. ``paused``: why rendering is
 * paused. */
export function makeVideoBlocked(view: StoryboardView, paused: string | null = null): string | null {
  if (view.beats.length === 0) return "Write the first beat first.";
  if (paused) return pausedNext(paused);
  if (view.scope === "new") {
    if (!view.start) return "Choose the starting picture first.";
    if (view.start.other_size) return `The starting picture is ${view.start.width}x${view.start.height}: use it again at the next scene's size.`;
  } else if (!view.can_render) return "The scene's opening failed: start it again first.";
  else if (view.render_all.length === 0) {
    // W47s: what to do as well. Stop (the queue's) takes back only the beats that wait; one being made finishes.
    const rendering = view.beats.find((b) => b.state === "rendering");
    const queued = view.beats.find((b) => b.state === "queued");
    if (queued) return `Beat ${(rendering ?? queued).index} is already on its way to the video model: wait for it, or Stop the queue to change the beats that wait.`;
    if (rendering) return `Beat ${rendering.index}'s video is being made: wait for it.`;
    return "Every beat's video is made: write a new beat to continue.";
  }
  const sending = new Set(toSend(view));
  const beats = view.beats.filter((b) => sending.has(b.index));
  const pending = beats.find(picturePending);
  if (pending) return `Beat ${pending.index}'s end picture is being made: wait for it.`;
  const empty = beats.find((b) => !b.text.trim());
  if (empty) return `Beat ${empty.index} has no words yet: write what happens.`;
  return null; // W86 (ruling C1): an undone end picture does not hold Make the video back: its confirmation names it
}

/** Every beat it sends has its end picture: Make the video is then the panel's primary action. */
export function makeVideoReady(view: StoryboardView, paused: string | null = null): boolean {
  const sending = new Set(toSend(view));
  return makeVideoBlocked(view, paused) === null && view.beats.filter((b) => sending.has(b.index)).every((b) => b.keyframe !== null);
}

/** The beats a confirmed Make the video sends (1-based): all it sends, or those from beat ``from`` on. */
function sending(view: StoryboardView, from: number | null): number[] {
  return from === null ? toSend(view) : view.beats.filter((b) => b.index >= from && !SENT.has(b.state)).map((b) => b.index);
}

/** W86 (ruling C1): the beats it sends whose end picture is undone (1-based): they go without one when the user goes on. */
export function undoneToSend(view: StoryboardView, from: number | null = null): number[] {
  const numbers = sending(view, from);
  return view.beats.filter((b) => numbers.includes(b.index) && b.undone).map((b) => b.index);
}

/** The one-line confirmation before anything goes to the video model: what starts, and about how long it takes. W86
 * (ruling C1): it names the beats whose end picture is undone (for any reason): Not yet goes back to remake them, Make
 * the video makes them without one. */
export function makeVideoConfirm(view: StoryboardView, from: number | null = null): string {
  const numbers = sending(view, from);
  const per = view.video_estimate?.seconds_per_10s ?? null;
  const time = per !== null ? ` The video model takes about ${durationText(per)} per 10 s of video on this PC.` : "";
  const undone = undoneToSend(view, from);
  const bare = view.beats.filter((b) => numbers.includes(b.index) && !b.keyframe && !b.undone).map((b) => b.index);
  const note = bare.length ? ` ${bare.length === 1 ? `Beat ${bare[0]} has` : `${beatList(bare).replace(/^b/, "B")} have`} no end picture: the video ends wherever the video model takes it.` : "";
  const it = undone.length === 1 ? "it" : "them";
  const gone = undone.length
    ? ` ${undone.length === 1 ? `Beat ${undone[0]}'s end picture is` : `The end pictures of ${beatList(undone)} are`} not done: go back to remake ${it}, or make the video without ${it}.`
    : "";
  return `Make the video of ${beatList(numbers)}, in order?${time}${note}${gone}`;
}

/** The panel's status line: the one fact that matters now and what to do, or nothing (Make the video speaks). */
export function boardStatus(view: StoryboardView, snapshot: StateSnapshot | null = null): string | null {
  const beats = view.beats;
  const paused = snapshot?.renders_paused ?? null;
  const videoFailed = (b: BeatView) => `Beat ${b.index}'s video failed. ${failedNext(b, view, snapshot)}`.trimEnd();
  const pending = beats.filter(picturePending);
  if (pending.length) {
    const first = pending[0];
    return pending.length > 1
      ? `Beat ${first.index}'s end picture is being made; beat ${pending[1].index}'s waits.`
      : `Beat ${first.index}'s end picture is being made.`;
  }
  const rendering = beats.find((b) => b.state === "rendering");
  const queued = beats.filter((b) => b.state === "queued");
  if (rendering) return queued.length ? `Beat ${rendering.index}'s video is being made; ${beatList(queued.map((b) => b.index))} ${queued.length === 1 ? "waits" : "wait"}.` : `Beat ${rendering.index}'s video is being made.`;
  // The beats behind the one that holds the queue wait until it is retried or removed.
  const holder = view.can_render ? beats.find((b) => holdsQueue(b, snapshot)) : undefined;
  if (holder) return videoFailed(holder);
  if (queued.length) return `${beatList(queued.map((b) => b.index)).replace(/^b/, "B")} ${queued.length === 1 ? "waits" : "wait"} in the video queue.`;
  const failedPicture = beats.find((b) => b.picture?.state === "failed");
  if (failedPicture) return `Beat ${failedPicture.index}'s end picture failed${paused ? "." : ": try again on its card."}`;
  const failedVideo = beats.find((b) => b.state === "failed");
  if (failedVideo) return videoFailed(failedVideo);
  const empty = beats.find((b) => !b.text.trim() && (b.state === "draft" || b.state === "failed"));
  if (empty) return `Beat ${empty.index} has no words yet: write what happens on its card.`;
  const stale = beats.find((b) => b.stale && (b.state === "draft" || b.state === "failed"));
  if (stale) return `Beat ${stale.index}'s end picture was made from an earlier picture: ${paused ? "keep it on its card, or remake it later." : "remake it or keep it on its card."}`;
  const undone = beats.find((b) => b.undone && (b.state === "draft" || b.state === "failed"));
  if (undone) return `Beat ${undone.index}: ${UNDONE_LINES[undone.undone!].charAt(0).toLowerCase()}${UNDONE_LINES[undone.undone!].slice(1)}${paused ? "." : ": remake it on its card."}`;
  if (beats.length > 0 && beats.every((b) => b.state === "done")) return "Every beat's video is made: write a new beat to continue the story.";
  return null;
}

/** W47s: the segment a made beat's video is (its revision is one of the slot's takes), for its card's Redo; null when
 * the beat is not made or the scene's takes do not list it. */
export function beatSlot(beat: BeatView, takes: SlotView[] | undefined | null): SlotView | null {
  if (beat.state !== "done" || beat.revision === null || !takes) return null;
  return takes.find((s) => s.slot === beat.revision || s.takes.some((t) => t.revision === beat.revision)) ?? null;
}

/** Why a beat's Delete is greyed out (null: it is not, or nothing needs saying). */
export function deleteBlocked(beat: BeatView): string | null {
  if (beat.state === "rendering") return "Its video is being made: delete the beat when its video is made.";
  if (beat.opening && beat.state === "queued") return "It opens the scene and is on its way to the video model: delete it when its video is made.";
  return null;
}

/** Why Clear the storyboard is greyed out while beats are on their way (null: it is not). */
export function clearBlocked(view: StoryboardView): string | null {
  const sent = view.beats.find((b) => SENT.has(b.state));
  if (!sent) return null;
  return `Beat ${sent.index} is on its way to the video model: clear the storyboard when its video is made.`;
}

/** Why the new-beat box cannot take words (null: it can). */
export function composerBlocked(view: StoryboardView): string | null {
  if (view.beats.length >= view.max_beats) return `A storyboard has at most ${view.max_beats} beats: make the video of these first.`;
  if (view.scope === "new" && !view.start) return "Choose a starting image above first: beat 1 starts from it.";
  return null;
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
