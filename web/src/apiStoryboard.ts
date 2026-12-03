// Storyboards (post-S13 W42): the beats of the next new scene and of the current scene, making their video and the tips
// setting. W44: each beat's end picture, made when its words are confirmed (the director's "Ends on" description), its
// picture history, Undo of a delete.

import { call, JSON_HEADERS } from "./apiCore";
import type { KeyframeView } from "./apiKeyframes";

/** W86: why a prepared picture is undone: asked for and never finished, its own file missing, changed or of another
 * size, or made from a picture (or a segment's frame) that is gone. */
export type Undone = "unfinished" | "file" | "source";
import type { QueueView } from "./apiScene";

export type StoryboardScope = "new" | "scene";
export type BeatState = "draft" | "queued" | "rendering" | "done" | "failed";

/** A picture an image-model edit of a beat's keyframe can start from (the default first). */
export interface EditSource {
  id: string; // "keyframe:<id>" | "start" | "last" | "frame"
  base: "keyframe" | "last" | "start" | "frame";
  keyframe: string | null;
  label: string;
}

/** Where a video-model preview of a beat starts (approximate: not the real start). */
export interface PreviewFrom {
  from_keyframe: string | null;
  approximate: boolean;
  label: string;
}

/** W44: who wrote a beat's "Ends on": the director, the user, or the words themselves (the director off). */
export type EndOrigin = "director" | "user" | "words";

export interface BeatEnd {
  text: string;
  origin: EndOrigin;
  failure: string | null; // why the director's description is missing (the words were used)
  current: boolean; // written for the beat's words as they are now
}

/** W44: a beat's end picture while it is made. */
export interface PictureState {
  state: "waiting" | "describing" | "making" | "made" | "failed";
  after: number | null; // the earlier beat whose picture it waits for
  loading: boolean; // the image model was not loaded yet
  slow?: boolean; // W51: the image model loads offloaded (a small card): the picture takes longer
  swapped?: boolean; // ADR 0031: the video model is unloaded for this picture and loads again for the next segment
  unloading?: boolean; // ... and is being unloaded right now (the picture starts when it is gone)
  error: string | null;
  error_code?: string | null; // W48b2: "card_too_small" (the graphics card is too small for the image model)
}

/** W44: what a beat (or the next beat) starts from in the storyboard. */
export interface StartsFrom {
  label: string | null;
  url: string | null;
  beat: number | null;
}

export interface BeatView {
  id: string;
  index: number;
  text: string;
  keyframe: KeyframeView | null;
  keyframe_missing: boolean;
  keyframe_other_size: boolean;
  state: BeatState;
  state_label: string;
  note: string | null; // why it is a draft again, or what the page may say of its failed video (null: only that it failed)
  out_of_memory?: boolean; // its video ran out of the card's memory
  revision: number | null;
  job_id: string | null;
  segment: string | null; // the History segment a done beat made
  opening: boolean;
  direct: boolean | null;
  edit_sources: EditSource[];
  edit_default: string | null;
  preview_from: PreviewFrom;
  end: BeatEnd | null;
  pictures: (KeyframeView & { current: boolean })[];
  picture: PictureState | null;
  starts_from: StartsFrom;
  // W44: its end picture was made from a picture it no longer follows: ``beat`` the beat it follows now (null: the
  // starting picture or nothing), ``from_beat`` the beat whose picture it was made from (null: none in the storyboard).
  stale: { beat: number | null; source: "beat" | "start" | "gone"; from_beat: number | null; from_start: boolean } | null;
  // W86: why its end picture is undone (never stored): not finished, its own file, or the picture it was made from.
  undone?: Undone | null;
}

export interface StoryboardView {
  scope: StoryboardScope;
  key: string;
  epoch: number | null;
  size: { width: number; height: number };
  start: (KeyframeView & { other_size: boolean; undone?: Undone | null }) | null;
  beats: BeatView[];
  max_beats: number;
  render_all: string[];
  can_render: boolean;
  sent: boolean;
  start_again?: number[]; // the beats Start again sends (the scene's opening failed)
  suggest: boolean;
  queued?: number[];
  queue?: QueueView;
  next_starts_from: StartsFrom;
  deleted: { id: string; index: number; text: string } | null;
  pictures_available: string | null; // why end pictures cannot be made (null: they can)
  describes: boolean; // the director writes "Ends on"
  video_estimate: { seconds_per_10s: number } | null;
}

export interface Suggestion {
  text: string | null;
  failure: string | null;
  from: string;
}

export function fetchStoryboard(scope: StoryboardScope): Promise<StoryboardView> {
  return call<StoryboardView>(`/api/storyboard?scope=${scope}`);
}

function post<T>(url: string, body: unknown, method = "POST"): Promise<T> {
  return call<T>(url, { method, body: JSON.stringify(body), headers: JSON_HEADERS });
}

export function addBeat(scope: StoryboardScope, text: string, keyframe: string | null, after: string | null = null): Promise<StoryboardView> {
  return post("/api/storyboard/beats", { scope, text, keyframe, ...(after ? { after } : {}) });
}

export function patchBeat(scope: StoryboardScope, id: string, change: { text?: string; keyframe?: string | null; keep_picture?: boolean }): Promise<StoryboardView> {
  return post(`/api/storyboard/beats/${encodeURIComponent(id)}`, { scope, ...change }, "PATCH");
}

/** W44: make the beat's end picture (``end``: the user's own "Ends on"; none: the director writes it from the words).
 * ``cast`` (#28, the next new scene's storyboard): the seed panel's actors, whose picture LoRAs the picture uses. */
export function makePicture(scope: StoryboardScope, id: string, direct: boolean, end: string | null = null, download: boolean | null = null, again = false, cast: string[] | null = null): Promise<StoryboardView> {
  return post(`/api/storyboard/beats/${encodeURIComponent(id)}/picture`, { scope, direct, ...(end !== null ? { end } : {}), ...(again ? { again } : {}), ...(download !== null ? { download } : {}), ...(scope === "new" && cast && cast.length > 0 ? { cast } : {}) });
}

/** W44: Undo of the last Delete. */
export function restoreBeat(scope: StoryboardScope, id: string): Promise<StoryboardView> {
  return post(`/api/storyboard/beats/${encodeURIComponent(id)}/restore`, { scope });
}

export function duplicateBeat(scope: StoryboardScope, id: string): Promise<StoryboardView> {
  return post(`/api/storyboard/beats/${encodeURIComponent(id)}/duplicate`, { scope });
}

export function deleteBeat(scope: StoryboardScope, id: string): Promise<StoryboardView> {
  return post(`/api/storyboard/beats/${encodeURIComponent(id)}/delete`, { scope });
}

export function moveBeat(scope: StoryboardScope, id: string, delta: -1 | 1): Promise<StoryboardView> {
  return post(`/api/storyboard/beats/${encodeURIComponent(id)}/move`, { scope, delta });
}

export function suggestMovement(scope: StoryboardScope, id: string): Promise<Suggestion> {
  return post(`/api/storyboard/beats/${encodeURIComponent(id)}/suggest`, { scope });
}

export function clearStoryboard(scope: StoryboardScope): Promise<StoryboardView> {
  return post("/api/storyboard/clear", { scope });
}

/** W86: Remove the new scene's starting picture (also the kept Fit / Generate picture of the starting-image panel). */
export function removeStoryboardStart(): Promise<StoryboardView> {
  return post("/api/storyboard/start/remove", {});
}

/** The new scene's starting picture: the seed panel's file (with its crop) or its Fit / Generate result. */
export function putStoryboardStart(picture: { file: File | null; frame: unknown; startImage: string | null }): Promise<StoryboardView> {
  const form = new FormData();
  if (picture.startImage) form.append("start_image", picture.startImage);
  else if (picture.file) {
    form.append("image", picture.file, picture.file.name || "image");
    if (picture.frame) form.append("frame", JSON.stringify(picture.frame));
  }
  return call<StoryboardView>("/api/storyboard/start", { method: "PUT", body: form });
}

/** Make the video (``start`` null: every beat not made or on its way) or Make the video from here, of the current
 * scene's storyboard. ``withoutUndone`` (W86, ruling C1): the user went on: beats whose end picture is undone are made
 * without one. */
export function renderStoryboard(start: string | null, direct: boolean, download: boolean | null = null, withoutUndone = false): Promise<StoryboardView> {
  return post("/api/storyboard/render", {
    ...(start ? { start } : {}),
    direct,
    ...(download !== null ? { download } : {}),
    ...(withoutUndone ? { without_undone: true } : {}),
  });
}

// --- Show tips (Settings > General) -------------------------------------------------------------------------

export interface TipsSetting {
  shown: boolean;
  default: boolean;
}

export function fetchTips(): Promise<TipsSetting> {
  return call<TipsSetting>("/api/settings/tips");
}

export function putTips(shown: boolean): Promise<TipsSetting> {
  return post("/api/settings/tips", { shown }, "PUT");
}
