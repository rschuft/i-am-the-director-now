// Storyboards (post-S13 W42): the beats of the next new scene and of the current scene, Render all and the tips setting.

import { call, JSON_HEADERS } from "./apiCore";
import type { KeyframeView } from "./apiKeyframes";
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

export interface BeatView {
  id: string;
  index: number;
  text: string;
  keyframe: KeyframeView | null;
  keyframe_missing: boolean;
  keyframe_other_size: boolean;
  state: BeatState;
  state_label: string;
  note: string | null;
  revision: number | null;
  job_id: string | null;
  segment: string | null; // the History segment a done beat made
  opening: boolean;
  direct: boolean | null;
  edit_sources: EditSource[];
  edit_default: string | null;
  preview_from: PreviewFrom;
}

export interface StoryboardView {
  scope: StoryboardScope;
  key: string;
  epoch: number | null;
  size: { width: number; height: number };
  start: (KeyframeView & { other_size: boolean }) | null;
  beats: BeatView[];
  max_beats: number;
  render_all: string[];
  can_render: boolean;
  sent: boolean;
  redo_note: string;
  suggest: boolean;
  queued?: number[];
  queue?: QueueView;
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

export function patchBeat(scope: StoryboardScope, id: string, change: { text?: string; keyframe?: string | null }): Promise<StoryboardView> {
  return post(`/api/storyboard/beats/${encodeURIComponent(id)}`, { scope, ...change }, "PATCH");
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

/** Render all (``start`` null) or Render from here of the current scene's storyboard. */
export function renderStoryboard(start: string | null, direct: boolean, download: boolean | null = null): Promise<StoryboardView> {
  return post("/api/storyboard/render", { ...(start ? { start } : {}), direct, ...(download !== null ? { download } : {}) });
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
