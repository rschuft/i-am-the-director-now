// End keyframes (post-S13 W41): the four ways to set one, the video-model preview, and (W86) the end-picture places the
// server keeps them in.

import type { FrameBox } from "./framingRules";
import { call, JSON_HEADERS } from "./apiCore";

/** A keyframe the user set, at the scene's size (a draft until a direction is sent with it). */
export interface KeyframeView {
  id: string;
  source: "edit" | "generate" | "upload" | "frame" | "preview-frame" | "start";
  source_label: string;
  sha256: string;
  width: number;
  height: number;
  url: string;
  made: {
    job?: string; // #149: the edit's job that made it (an edit's picture only)
    description?: string;
    seed?: number; // rounded in JavaScript (63 bits): shown, never compared
    base?: { kind: string; label?: string };
    segment?: string;
    preview?: string;
    frame?: number;
  };
}

/** What a revision's render did with its keyframe (the history's thumbnail). */
export interface RevisionKeyframe {
  source: string | null;
  source_label: string | null;
  guided: boolean | null; // null: it waits (not rendered yet)
  reason: string | null; // why it did not guide the render
  url: string | null; // the keyframe as the render used it
  description: string | null;
  seed: number | null;
}

/** What the keyframe menu can do now. */
export interface KeyframesView {
  edit: { available: boolean; note: string; bases: string[]; base_labels: Record<string, string> };
  generate: { available: boolean; note: string | null };
  upload: { available: boolean };
  frame: { available: boolean };
  preview: { available: boolean; cost: string };
  max_description_chars: number;
}

export interface PreviewResult {
  id: string;
  url: string;
  frames: number;
  fps: number;
  width: number;
  height: number;
  prompt: string;
  cost: string;
  approximate?: boolean; // W42: rendered from a keyframe, not from the real start
  approximate_note?: string | null;
}

/** An edit or a preview while it runs, and what it made. */
export interface KeyframeJob {
  id: string;
  kind: "edit" | "preview";
  state: "waiting" | "directing" | "unloading" | "editing" | "rendering" | "done" | "failed";
  error: string | null;
  out_of_memory?: boolean; // a preview's render ran out of the card's memory
  error_code?: string | null; // W48b2: "card_too_small" (the graphics card is too small for the image model)
  slow?: boolean; // W51: the edit loads the image model offloaded (a small card): it takes longer
  swapped?: boolean; // ADR 0031: the video model is unloaded for this edit and loads again for the next segment
  result: (KeyframeView & Partial<PreviewResult>) | null;
  seed: number | null;
}

/** The starting picture of the scene about to start (an opening's keyframe is made from it). */
export interface SceneToBe {
  file: File | null;
  frame: FrameBox | null;
  startImage: string | null; // a Fit / Generate result instead of the file
  startPicture?: string | null; // W86: the kept starting picture (a Fit / Generate picture the server keeps)
  cast?: string[]; // #28: the actors chosen in the seed panel: the next new scene's pictures use their picture LoRAs
}

/** #28: the seed panel's actors sent with a picture for the next new scene (none chosen: not sent, as before). */
export function seedCast(opening: SceneToBe | null): string[] | null {
  return opening?.cast && opening.cast.length > 0 ? opening.cast : null;
}

/** W86: the last image-model edit asked for a place (the edit panel reopens with it). */
export interface AskedEdit {
  base: "keyframe" | "last" | "start" | "frame";
  description: string;
  keyframe: string | null;
  segment: string | null;
  segment_frame: number | null;
  job: string | null; // the edit's job (this launch only: it may still run)
}

/** W86: an end-picture place the server keeps: the current scene's next direction's ("scene") or the next new scene's
 * opening's ("new"). Nothing of it is the page's: it reads it again after each change. */
export interface EndPicturePlace {
  scope: "scene" | "new";
  epoch: number | null;
  size: { width: number; height: number };
  keyframe: KeyframeView | null; // the picture in use (sent with the words)
  result: KeyframeView | null; // an edit's result not used yet
  asked: AskedEdit | null;
  // W86 (slice 3): which of them is undone (its file), and whether the last request never finished.
  undone?: { keyframe: "file" | "source" | null; result: "file" | "source" | null; request: "unfinished" | null };
}

function withSceneToBe(form: FormData, opening: SceneToBe | null): void {
  if (!opening) return;
  form.append("opening", "true");
  if (opening.startPicture) form.append("start_picture", opening.startPicture);
  else if (opening.startImage) form.append("start_image", opening.startImage);
  else if (opening.file) form.append("image", opening.file, opening.file.name || "image");
  if (opening.frame && !opening.startImage && !opening.startPicture) form.append("frame", JSON.stringify(opening.frame));
}

export function fetchPlace(scope: "scene" | "new"): Promise<EndPicturePlace> {
  return call<EndPicturePlace>(`/api/keyframes/place?scope=${scope}`);
}

/** The place's picture in use becomes ``keyframe`` (its unused result, or the one it has); null: Remove. */
export function putPlace(scope: "scene" | "new", keyframe: string | null): Promise<EndPicturePlace> {
  return call<EndPicturePlace>("/api/keyframes/place", {
    method: "PUT",
    body: JSON.stringify({ scope, keyframe }),
    headers: JSON_HEADERS,
  });
}

/** ``beat`` (W86): the picture is asked from that storyboard beat's card and joins its pictures. */
export function uploadKeyframe(file: File, opening: boolean, beat: string | null = null): Promise<KeyframeView> {
  const form = new FormData();
  form.append("image", file, file.name || "keyframe");
  if (opening) form.append("opening", "true");
  if (beat) form.append("beat", beat);
  return call<KeyframeView>("/api/keyframes/upload", { method: "POST", body: form });
}

export function postKeyframeEdit(
  base: string,
  description: string,
  keyframe: string | null,
  opening: SceneToBe | null,
  download: boolean | null = null,
  located: { segment: string; frame: number } | null = null, // W42: base "frame", a frame of a published segment
  beat: string | null = null,
): Promise<KeyframeJob> {
  const form = new FormData();
  form.append("base", base);
  form.append("description", description);
  if (keyframe) form.append("keyframe", keyframe);
  if (located) {
    form.append("segment", located.segment);
    form.append("segment_frame", String(located.frame));
  }
  if (beat) form.append("beat", beat);
  withSceneToBe(form, opening);
  const cast = seedCast(opening);
  if (cast) form.append("cast", JSON.stringify(cast));
  if (download !== null) form.append("download", download ? "true" : "false");
  return call<KeyframeJob>("/api/keyframes/edit", { method: "POST", body: form });
}

export function postKeyframePreview(
  text: string,
  direct: boolean,
  opening: SceneToBe | null,
  from: { keyframe: string; label: string } | null = null, // W42: from a storyboard keyframe (image-to-video)
): Promise<KeyframeJob> {
  const form = new FormData();
  form.append("text", text);
  if (direct) form.append("direct", "true");
  if (from) {
    form.append("from_keyframe", from.keyframe);
    form.append("from_label", from.label);
    if (opening) form.append("opening", "true");
  } else withSceneToBe(form, opening);
  return call<KeyframeJob>("/api/keyframes/preview", { method: "POST", body: form });
}

export function fetchKeyframeJob(id: string): Promise<KeyframeJob> {
  return call<KeyframeJob>(`/api/keyframes/jobs/${encodeURIComponent(id)}`);
}

export function postKeyframeFrame(
  source: { bundleId?: string; previewId?: string },
  frame: number,
  beat: string | null = null,
): Promise<KeyframeView> {
  const body = {
    ...(source.previewId ? { preview_id: source.previewId } : { bundle_id: source.bundleId }),
    frame,
    ...(beat ? { beat } : {}),
  };
  return call<KeyframeView>("/api/keyframes/frame", { method: "POST", body: JSON.stringify(body), headers: JSON_HEADERS });
}


// W86 (ADR 0033): the page lets no picture go by itself; the server keeps each in its place until the user removes it.

export function discardPreview(id: string): Promise<{ removed: boolean }> {
  return call("/api/keyframes/previews/discard", { method: "POST", body: JSON.stringify({ id }), headers: JSON_HEADERS });
}

/** ``cast`` (#28, the next new scene's): the early load takes the seed panel's actors' picture LoRAs, as its edit does
 * (an empty list: none). */
export function putKeyframePrepare(opening: boolean, cast: string[] | null = null): Promise<unknown> {
  const body = opening && cast !== null ? { opening, cast } : { opening };
  return call("/api/keyframes/prepare", { method: "PUT", body: JSON.stringify(body), headers: JSON_HEADERS });
}
