// Starting a scene and directing it: the seed, starting images, directions, the queue, redos and takes.

import type { FrameBox, FrameProposal } from "./framingRules";
import type { FitMode, StartView } from "./startRules";
import { call, idempotencyKey, JSON_HEADERS } from "./apiCore";
import type { PreviewView, SlotView } from "./apiState";

export interface SeedAccepted {
  revision: number;
  epoch: number;
  mode: string | null;
  status: string | null;
  preview: PreviewView | null;
  storyboard?: { beats: { text: string }[]; queued: number[] }; // W42: started from the new scene's storyboard
}

export interface DraftReference {
  file: File;
  label: string;
  role: "subject" | "background";
  face_only?: boolean; // a subject's Face & hair switch, on from the scene's start
}

export function postSeed(
  image: File | null,
  seedPrompt: string,
  direct = false,
  references: DraftReference[] = [],
  cast: string[] = [],
  keyframe: string | null = null, // W41: the opening's end keyframe (a seed prompt's)
  frame: FrameBox | null = null,
  startImage: string | null = null, // a Fit or Generate result instead of the image
  download: boolean | null = null, // the user's answer to downloading the models the scene needs (null: ask)
  castFaceOnly: string[] = [], // the actors of ``cast`` that start with Face & hair on
  storyboard = false, // W42: the new scene's storyboard starts it (its picture, beat 1's words and keyframe)
  startPicture: string | null = null, // W86: the kept starting picture (a Fit / Generate picture the server keeps)
  withoutUndone = false, // W86 (ruling C1): with ``storyboard``, beats whose end picture is undone go without one
): Promise<SeedAccepted> {
  const form = new FormData();
  if (storyboard) form.append("storyboard", "new");
  if (storyboard && withoutUndone) form.append("without_undone", "true");
  else if (startPicture) form.append("start_picture", startPicture);
  else if (startImage) form.append("start_image", startImage);
  else if (image) form.append("image", image, image.name || "image");
  if (seedPrompt.trim() && !storyboard) form.append("seed_prompt", seedPrompt);
  if (direct) form.append("direct", "true");
  if (references.length > 0) {
    for (const ref of references) form.append("reference", ref.file, ref.file.name || "reference");
    const meta = references.map((r) => ({ label: r.label, role: r.role, ...(r.face_only && r.role === "subject" ? { face_only: true } : {}) }));
    form.append("references", JSON.stringify(meta));
  }
  if (cast.length > 0) form.append("cast", JSON.stringify(cast)); // actors after the references
  const faceOnly = castFaceOnly.filter((id) => cast.includes(id));
  if (faceOnly.length > 0) form.append("cast_face_only", JSON.stringify(faceOnly));
  if (keyframe) form.append("keyframe", keyframe); // approved with the opening action
  if (frame) form.append("frame", JSON.stringify(frame)); // the crop window the user moved
  if (download !== null) form.append("download", download ? "true" : "false");
  return call<SeedAccepted>("/api/seed", {
    method: "POST",
    body: form,
    headers: { "Idempotency-Key": idempotencyKey() },
  });
}

// --- Fit and Generate starts ---------------------------------------------------------

export function fetchStartImage(): Promise<StartView> {
  return call<StartView>("/api/seed/start-image");
}

/** Make a Fit (``image``, ``fitMode``) or Generate (``text`` and ``cast``) starting image; ``attempt``: 0, one more
 * per *again*. Fit's ``fitMode`` (blurred sides or outpaint; a request without one gets blurred). */
export function postStartImage(
  mode: "fit" | "generate",
  attempt: number,
  input: { image?: File | null; text?: string; cast?: string[]; fitMode?: FitMode },
  download: boolean | null = null, // the answer to downloading the models it needs (null: ask)
  purpose: "start" | "keyframe" | "opening-keyframe" = "start", // W41: a keyframe's picture (the scene's size)
  beat: string | null = null, // W86: an end picture for this storyboard beat (kept in its pictures when it is made)
): Promise<StartView> {
  const form = new FormData();
  form.append("mode", mode);
  if (purpose !== "start") form.append("for", purpose);
  if (purpose !== "start" && beat) form.append("beat", beat);
  form.append("attempt", String(attempt));
  if (mode === "fit" && input.image) form.append("image", input.image, input.image.name || "image");
  if (mode === "fit" && input.fitMode) form.append("fit_mode", input.fitMode);
  if (mode === "generate") {
    form.append("text", input.text ?? "");
    if (input.cast && input.cast.length > 0) form.append("cast", JSON.stringify(input.cast));
  }
  if (download !== null) form.append("download", download ? "true" : "false");
  return call<StartView>("/api/seed/start-image", { method: "POST", body: form });
}

/** Keep the user's Fit mode (a preference) for the next Fit. */
export function putFitMode(mode: FitMode): Promise<StartView> {
  return call<StartView>("/api/seed/start-image/fit-mode", { method: "PUT", body: JSON.stringify({ mode }), headers: JSON_HEADERS });
}

export function cancelStartImage(): Promise<StartView> {
  return call<StartView>("/api/seed/start-image/cancel", { method: "POST" });
}

/** Where the server would cut ``image`` for the next scene (around its faces, else centred). */
export function proposeFrame(image: File): Promise<FrameProposal> {
  const form = new FormData();
  form.append("image", image, image.name || "image");
  return call<FrameProposal>("/api/seed/frame", { method: "POST", body: form });
}

export interface SceneAccepted {
  revision: number;
  epoch: number | null;
  status: string | null;
  instruction: string;
  queue_place?: number | null; // its place in the queue (1: next); null: it already left the queue
  queue?: QueueView;
}

// --- the direction queue ---------------------------------------------------------------------------

/** One waiting direction (or a waiting redo, which runs before the directions). */
export interface QueueEntry {
  revision: number;
  place: number; // 1-based place in line
  instruction: string | null; // the user's words (a part: its beat)
  status: string; // received | queued | directing | directed
  direct: boolean;
  part: { direction: number; index: number; count: number; text?: string | null } | null;
  redo: { mode: "latest" | "body"; slot: number; position: number } | null;
}

/** The last time this launch cleared the queue. */
export interface QueueCleared {
  count: number;
  reason: string; // stop | new_scene | delete | opening_failed
  label: string;
  revisions: number[];
  seq: number;
}

export interface QueueView {
  max: number; // at most this many directions wait
  count: number; // directions waiting (a split direction's parts count once)
  full: boolean;
  waiting: QueueEntry[];
  held: { revision: number; instruction: string | null; interrupted: boolean } | null;
  cleared: QueueCleared | null;
}

export type QueueClearReason = "stop"; // playback never clears the queue

export function removeQueued(revision: number): Promise<{ removed: number[]; queue: QueueView }> {
  return call("/api/scene/queue/remove", {
    method: "POST",
    body: JSON.stringify({ revision }),
    headers: { "Content-Type": "application/json" },
  });
}


/** W6: a scene whose opening failed starts again as a new scene (the same image, words and settings; W66: with its
 * storyboard, when it has one). */
export function postStartAgain(
  download: boolean | null = null,
): Promise<SeedAccepted & { direct: boolean | null; instruction: string | null; with_storyboard?: boolean }> {
  const body = download === null ? "{}" : JSON.stringify({ download });
  return call("/api/scene/start-again", { method: "POST", body, headers: { "Content-Type": "application/json" } });
}

/** Make a failed direction again (a new revision, first in line). W17: ``download`` answers the director question. */
export function retryDirection(
  revision: number,
  download: boolean | null = null,
): Promise<{ revision: number; retry_of: number; queue: QueueView }> {
  return call("/api/scene/retry", {
    method: "POST",
    body: JSON.stringify(download === null ? { revision } : { revision, download }),
    headers: { "Content-Type": "application/json" },
  });
}

export function clearQueue(reason: QueueClearReason): Promise<{ cleared: number; reason: string; queue: QueueView }> {
  return call("/api/scene/queue/clear", {
    method: "POST",
    body: JSON.stringify({ reason }),
    headers: { "Content-Type": "application/json" },
  });
}

export function postScene(
  instruction: string,
  direct = false,
  keyframe: string | null = null, // W41: the end keyframe sent with the words
  download: boolean | null = null, // the answer to downloading the models it needs (null: ask)
): Promise<SceneAccepted> {
  return call<SceneAccepted>("/api/scene", {
    method: "POST",
    body: JSON.stringify({ instruction, direct, ...(keyframe === null ? {} : { keyframe }), ...(download === null ? {} : { download }) }),
    headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey() },
  });
}

// --- redo a segment ---------------------------------------------------------------

export interface RedoAccepted {
  revision: number;
  epoch: number | null;
  status: string | null;
  slot: number;
  mode: "latest" | "body" | null;
  instruction: string;
}

export function postRedo(
  slot: number,
  instruction: string,
  direct = false,
  download: boolean | null = null,
): Promise<RedoAccepted> {
  const body = { slot, instruction, direct, ...(download === null ? {} : { download }) };
  return call<RedoAccepted>("/api/scene/redo", {
    method: "POST",
    body: JSON.stringify(body),
    headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey() },
  });
}

export function putTake(slot: number, revision: number): Promise<{ slot: number; active: number; takes: SlotView[] }> {
  return call(`/api/scene/takes/${slot}`, {
    method: "PUT",
    body: JSON.stringify({ revision }),
    headers: { "Content-Type": "application/json" },
  });
}
