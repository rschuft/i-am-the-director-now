// The scene state the page reads (and its parts), the page rules, upload limits and playback leases.

import { type PreparedUpload, prepareUpload, prepareWithoutLimits, uploadLimits, type UploadLimits, type UploadUse } from "./uploadSizing";
import { call } from "./apiCore";
import type { QueueView } from "./apiScene";
import type { GpuView } from "./apiSettings";
import type { ModelsOfferLike } from "./downloadRules";
import type { KeyframesView, RevisionKeyframe } from "./apiKeyframes";

export interface MediaView {
  bundle_id: string;
  kind: string;
  action_url: string | null;
  anchor_url?: string;
  anchor_sha256?: string;
}

/** One playable segment of the scene: its action, as the gapless player loads it. */
export interface SegmentView {
  bundle_id: string;
  revision: number | null;
  action_url: string;
  stream_url: string; // fragmented MP4 of the action
  frames: number;
  fps: number;
  duration_s: number;
}

export interface PreviewView {
  id: string;
  url: string;
  sha256: string;
}

export interface RevisionView {
  revision: number;
  epoch: number;
  kind: string; // literal_anchor | seeded_opening | continuation
  status: string; // received | queued | directing | ... | published | superseded | failed
  instruction: string | null;
  resolved_prompt: string | null;
  direction_mode: string | null; // image_grounded_enhancement | literal_fallback | direct
  direct?: boolean; // the director was off: rendered as typed
  director_failure: string | null;
  error: string | null; // technical: only the History's Details show it
  error_text?: string | null; // what the page may say of it (null: only that it failed)
  out_of_memory?: boolean; // its render ran out of the card's memory (the worker's own code)
  media: MediaView | null;
  size?: Size;
  prompts?: Record<string, string> | null; // prompt id -> SHA-256 of what this revision used
  references?: RevisionReferences | null; // its effective reference set; null: an earlier build's
  keyframe?: RevisionKeyframe | null; // W41: the end keyframe it was sent with (its thumbnail once rendered)
  slot?: number; // the segment slot it belongs to (its own revision unless it is a redo)
  redo?: RedoRecord | null; // how a redo made this take (null: not a redo)
  gpu_bundle_id?: string | null; // the GPU bundle it rendered with (name@hash)
  model_files?: string | null; // W85: the model files it rendered with (compared with its scene's `files`)
  scene_model?: SceneModelView | null; // its scene's bundle choice (null: an earlier build's scene)
  part?: PartRecord | null; // the direction part it is (null: the direction was not split)
  // What the queue did with it: removed by you, cleared (and why), or it held the queue.
  queue?: {
    removed?: string;
    cleared?: string;
    held?: boolean;
    interrupted?: "crash" | "restart"; // cut off by a worker crash or an app stop
    rerun_by?: number;
    rerun_of?: number;
    auto?: string;
    retry_of?: number;
    retried_by?: number;
  } | null;
  length?: LengthView | null; // its segment length (null: no render yet, or a 12 s pre-D6 segment)
  frames?: number | null; // its published frames
}

/** The direction part a revision is. */
export interface PartRecord {
  direction: number; // the direction's first revision
  index: number; // 1-based
  count: number;
  text?: string; // the user's words of the whole direction (count > 1)
  split?: { ms?: number; failure?: string | null; beats?: number; merged?: number; count?: number } | null;
}

/** A segment's length: predicted by the duration head and snapped, the longest (predicting off, W38), or the
 * fallback and why (10 s before W38, the longest since). */
export interface LengthView {
  frames: number;
  seconds: number;
  source: "duration-head" | "fallback" | "longest" | "take" | "fixed" | string;
  predicted_s?: number | null;
  reason?: string | null;
  head?: string | null;
  ms?: number;
  longest_s?: number; // W38: the longest segment it was made under (absent in earlier records)
}

/** "Split directions into parts". */
export interface SplitSetting {
  enabled: boolean;
  default?: boolean;
  max_parts: number;
  lengths?: { min_s: number; max_s: number; fallback_s: number; predicted?: boolean };
}

/** W38: the segment length settings, from the next segment. */
export interface SegmentLengthSetting {
  longest_s: number; // the longest segment, whole seconds
  predict: boolean; // each segment's length predicted from its prompt (off: every segment is the longest)
  choices_s: number[];
  default_longest_s?: number;
  default_predict?: boolean;
  min_s?: number;
  applies_to?: string;
  continuation_max_s?: number; // W38c: a continuing segment's longest (19 s: the model's 20 s range)
}

/** The GPU bundle a scene renders on, chosen when it starts. */
export interface SceneModelView {
  bundle_id: string;
  // W25: what the bundle was made of when the scene started, in Settings > Models' names. null (or absent): the
  // scene's record does not say.
  video_model?: string | null; // the video model whose parts it renders ("ltx-2.5")
  overrides?: SceneModelPart[] | null; // the user's own files it included ([]: none)
  overrides_text?: string | null; // the same as one plain list ("text encoder my-te.safetensors, video LoRA x")
  files?: string | null; // W85: its model files' key (the base files and the set of LoRA files); null: not recorded
}

/** One of the user's own files a scene's bundle included. */
export interface SceneModelPart {
  kind: string; // a video part ("text_encoder") or "lora:<kind>"
  name: string;
  label: string; // its Settings > Models label ("Text encoder", "Video LoRA")
}

/** How a redo made a take. */
export interface RedoRecord {
  mode: "latest" | "body";
  slot: number;
  position: number;
  replaces: number;
  replaces_bundle_id: string;
}

/** One take of a segment as the take list shows it. */
export interface TakeItem {
  revision: number;
  take: number; // 1-based, in the order the takes were made
  bundle_id: string;
  instruction: string | null;
  redo: "latest" | "body" | null;
  active: boolean;
  same_end: boolean; // ends on the same frame as the active take
  switchable: boolean;
}

/** One segment of a scene with its takes. */
export interface SlotView {
  slot: number;
  position: number; // 1-based place in the scene
  latest: boolean; // the scene's latest segment (redone freely)
  active: number; // the active take's revision
  takes: TakeItem[];
}

export interface RedoInfo {
  body_experimental: boolean;
  body_note: string;
  tail_frames: number;
}

/** A revision's effective reference set, as its session record keeps it. */
export interface RevisionReferences {
  source: "user" | "implicit";
  set_sha256: string;
  change: "user_supplied" | null;
  slots: {
    slot: number;
    ref_id: string;
    role: string;
    label: string;
    sha256: string;
    description_sha256: string | null;
    lora?: LoraBinding; // the bound identity LoRA; absent: unbound
  }[];
  unavailable?: { ref_id: string; role: string; label: string; sha256: string; status: string; reason: string; lora_id?: string }[];
  triggers?: { mode: "director" | "direct"; inserted: { ref_id: string; lora: string; trigger: string }[] };
}

/** A subject's identity LoRA binding: bound (with its trigger, if usable) or unavailable and why. */
export interface LoraBinding {
  id: string;
  trigger: string | null;
  status: "bound" | "unavailable";
  reason?: string;
  note?: string;
}

/** An identity LoRA this launch loaded that a subject can be bound to (an actor's: fused only into the segments that
 * actor is in; given to no actor: fused into every render). */
export interface LoraOption {
  id: string;
  trigger: string | null;
  strength: number | null;
  note: string | null;
}

/** One reference slot of the current scene. */
export interface ReferenceSlotView {
  ref_id: string;
  slot: number;
  role: "subject" | "background";
  label: string;
  sha256: string;
  width: number;
  height: number;
  status: "ok" | "missing" | "altered";
  url: string | null;
  lora?: LoraBinding | null;
  actor_id?: string | null; // filled from this cast actor
  views?: string[]; // the actor's view kinds (its crops' angles)
  person?: ReferencePersonView; // the person the picture is for, and Face & hair
}

export interface PictureBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** The person a reference picture is for: the faces found, the face picked, its boxes, and the Face & hair switch. */
export interface ReferencePersonView {
  faces: PictureBox[]; // in the picture's pixels, largest first
  face: number | null; // the face picked (null: a drawn box, or none yet)
  origin: "proposed" | "user" | "cast" | null;
  box: PictureBox | null; // the person crop's box (null: the whole picture is used)
  head: PictureBox | null; // the face crop's box (Face & hair)
  detected: boolean; // the face detector looked at it
  hint: string | null; // what to do ("Several people: pick the one this is for")
  face_only: boolean;
  uses: "picture" | "person" | "face"; // what the slot uses (the face crop with Face & hair)
}

export interface ReferencesView {
  slots: ReferenceSlotView[];
  implicit: boolean; // no usable reference: the starting image is reference 1
  implicit_label: string;
  editable: boolean;
  status: string; // the plain status line
  applies_to: string;
  loras?: LoraOption[]; // the loaded identity LoRAs a subject can be bound to
  lora_note?: string;
  limits: { references: number; subjects: number; backgrounds: number; label_chars: number };
}

export interface Size {
  width: number;
  height: number;
}

export interface Profile {
  width: number;
  height: number;
  fps: number;
  action_s?: number; // measured warm action render time on the target PC
  action_s_per_10s?: number; // that time scaled to a 10 s part (an estimate)
  default?: boolean;
}

/** The GPU worker's latest progress of the active job's render. */
export interface RenderProgressView {
  render: string;
  phase: string; // length | accepted | conditioning | diffusion | decode | encode
  step: number | null;
  steps: number | null;
  frames?: number; // the segment's chosen length, once known
}

export interface ActiveJob {
  revision: number;
  stage: string; // render | package | anchor | publish
  kind: string;
  job_id?: string;
  progress?: RenderProgressView | null;
}

/** W66: what Start again sends of the failed scene's storyboard (the beats' numbers; the opening's too when one of
 * them is it), what stays planned, and the beat that cannot be sent with its reason. The server sends exactly this. */
export interface StartAgainBoard {
  beats: number[];
  planned: number[];
  blocked: { beat: number; reason: string } | null;
  bare?: number[]; // W86 (ruling C1): the beats it sends without their end picture, which is undone
}

/** W66: why a restored queue does not go on; ``action``: the button's words (null: it goes on by itself), and the
 * question it asks (null: none, the button only says yes). */
export interface QueueWait {
  text: string;
  action: string | null;
  question: ModelsOfferLike | null;
}

export interface StateSnapshot {
  stream: string;
  seq: number;
  epoch: number;
  mode: string | null;
  epoch_status: "none" | "initializing" | "ready" | "failed";
  preview: PreviewView | null;
  references?: ReferencesView;
  split?: SplitSetting | null; // whether directions are split into parts
  queued_revisions?: number[]; // every waiting revision behind the pending one
  queue?: QueueView; // the waiting directions in order, the held one, the last clear
  keyframes?: KeyframesView | null; // W41: what the end keyframe's menu can do now
  renders_paused?: string | null; // new segments wait while an actor's LoRA trains
  pictures_seq?: number; // W86: bumped when a prepared picture's place changes (the page reads its places again)
  storage_fault?: string | null; // a database write failed: nothing new can start until the app restarts
  // A queue restored after a restart, held because its scene never answered the length question: the question.
  length_question?: ModelsOfferLike | null;
  queue_wait?: QueueWait | null; // why a restored queue does not go on, and what to do
  start_again?: StartAgainBoard | null; // the failed scene's storyboard, as Start again goes on with it
  scene_model?: SceneModelView | null; // this scene's GPU bundle (what it is made of)
  gpu?: GpuView | null; // what the GPU lane does ahead (loading the image model early, restarting after a crash)
  segments: SegmentView[]; // every playable segment of the scene, oldest first
  takes?: SlotView[]; // each segment's takes
  redo?: RedoInfo; // the redo notes
  current: (MediaView & { revision: number | null }) | null;
  rendering: {
    active: ActiveJob | null;
    pending_revision: number | null;
    director_busy: boolean;
  };
  revisions: RevisionView[];
  preferences: Profile; // the size the next new scene renders at
  profiles: Profile[];
  scene_size?: Size; // the current scene's size
  last_error: string | null; // its words for the user (a direction's own error: its Details)
  last_error_text?: string | null; // what the page may say of it
}

/** One SSE message body (``StateEvent.to_json()`` plus enrichment). */
export interface ServerEvent {
  seq: number;
  kind: string;
  epoch: number;
  revision: number | null;
  data: Record<string, unknown>;
  media?: MediaView | null;
  segment?: SegmentView | null;
  preview?: PreviewView | null;
  error_text?: string | null; // a failed revision's, as in its view
  out_of_memory?: boolean;
}

// --- big images reduced before they are sent -------------------------------------------------------

export function fetchUploadLimits(): Promise<UploadLimits> {
  return call<UploadLimits>("/api/uploads/limits");
}

export function fetchPageRules(): Promise<unknown> {
  return call<unknown>("/api/page-rules");
}

/** ``file`` as it is sent for ``use``: reduced in the page to the size the app uses when it is bigger (or over the
 * server's limits), else the same file. Without the limits (the API could not be asked) it is sent as it is, unless its
 * own bytes are no picture (:func:`prepareWithoutLimits`). */
export async function prepareImage(file: File, use: UploadUse): Promise<PreparedUpload> {
  let limits: UploadLimits;
  try {
    limits = await uploadLimits(fetchUploadLimits);
  } catch {
    return prepareWithoutLimits(file);
  }
  return prepareUpload(file, use, limits);
}

export function fetchState(): Promise<StateSnapshot> {
  return call<StateSnapshot>("/api/state");
}

export function postPlayback(
  holder: string,
  action: "heartbeat" | "release",
  media: string[],
  ttlS: number,
): Promise<unknown> {
  return call("/api/playback", {
    method: "POST",
    body: JSON.stringify({ holder, action, media, ttl_s: ttlS }),
    headers: { "Content-Type": "application/json" },
    keepalive: action === "release",
  });
}
