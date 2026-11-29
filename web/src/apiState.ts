// The scene state the page reads (and its parts), the page rules, upload limits and playback leases.

import { type PreparedUpload, prepareUpload, uploadLimits, type UploadLimits, type UploadUse } from "./uploadSizing";
import { call } from "./apiCore";
import type { QueueView } from "./apiScene";
import type { GpuView, IdentityHold, ToneHold } from "./apiSettings";
import type { ModelsOfferLike } from "./downloadRules";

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
  error: string | null;
  media: MediaView | null;
  size?: Size;
  prompts?: Record<string, string> | null; // prompt id -> SHA-256 of what this revision used
  references?: RevisionReferences | null; // its effective reference set; null: an earlier build's
  hold_requested?: boolean | null; // the direction's hold toggle as submitted (null: the scene's switch)
  hold?: RenderHold | null; // what its render did (held, or released and why); null: no render
  slot?: number; // the segment slot it belongs to (its own revision unless it is a redo)
  redo?: RedoRecord | null; // how a redo made this take (null: not a redo)
  gpu_bundle_id?: string | null; // the GPU bundle it rendered with (name@hash)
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
  model: "default" | "official"; // "official": an earlier build's scene that used Ingredients (removed in W37)
  ingredients: boolean; // an earlier build's: the scene used Ingredients (on the official LTX transformer)
  wanted: boolean; // an earlier build's: Ingredients was on when the scene started
  reason: string | null; // an earlier build's: why a wanted Ingredients was released
  note: string | null; // what the page says about it (null: nothing, the scene's usual model as always)
  // W25: what the bundle was made of when the scene started, in Settings > Models' names. null (or absent): the
  // scene's record does not say (an earlier build's scene).
  video_model?: string | null; // the video model whose parts it renders ("ltx-2.5")
  overrides?: SceneModelPart[] | null; // the user's own files it included ([]: none)
  overrides_text?: string | null; // the same as one plain list ("text encoder my-te.safetensors, video LoRA x")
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

/** What one render did about the end-frame hold. */
export interface RenderHold {
  requested: boolean;
  held: boolean;
  reason: string | null; // the release reason code; null when held
  reason_text: string | null;
  detail?: string | null;
  end_state?: string | null; // the director's end-state sentence
  reference?: { source: "start" | "anchor"; revision: number | null; note: string } | null;
  residency?: "resident" | "unload" | null;
}

/** The current scene's "Hold" switch and the image model that makes the end pictures. */
export interface SceneHold {
  label: string;
  experimental: boolean;
  enabled: boolean; // the scene's switch (the direction toggle's default)
  epoch: number | null;
  default: boolean;
  available: boolean; // a hold-capable image model is installed
  note: string;
  model_note: string;
  resident: boolean;
}

/** A revision's effective reference set, as its session record keeps it. */
export interface RevisionReferences {
  source: "user" | "implicit";
  set_sha256: string;
  change: "user_supplied" | null;
  attached: boolean;
  slots: {
    slot: number;
    ref_id: string;
    role: string;
    label: string;
    sha256: string;
    description_sha256: string | null;
    lora?: LoraBinding; // the bound identity LoRA; absent: unbound
    from_start?: boolean; // W27: a face of the starting image (its picture is that image)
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
  from_start?: boolean; // W27: made from a face of the starting image when the scene started
  from_start_note?: string; // "From the starting image"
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
  uses: "picture" | "person" | "face"; // what the director and identity hold see
}

export interface ReferencesView {
  slots: ReferenceSlotView[];
  implicit: boolean; // no usable reference: the starting image is reference 1
  implicit_label: string;
  editable: boolean;
  attached: boolean; // identity hold conditions the next segment on them
  status: string; // the plain status line (identity hold's state)
  identity_hold?: IdentityHold;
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

export interface StateSnapshot {
  stream: string;
  seq: number;
  epoch: number;
  mode: string | null;
  epoch_status: "none" | "initializing" | "ready" | "failed";
  preview: PreviewView | null;
  references?: ReferencesView;
  tone_hold?: ToneHold | null; // hold opening look (the direction hint reads it)
  split?: SplitSetting | null; // whether directions are split into parts
  queued_revisions?: number[]; // every waiting revision behind the pending one
  queue?: QueueView; // the waiting directions in order, the held one, the last clear
  hold?: SceneHold | null; // the end-frame hold's scene switch
  renders_paused?: string | null; // new segments wait while an actor's LoRA trains
  // A queue restored after a restart, held because its scene never answered the length question: the question.
  length_question?: ModelsOfferLike | null;
  scene_model?: SceneModelView | null; // this scene's GPU bundle (what it is made of)
  gpu?: GpuView | null; // what the GPU lane does ahead (loading the image model early, restarting after a crash)
  segments: SegmentView[]; // every playable segment of the scene, oldest first
  takes?: SlotView[]; // each segment's takes
  redo?: RedoInfo; // the redo notes
  scene_media?: { bundles: number; bytes: number; ceiling_bytes: number; over_ceiling: boolean } | null;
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
  last_error: string | null;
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
}

// --- big images reduced before they are sent -------------------------------------------------------

export function fetchUploadLimits(): Promise<UploadLimits> {
  return call<UploadLimits>("/api/uploads/limits");
}

export function fetchPageRules(): Promise<unknown> {
  return call<unknown>("/api/page-rules");
}

/** ``file`` as it is sent for ``use``: reduced in the page to the size the app uses when it is bigger (or over the
 * server's limits), else the same file. Without the limits (the API could not be asked) it is sent as it is. */
export async function prepareImage(file: File, use: UploadUse): Promise<PreparedUpload> {
  let limits: UploadLimits;
  try {
    limits = await uploadLimits(fetchUploadLimits);
  } catch {
    return { file, note: null, from: null, to: null };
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
