// Loopback API client (same origin; the HttpOnly launch-token cookie is sent automatically).

import type { FrameBox, FrameProposal } from "./framingRules";
import type { FitMode, StartView } from "./startRules";
import { prepareUpload, uploadLimits, type PreparedUpload, type UploadLimits, type UploadUse } from "./uploadSizing";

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
  references?: RevisionReferences | null; // its effective reference set (post-S13 I4); null: an earlier build's
  hold_requested?: boolean | null; // post-S13 H1: the direction's hold toggle as submitted (null: the scene's switch)
  hold?: RenderHold | null; // post-S13 H1: what its render did (held, or released and why); null: no render
  slot?: number; // post-S13 R1: the segment slot it belongs to (its own revision unless it is a redo)
  redo?: RedoRecord | null; // post-S13 R1: how a redo made this take (null: not a redo)
  gpu_bundle_id?: string | null; // post-S13 I8: the GPU bundle it rendered with (name@hash)
  scene_model?: SceneModelView | null; // post-S13 I8: its scene's bundle choice (null: an earlier build's scene)
  part?: PartRecord | null; // post-S13 D6: the direction part it is (null: the direction was not split)
  // Post-S13 W2: what the queue did with it: removed by you, cleared (and why), or it held the queue.
  queue?: {
    removed?: string;
    cleared?: string;
    held?: boolean;
    interrupted?: "crash" | "restart"; // post-S13 W3: cut off by a worker crash or an app stop
    rerun_by?: number;
    rerun_of?: number;
    auto?: string;
    retry_of?: number;
    retried_by?: number;
  } | null;
  length?: LengthView | null; // post-S13 D6: its segment length (null: no render yet, or a 12 s pre-D6 segment)
  frames?: number | null; // post-S13 D6: its published frames
}

/** The direction part a revision is (post-S13 D6). */
export interface PartRecord {
  direction: number; // the direction's first revision
  index: number; // 1-based
  count: number;
  text?: string; // the user's words of the whole direction (count > 1)
  split?: { ms?: number; failure?: string | null; beats?: number; merged?: number; count?: number } | null;
}

/** A segment's length (post-S13 D6): predicted by the duration head and snapped, or the 10 s fallback and why. */
export interface LengthView {
  frames: number;
  seconds: number;
  source: "duration-head" | "fallback" | "take" | "fixed" | string;
  predicted_s?: number | null;
  reason?: string | null;
  head?: string | null;
  ms?: number;
}

/** "Split directions into parts" (post-S13 D6). */
export interface SplitSetting {
  enabled: boolean;
  default?: boolean;
  max_parts: number;
  lengths?: { min_s: number; max_s: number; fallback_s: number };
}

/** The GPU bundle a scene renders on, chosen when it starts (post-S13 I8). */
export interface SceneModelView {
  bundle_id: string;
  model: "default" | "official";
  ingredients: boolean; // the scene uses Ingredients (on the official LTX transformer)
  wanted: boolean; // Ingredients was on when the scene started
  reason: string | null; // why a wanted Ingredients was released
  note: string | null; // what the page says about it (null: nothing, the default model as always)
}

/** How a redo made a take (post-S13 R1). */
export interface RedoRecord {
  mode: "latest" | "body";
  slot: number;
  position: number;
  replaces: number;
  replaces_bundle_id: string;
}

/** One take of a segment as the take list shows it (post-S13 R1). */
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

/** One segment of a scene with its takes (post-S13 R1). */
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

/** What one render did about the end-frame hold (post-S13 H1). */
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

/** The current scene's "Hold" switch and the image model that makes the end pictures (post-S13 H1). */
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

/** A revision's effective reference set, as its session record keeps it (post-S13 I4). */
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
    lora?: LoraBinding; // the bound identity LoRA (post-S13 I6); absent: unbound
  }[];
  unavailable?: { ref_id: string; role: string; label: string; sha256: string; status: string; reason: string; lora_id?: string }[];
  triggers?: { mode: "director" | "direct"; inserted: { ref_id: string; lora: string; trigger: string }[] };
}

/** A subject's identity LoRA binding (post-S13 I6): bound (with its trigger, if usable) or unavailable and why. */
export interface LoraBinding {
  id: string;
  trigger: string | null;
  status: "bound" | "unavailable";
  reason?: string;
  note?: string;
}

/** An identity LoRA this launch loaded that a subject can be bound to (an actor's: fused only into the segments that
 * actor is in; given to no actor: fused into every render, post-S13 L1b). */
export interface LoraOption {
  id: string;
  trigger: string | null;
  strength: number | null;
  note: string | null;
}

/** One reference slot of the current scene (post-S13 I4). */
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
  lora?: LoraBinding | null; // post-S13 I6
  actor_id?: string | null; // post-S13 L1a: filled from this cast actor
  views?: string[]; // post-S13 L1a: the actor's view kinds the reference sheet uses
}

export interface ReferencesView {
  slots: ReferenceSlotView[];
  implicit: boolean; // no usable reference: the starting image is reference 1
  implicit_label: string;
  editable: boolean;
  attached: boolean; // identity hold conditions the next segment on them (post-S13 I5)
  status: string; // the plain status line (identity hold's state)
  identity_hold?: IdentityHold;
  applies_to: string;
  loras?: LoraOption[]; // post-S13 I6: the loaded identity LoRAs a subject can be bound to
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
  action_s_per_10s?: number; // post-S13 D6: that time scaled to a 10 s part (an estimate)
  default?: boolean;
}

/** The GPU worker's latest progress of the active job's render. */
export interface RenderProgressView {
  render: string;
  phase: string; // length | accepted | conditioning | diffusion | decode | encode
  step: number | null;
  steps: number | null;
  frames?: number; // post-S13 D6: the segment's chosen length, once known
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
  tone_hold?: ToneHold | null; // post-S13 T1: hold opening look (the direction hint reads it)
  split?: SplitSetting | null; // post-S13 D6: whether directions are split into parts
  queued_revisions?: number[]; // post-S13 D6 / W2: every waiting revision behind the pending one
  queue?: QueueView; // post-S13 W2: the waiting directions in order, the held one, the last clear
  hold?: SceneHold | null; // post-S13 H1: the end-frame hold's scene switch
  renders_paused?: string | null; // post-S13 L1b: new segments wait while an actor's LoRA trains
  scene_model?: SceneModelView | null; // post-S13 I8: this scene's GPU bundle (official for Ingredients)
  gpu?: GpuView | null; // post-S13 W1: what the GPU lane does ahead (warming up, switching or loading early)
  segments: SegmentView[]; // every playable segment of the scene, oldest first
  takes?: SlotView[]; // post-S13 R1: each segment's takes
  redo?: RedoInfo; // post-S13 R1: the redo notes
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

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function readJson(response: Response): Promise<unknown> {
  const text = await response.text();
  try {
    return text ? JSON.parse(text) : null;
  } catch {
    return text;
  }
}

function detail(body: unknown, status: number): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d) && d.length > 0 && typeof d[0]?.msg === "string") return d[0].msg;
  }
  return `request failed (HTTP ${status})`;
}

async function call<T>(input: string, init?: RequestInit): Promise<T> {
  const response = await fetch(input, { credentials: "same-origin", cache: "no-store", ...init });
  const body = await readJson(response);
  if (!response.ok) throw new ApiError(response.status, detail(body, response.status));
  return body as T;
}

function idempotencyKey(): string {
  return `web-${crypto.randomUUID()}`;
}

// --- big images reduced before they are sent (post-S13 U2) -------------------------------------------------------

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

export interface SeedAccepted {
  revision: number;
  epoch: number;
  mode: string | null;
  status: string | null;
  preview: PreviewView | null;
}

export interface DraftReference {
  file: File;
  label: string;
  role: "subject" | "background";
}

export function postSeed(
  image: File | null,
  seedPrompt: string,
  direct = false,
  references: DraftReference[] = [],
  cast: string[] = [],
  hold = false,
  frame: FrameBox | null = null,
  startImage: string | null = null, // post-S13 S1: a Fit or Generate result instead of the image
): Promise<SeedAccepted> {
  const form = new FormData();
  if (startImage) form.append("start_image", startImage);
  else if (image) form.append("image", image, image.name || "image");
  if (seedPrompt.trim()) form.append("seed_prompt", seedPrompt);
  if (direct) form.append("direct", "true");
  if (references.length > 0) {
    for (const ref of references) form.append("reference", ref.file, ref.file.name || "reference");
    form.append("references", JSON.stringify(references.map((r) => ({ label: r.label, role: r.role }))));
  }
  if (cast.length > 0) form.append("cast", JSON.stringify(cast)); // post-S13 L1a: actors after the references
  if (hold) form.append("hold", "true"); // post-S13 H1: the new scene's "Hold" switch
  if (frame) form.append("frame", JSON.stringify(frame)); // post-S13 U4: the crop window the Owner moved
  return call<SeedAccepted>("/api/seed", {
    method: "POST",
    body: form,
    headers: { "Idempotency-Key": idempotencyKey() },
  });
}

// --- Fit and Generate starts (post-S13 S1) ---------------------------------------------------------

export function fetchStartImage(): Promise<StartView> {
  return call<StartView>("/api/seed/start-image");
}

/** Make a Fit (``image``, ``fitMode``) or Generate (``text`` and ``cast``) starting image; ``attempt``: 0, one more
 * per *again*. Post-S13 F2: Fit's ``fitMode`` (blurred sides or outpaint; a request without one gets blurred). */
export function postStartImage(
  mode: "fit" | "generate",
  attempt: number,
  input: { image?: File | null; text?: string; cast?: string[]; fitMode?: FitMode },
): Promise<StartView> {
  const form = new FormData();
  form.append("mode", mode);
  form.append("attempt", String(attempt));
  if (mode === "fit" && input.image) form.append("image", input.image, input.image.name || "image");
  if (mode === "fit" && input.fitMode) form.append("fit_mode", input.fitMode);
  if (mode === "generate") {
    form.append("text", input.text ?? "");
    if (input.cast && input.cast.length > 0) form.append("cast", JSON.stringify(input.cast));
  }
  return call<StartView>("/api/seed/start-image", { method: "POST", body: form });
}

/** Post-S13 F2: keep the Owner's Fit mode (a preference) for the next Fit. */
export function putFitMode(mode: FitMode): Promise<StartView> {
  return call<StartView>("/api/seed/start-image/fit-mode", { method: "PUT", body: JSON.stringify({ mode }), headers: JSON_HEADERS });
}

export function cancelStartImage(): Promise<StartView> {
  return call<StartView>("/api/seed/start-image/cancel", { method: "POST" });
}

/** Post-S13 U4: where the server would cut ``image`` for the next scene (around its faces, else centred). */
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
  queue_place?: number | null; // post-S13 W2: its place in the queue (1: next); null: it already left the queue
  queue?: QueueView;
}

// --- the direction queue (post-S13 W2) ---------------------------------------------------------------------------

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
  held: { revision: number; instruction: string | null; error: string | null; interrupted: boolean } | null;
  cleared: QueueCleared | null;
}

export type QueueClearReason = "stop"; // post-S13 W3: playback never clears the queue

export function removeQueued(revision: number): Promise<{ removed: number[]; queue: QueueView }> {
  return call("/api/scene/queue/remove", {
    method: "POST",
    body: JSON.stringify({ revision }),
    headers: { "Content-Type": "application/json" },
  });
}

/** W7: the starting-image preview the Owner did not use (the panel was closed): removed now. */
export function discardStartImage(jobId: string): Promise<StartView> {
  return call<StartView>("/api/seed/start-image/discard", { method: "POST", body: JSON.stringify({ job_id: jobId }), headers: JSON_HEADERS });
}

// --- Settings > Storage (W7) -----------------------------------------------------------------------------------

export interface StorageCategory {
  id: string;
  label: string;
  purpose: string; // what it is for, in plain words
  bytes: number;
  files: number;
  count: number;
  unit: string; // what count counts (scenes, actors, trainings, versions, ...)
  action: string | null; // the cleanup that removes from it (null: none is offered)
  note: string | null;
}

export interface StoragePlan {
  action: string;
  title: string;
  items: { label: string; bytes: number }[];
  bytes: number;
  kept: { label: string; reason: string }[];
  blocked: string | null;
}

export interface StorageReport extends StoragePlan {
  removed: number;
  freed: number;
  failed: string[];
}

export function fetchStorage(): Promise<{ categories: StorageCategory[]; measured_ms: number }> {
  return call("/api/settings/storage");
}

export function fetchStoragePlan(action: string): Promise<StoragePlan> {
  return call(`/api/settings/storage/clean/${encodeURIComponent(action)}`);
}

export function runStorageClean(action: string): Promise<StorageReport> {
  return call("/api/settings/storage/clean", { method: "POST", body: JSON.stringify({ action }), headers: JSON_HEADERS });
}

/** W6: a scene whose opening failed starts again as a new scene (the same image, words and settings). */
export function postStartAgain(): Promise<SeedAccepted & { direct: boolean | null; instruction: string | null }> {
  return call("/api/scene/start-again", { method: "POST", body: "{}", headers: { "Content-Type": "application/json" } });
}

/** Post-S13 W3: make a failed direction again (a new revision, first in line). */
export function retryDirection(revision: number): Promise<{ revision: number; retry_of: number; queue: QueueView }> {
  return call("/api/scene/retry", {
    method: "POST",
    body: JSON.stringify({ revision }),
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

export function postScene(instruction: string, direct = false, hold: boolean | null = null): Promise<SceneAccepted> {
  return call<SceneAccepted>("/api/scene", {
    method: "POST",
    body: JSON.stringify(hold === null ? { instruction, direct } : { instruction, direct, hold }),
    headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey() },
  });
}

// --- redo a segment (post-S13 R1) ---------------------------------------------------------------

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
  hold: boolean | null = null,
): Promise<RedoAccepted> {
  const body = hold === null ? { slot, instruction, direct } : { slot, instruction, direct, hold };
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

// --- scene references (post-S13 I4) -----------------------------------------------------------

export function addReference(file: File, label: string, role: "subject" | "background"): Promise<ReferencesView> {
  const form = new FormData();
  form.append("image", file, file.name || "reference");
  form.append("label", label);
  form.append("role", role);
  return call<ReferencesView>("/api/references", { method: "POST", body: form });
}

export function replaceReference(refId: string, file: File): Promise<ReferencesView> {
  const form = new FormData();
  form.append("image", file, file.name || "reference");
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}/image`, { method: "PUT", body: form });
}

export function editReference(refId: string, change: { label?: string; role?: string }): Promise<ReferencesView> {
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}`, {
    method: "PATCH",
    body: JSON.stringify(change),
    headers: { "Content-Type": "application/json" },
  });
}

export function removeReference(refId: string): Promise<ReferencesView> {
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}`, {
    method: "DELETE",
    body: "{}", // a state-changing request declares its body (the loopback guard)
    headers: { "Content-Type": "application/json" },
  });
}

export function reorderReferences(order: string[]): Promise<ReferencesView> {
  return call<ReferencesView>("/api/references/order", {
    method: "PUT",
    body: JSON.stringify({ order }),
    headers: { "Content-Type": "application/json" },
  });
}

/** Bind a subject to a loaded identity LoRA, or unbind it (``null``), from the next segment (post-S13 I6). */
export function bindReferenceLora(refId: string, lora: string | null): Promise<ReferencesView> {
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}/lora`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lora }),
  });
}

export function patchPreferences(profile: Profile): Promise<unknown> {
  return call("/api/preferences", {
    method: "PATCH",
    body: JSON.stringify({ width: profile.width, height: profile.height, fps: profile.fps }),
    headers: { "Content-Type": "application/json" },
  });
}

// --- settings (post-S13 D-ui) ----------------------------------------------------------------

export interface PromptSetting {
  id: string;
  label: string;
  description: string;
  text: string;
  sha256: string;
  default_text: string;
  default_sha256: string;
  edited: boolean;
  editable: boolean;
  max_chars: number;
  error: string | null;
}

/** One identity-hold mechanism (post-S13 I7): the reference sheet (IC-LoRA Ingredients) or the MSR adapter. */
export interface HoldMechanism {
  id: "ingredients" | "msr";
  label: string;
  available: boolean;
  experimental?: boolean;
  note?: string;
}

/** Identity hold (post-S13 I5, I7): the references condition renders through the chosen mechanism. */
export interface IdentityHold {
  enabled: boolean; // the preference
  available: boolean; // a usable reference adapter is loaded
  active: boolean; // enabled and available
  default?: boolean;
  adapter?: { id: string; sha256: string; method: string } | null;
  note?: string; // which adapter is loaded, or the plain reason there is none
  status: string;
  applies_to?: string;
  bundles?: { off: string; on: string; current: string } | null; // post-S13 I5b
  reload_s?: number;
  reload_note?: string; // switching reloads the video model before the next segment
  mechanism?: "ingredients" | "msr" | null; // post-S13 I7: the mechanism in use (null: none loaded)
  mechanisms?: HoldMechanism[];
  caveat?: string | null; // the mechanism's measured limitation (post-S13 I7); null: the I5 caveat
  reference_sheet?: { id: string; sha256: string; method: string } | null;
  official_note?: string | null; // post-S13 I8: why Ingredients scenes start on the default model (null: they do not)
}

/** Hold opening look (post-S13 T1): each segment's overall brightness and colour held to the scene's look. */
export interface ToneHold {
  enabled: boolean; // the preference
  default?: boolean;
  applies_to?: string;
  note?: string; // what the switch does in its current state
  caveat?: string; // the measured limitation (T1)
  direct_note?: string | null; // the direction hint with the director off (only while on)
}

export interface SettingsView {
  prompts: PromptSetting[];
  size: { next: Size; scene: Size | null; choices: Profile[]; applies_to: string };
  prompts_apply_to: string;
  identity_hold?: IdentityHold;
  tone_hold?: ToneHold | null;
  split?: SplitSetting | null;
}

/** The current scene's "Hold" switch (post-S13 H1). */
/** The GPU lane's early work (post-S13 W1): the indicator the status bar shows, the worker's warm-up, the last action. */
export interface GpuView {
  indicator: "warming_up" | "switching" | "loading_image_model" | "restarting" | null;
  label: string | null;
  warm_up: { state: string; ms: number | null; parts: Record<string, number> | null; detail: string | null } | null;
  serving: string | null;
  outstanding: { bundle: string | null; klein: boolean };
  last: Record<string, unknown> | null;
  recovery?: GpuRecovery | null; // post-S13 W3: after a GPU worker crash
}

/** After a GPU worker crash (post-S13 W3): restarting the worker, loading the video model, ready (the re-run renders)
 * or failed (it could not be restarted); the crashed revision and its automatic re-run; times in epoch seconds. */
export interface GpuRecovery {
  phase: "restarting" | "loading" | "ready" | "failed";
  at: number;
  ready_at: number | null;
  revision: number | null;
  rerun: number | null;
}

/** The starting-image panel opened or closed, with its Hold choice (post-S13 W1: the GPU prepares the next scene). */
export function putNextScene(preparing: boolean, hold: boolean): Promise<{ gpu: GpuView | null }> {
  return call<{ gpu: GpuView | null }>("/api/next-scene", {
    method: "PUT",
    body: JSON.stringify({ preparing, hold }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putSceneHold(enabled: boolean): Promise<{ hold: SceneHold }> {
  return call<{ hold: SceneHold }>("/api/scene/hold", {
    method: "PUT",
    body: JSON.stringify({ enabled }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putSplitDirections(enabled: boolean): Promise<{ split: SplitSetting }> {
  return call<{ split: SplitSetting }>("/api/settings/split-directions", {
    method: "PUT",
    body: JSON.stringify({ enabled }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putToneHold(enabled: boolean): Promise<{ tone_hold: ToneHold }> {
  return call<{ tone_hold: ToneHold }>("/api/settings/tone-hold", {
    method: "PUT",
    body: JSON.stringify({ enabled }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putIdentityHold(enabled: boolean, mechanism?: string): Promise<{ identity_hold: IdentityHold }> {
  return call<{ identity_hold: IdentityHold }>("/api/settings/identity-hold", {
    method: "PUT",
    body: JSON.stringify(mechanism ? { enabled, mechanism } : { enabled }),
    headers: { "Content-Type": "application/json" },
  });
}

export function fetchSettings(): Promise<SettingsView> {
  return call<SettingsView>("/api/settings");
}

// --- Settings > Models in use (post-S13 U5) ---------------------------------------------------------------------

/** One choice of a picker: a candidate's name, its label and where it is. */
export interface ModelOption {
  name: string;
  label: string;
  path: string;
}

/** A slot with more than one candidate: the Owner's pick (null: the first found) and the one in effect. */
export interface ModelPicker {
  key: string;
  options: ModelOption[];
  selected: string | null;
  in_effect: string | null;
  default: string | null;
  applies_to: string;
}

/** A LoRA switched on or off (default: what the app picks by role is on, a LoRA of no known role off). */
export interface LoraSwitch {
  key: string;
  on: boolean;
  default_on: boolean;
  set: boolean;
  applies_to: string;
}

/** Post-S13 L8: an image LoRA's switch for one use (reference sheets, Generate, Fit, hold stills). */
export interface LoraUse {
  use: string; // sheets | generate | fit | stills
  label: string;
  key: string; // lora-use:<model>:<name>:<use>
  on: boolean;
  default_on: boolean;
  default_why: string;
  set: boolean; // switched for this use by hand
  carried: boolean; // the earlier single switch stands for this use
  available: boolean; // false: the LoRA's model cannot serve this use (reason)
  reason: string | null;
  in_use: boolean; // the use's next job takes it
  note: string | null; // on but not taken: why
  applies_to: string;
}

export interface ModelComponent {
  id: string;
  label: string;
  path: string | null;
  source: string; // override | system | default | lora | trained | none
  state: string; // in use | available | fallback | on | off | refused | replaced | disabled | not installed | none
  loaded: boolean | null; // the running process has this file (null: unknown / no process)
  loaded_path: string | null; // what is loaded instead, when it differs
  notes: string[];
  move_to: string | null;
  picker: ModelPicker | null;
  role: string | null;
  strength: number | null;
  switch: LoraSwitch | null;
  uses?: LoraUse[]; // post-S13 L8: an image LoRA's switch per use (sheets, generate, fit, stills)
  parts?: ModelPart[]; // post-S13 L6/L7: a model's parts (image, video, language), each from the override or the system folder
  part_of?: string | null; // post-S13 S1: the id of the model row this file is a part of (shown under it, listed once)
  used_by?: string[]; // post-S13 S1: what uses this model ("the director", "scenes", "reference sheets", ...)
}

export interface ModelPart {
  name: string; // model_index.json, transformer, text_encoder, vae, ...
  path: string;
  source: string; // override | system
}

export interface ModelBundleLine {
  planned: string;
  loaded: string | null;
  scene: string | null;
  pending: boolean; // information (its note), not something that needs the Owner's attention (post-S13 A1)
  note: string;
  cast_loras?: string[]; // post-S13 L1: the actor LoRAs the running worker has fused for the current segment's cast
}

export interface ModelGroup {
  id: string;
  title: string;
  applies_to: string | null;
  components: ModelComponent[];
  bundle: ModelBundleLine | null;
  attention?: string[]; // post-S13 A1: group-wide lines that need the Owner's attention (the video picks not selected)
}

export interface ModelsView {
  groups: ModelGroup[];
  moves: { from: string; to: string }[];
  picks: Record<string, string>;
  order: string;
  unassigned: { slot: string; reason: string | null }[];
  disabled: string[];
}

export function fetchModels(): Promise<{ models: ModelsView | null }> {
  return call<{ models: ModelsView | null }>("/api/settings/models");
}

export function putModelPick(key: string, choice: string | null): Promise<{ models: ModelsView | null }> {
  return call<{ models: ModelsView | null }>("/api/settings/model-pick", {
    method: "PUT",
    body: JSON.stringify({ key, choice }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putPrompt(id: string, text: string): Promise<PromptSetting> {
  return call<PromptSetting>(`/api/settings/prompts/${encodeURIComponent(id)}`, {
    method: "PUT",
    body: JSON.stringify({ text }),
    headers: { "Content-Type": "application/json" },
  });
}

export function restorePrompt(id: string): Promise<PromptSetting> {
  return call<PromptSetting>(`/api/settings/prompts/${encodeURIComponent(id)}/restore`, {
    method: "POST",
    body: "{}",
    headers: { "Content-Type": "application/json" },
  });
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

// --- the cast (post-S13 L1a) --------------------------------------------------------------------

export interface CastFace {
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
  landmarks: number[][];
}

export interface CastPhoto {
  photo_id: string;
  actor_id: string;
  position: number;
  url: string;
  sha256: string;
  width: number;
  height: number;
  faces: CastFace[];
  detector: string | null;
  detector_note: string | null;
  box: { x: number; y: number; w: number; h: number } | null;
  box_origin: "proposed" | "user" | null;
  framing: "head" | "body" | null;
  orientation: "landscape" | "portrait" | null;
  crop: { url: string; sha256: string; width: number; height: number } | null;
  upscaled: boolean;
  upscale_note: string | null;
  view: string | null;
  view_origin: "detected" | "user" | null;
  caption: string | null;
  caption_origin: "drafted" | "edited" | null;
  caption_status: "queued" | "drafting" | "failed" | "done" | null;
  caption_error: string | null;
  training_caption: string | null;
  portrait?: PortraitRecord | null; // post-S13 P1: a frame of a portrait rendered with the actor's LoRA
}

/** Post-S13 P1: a photo made by the actor's LoRA (the withdrawn portrait feature; never trained on). */
export interface PortraitRecord {
  lora_id: string;
  seed?: number;
  frame?: number;
  score?: number;
}

/** Post-S13 P3: the reference image saved with an actor's LoRA (a real photo with its face box and crop). */
export interface LoraReference {
  lora_id: string;
  origin: "training" | "chosen" | null;
  photo_id: string | null;
  actor_id: string | null;
  url: string;
  crop_url: string;
  width: number;
  height: number;
  crop_width: number | null;
  crop_height: number | null;
  view: string | null;
  upscaled: boolean | null;
}

/** Post-S13 P3: a trained LoRA on this PC no actor is bound to ("Restore actor"). */
export interface OrphanLora {
  lora_id: string;
  actor_id: string | null;
  name: string | null;
  trigger: string | null;
  trained_at: string | null;
  sidecar: "ok" | "missing" | "unreadable";
  reference: LoraReference | null;
  owner: { actor_id: string; name: string } | null;
  restore_name: string;
}

export interface CastActor {
  actor_id: string;
  name: string;
  trigger: string;
  trigger_origin: "generated" | "edited" | "lora"; // W4: "lora" = the trigger its bound LoRA was trained with
  lora_id: string | null;
  lora_loaded: boolean | null;
  lora_training: boolean;
  lora_status: string; // "none" | "training later" | "bound <id>"
  photos: CastPhoto[];
  ready: number; // photos with a crop
  views: string[];
  training_set?: TrainingSet; // post-S13 L1b: photos ready to train / needed
  sheet?: ActorSheet; // post-S13 L1c: the reference sheet's views and card
  training_result?: TrainingResult | null; // post-S13 C2a: what the actor's current trained LoRA learned
  lora_reference?: LoraReference | null; // post-S13 P3: the bound LoRA's reference image
  scene_image?: "photos" | "lora_reference" | null; // post-S13 P3: what a scene takes of the actor
  can_join?: boolean; // post-S13 P3: a cropped photo, or the LoRA's reference image
}

/** Post-S13 C2a: one validation sample the trainer rendered at a step (a short silent clip). */
export interface TrainingSample {
  step: number;
  url: string;
}

/** Post-S13 C2a: the result of the training that made the actor's current LoRA (stored with that LoRA). */
export interface TrainingResult {
  lora_id: string;
  job_id: string;
  steps: number;
  loss: [number, number][]; // [step, loss], at most a few hundred points
  samples: TrainingSample[];
  comparison: {
    prompt: string;
    seed: number;
    width: number;
    height: number;
    frames: number;
    without_step: number;
    with_step: number;
    without_url: string;
    with_url: string;
  } | null;
  added_s: number | null; // the training time the samples added
  model: string; // the model the samples were rendered with
  prepared?: PreparedImages | null; // post-S13 C2c: the images it trained on
}

/** Post-S13 C2c: what a training job did with the photos' backgrounds, and the images as they were trained. */
export interface PreparedImages {
  job_id: string;
  mode: string; // the setting the job started with
  used: string; // what it did: "keep" when the backgrounds stayed (see reason)
  reason: string | null;
  model: string | null;
  s: number | null;
  images: { photo_id: string; url: string; background: string | null; mask?: LossMask | null }[];
  loss_masks?: { guarded: string[]; person_fraction_mean: number; person_fraction_min: number } | null; // post-S13 C2d
}

/** Post-S13 C2d: one training image's loss mask (the person's latent cells; guarded: too few, trained unmasked). */
export interface LossMask {
  fraction: number; // the person's share of the cells
  person_tokens: number;
  loss_tokens: number; // the cells the loss counts (every cell when guarded)
  tokens: number;
  guarded: boolean;
}

export interface BackgroundsView {
  mode: string;
  default: string;
  available: boolean;
  note: string | null;
  modes: { id: string; label: string }[];
}

/** Post-S13 L1c: one view of an actor's reference sheet. */
export interface SheetViewItem {
  kind: string; // face | front | three_quarter | side | back
  label: string;
  made: boolean;
  url?: string;
  sha256?: string;
  status?: "proposed" | "accepted";
  seed?: number;
  attempt?: number;
  width?: number;
  height?: number;
  model?: string | null;
  seconds?: number | null;
  sources?: SheetSource[]; // post-S13 C2b: the photos the view was made from
  sources_recorded?: boolean; // false: made before C2b recorded them
  low_detail?: boolean;
  low_detail_note?: string | null;
  prompt_files?: string[] | null;
  prompt_errors?: string[];
  sources_mode?: string; // post-S13 C2f: "original" or "cutout" (what the view was made from)
  sources_reason?: string | null; // why the original photos were used although "cutout" was asked
  outfit?: string | null; // post-S13 C2g: the outfit text the view was dressed in (null: the photos' clothes)
  outfit_photo_omitted?: boolean; // post-S13 C2g: the outfit photo was left out because of the outfit text
}

/** Post-S13 C2b: one photo a sheet view was made from. */
export interface SheetSource {
  role: "face" | "outfit";
  photo_id: string;
  url: string | null; // the photo's crop, null when the photo was removed
  removed: boolean;
  view: string | null;
  picked: boolean;
  scale: number | null; // canvas pixels per photo pixel (> 1: enlarged)
  face_px_photo: number | null;
  low_detail: boolean;
}

/** Post-S13 L1c: an actor's reference sheet: its views, the composed card, whether every view is used. */
export interface ActorSheet {
  views: SheetViewItem[];
  card: { url: string; sha256: string; status: "draft" | "accepted"; width: number; height: number } | null;
  accepted: boolean;
  used: number;
  total: number;
  outfit?: string | null; // post-S13 C2g: the outfit text every made view shares (null: the photos' clothes, or mixed)
  outfit_mixed?: boolean; // post-S13 C2g: the views were made in different outfits
}

/** Post-S13 L1c: one reference-sheet job (the running one, or an actor's last one this launch). */
export interface SheetJob {
  job_id: string;
  actor_id: string;
  state: string;
  label: string;
  kinds: string[];
  view_index: number | null;
  view_kind: string | null;
  view_label: string | null;
  step: number | null;
  steps: number | null;
  done: string[];
  fraction: number | null;
  message: string | null;
  model: { id: string; family: string; revision: string | null } | null;
  elapsed_s: number | null;
  running: boolean;
  rendering_paused: boolean;
  cut_done?: number | null; // post-S13 C2f: photos cut out so far ("cutting")
  cut_total?: number | null;
  outfit?: string | null; // post-S13 C2g: the outfit text the job dresses the views in
}

export interface SheetsView {
  running: SheetJob | null;
  last: Record<string, SheetJob>;
  model: {
    id: string;
    family: string;
    label: string;
    revision: string | null;
    lora: string | null;
    fast: { id: string; steps: number } | null; // post-S13 L2: a fast-sampling (Lightning) LoRA in use
  } | null;
  available: boolean;
  note: string | null;
  rejected: { id: string; reason: string }[];
  paused_note: string | null;
  sources?: BackgroundsView; // post-S13 C2f: the photos as they are, or cut out (same shape as the training's)
  outfit?: SheetOutfitOffer; // post-S13 C2g: whether the Outfit box is offered
}

/** Post-S13 C2g: the sheet's Outfit box: offered (C2g's measurement), the text's limit, whether the outfit photo is
 *  still sent with an outfit text. */
export interface SheetOutfitOffer {
  offered: boolean;
  max_chars: number;
  photo_with_text: boolean;
}

/** Post-S13 L1b: whether an actor's photos can train a LoRA. */
export interface TrainingSet {
  ready: number; // cropped and captioned
  cropped: number;
  needed: number;
  good: number;
  can_train: boolean;
  note: string | null;
  portraits?: number; // post-S13 P1b: portraits made by the LoRA, never counted (never trained on)
}

/** Post-S13 L1b: one LoRA training job (the running one, or an actor's last one). */
export interface TrainingJob {
  job_id: string;
  actor_id: string;
  state: string;
  label: string;
  step: number | null;
  total: number | null;
  loss: number | null; // the last step's loss (not shown on the progress line since post-S13 T2)
  health?: "early" | "normal" | "wrong" | null; // post-S13 T2: the health hint while it trains (training/health.py)
  eta_s: number | null;
  elapsed_s: number | null;
  message: string | null;
  lora_id: string | null;
  running: boolean;
  rendering_paused: boolean;
  finished_at?: string | null;
  prepared?: PreparedImages | null; // post-S13 C2c
}

export interface TrainingView {
  available: boolean;
  running: TrainingJob | null;
  last: Record<string, TrainingJob>;
  min_photos: number;
  good_photos: number;
  paused_note: string | null;
  backgrounds?: BackgroundsView; // post-S13 C2c
}

export interface CastView {
  available: boolean;
  actors?: CastActor[];
  note?: string;
  detector?: { available: boolean; model: string | null; note: string | null };
  captions?: { pending: number; batch: number; done: number; available: boolean; note: string | null };
  view_kinds?: { kind: string; label: string }[];
  loras?: { id: string; trigger: string | null; strength: number | null }[];
  limits?: { actors: number; photos: number; name_chars: number; image_bytes: number; upscale_side: number };
  training?: TrainingView | null; // post-S13 L1b
  sheets?: SheetsView | null; // post-S13 L1c
  orphan_loras?: OrphanLora[]; // post-S13 P3: trained LoRAs no actor is bound to
  renders_paused?: string | null;
}

const JSON_HEADERS = { "Content-Type": "application/json" };

export function fetchCast(): Promise<CastView> {
  return call<CastView>("/api/cast");
}

export function createActor(name: string): Promise<CastView> {
  return call<CastView>("/api/cast/actors", { method: "POST", body: JSON.stringify({ name }), headers: JSON_HEADERS });
}

export function editActor(
  actorId: string,
  change: { name?: string; trigger?: string; lora?: string | null; lora_training?: boolean },
): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}`, {
    method: "PATCH",
    body: JSON.stringify(change),
    headers: JSON_HEADERS,
  });
}

export function deleteActor(actorId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}`, { method: "DELETE", body: "{}", headers: JSON_HEADERS });
}

export function addCastPhoto(actorId: string, file: File): Promise<CastView> {
  const form = new FormData();
  form.append("image", file, file.name || "photo");
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/photos`, { method: "POST", body: form });
}

export function setCastBox(
  photoId: string,
  change: { face?: number; box?: { x: number; y: number; w: number; h: number }; framing?: "head" | "body"; orientation?: "landscape" | "portrait" },
): Promise<CastView> {
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}/box`, {
    method: "PUT",
    body: JSON.stringify(change),
    headers: JSON_HEADERS,
  });
}

export function editCastPhoto(photoId: string, change: { caption?: string; view?: string }): Promise<CastView> {
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}`, {
    method: "PATCH",
    body: JSON.stringify(change),
    headers: JSON_HEADERS,
  });
}

export function redraftCaption(photoId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}/caption`, { method: "POST", body: "{}", headers: JSON_HEADERS });
}

export function removeCastPhoto(photoId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}`, { method: "DELETE", body: "{}", headers: JSON_HEADERS });
}

/** Post-S13 L1b: train the actor's identity LoRA (the job runs in the background; the cast view reports it). */
export function trainActor(actorId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/train`, { method: "POST", body: "{}", headers: JSON_HEADERS });
}

/** Post-S13 P3: one of the actor's cropped photos becomes the reference image of their LoRA. */
export function setLoraReference(actorId: string, photoId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/lora-reference`, {
    method: "PUT",
    body: JSON.stringify({ photo_id: photoId }),
    headers: JSON_HEADERS,
  });
}

/** Post-S13 P3: "Restore actor" for a trained LoRA no actor is bound to. */
export function restoreLoraActor(loraId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/loras/${encodeURIComponent(loraId)}/restore`, { method: "POST", body: "{}", headers: JSON_HEADERS });
}

export function cancelTraining(): Promise<CastView> {
  return call<CastView>("/api/cast/training/cancel", { method: "POST", body: "{}", headers: JSON_HEADERS });
}

/** Post-S13 C2c: what the next trainings do with the photos' backgrounds. */
export function setTrainingBackgrounds(mode: string): Promise<CastView> {
  return call<CastView>("/api/cast/training/backgrounds", { method: "PUT", body: JSON.stringify({ mode }), headers: JSON_HEADERS });
}

/** Post-S13 L1c: make the actor's reference sheet (every view; the job runs in the background); post-S13 C2g: dressed
 *  in ``outfit`` when given (null or blank: the photos' clothes). */
export function makeSheet(actorId: string, outfit: string | null = null): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/sheet`, {
    method: "POST",
    body: outfit === null ? "{}" : JSON.stringify({ outfit }),
    headers: JSON_HEADERS,
  });
}

/** Post-S13 L1c: render one view of the actor's sheet again (a new seed); post-S13 C2b: optionally from the photos the
 *  user picked (``face``, and ``outfit`` or null for none); without a pick the app chooses them. */
export function redoSheetView(actorId: string, kind: string, pick?: { face: string; outfit: string | null }): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/sheet/views/${encodeURIComponent(kind)}/redo`, {
    method: "POST",
    body: pick ? JSON.stringify({ face: pick.face, outfit: pick.outfit }) : "{}",
    headers: JSON_HEADERS,
  });
}

/** Post-S13 L1c: use (accept) the actor's current view; with every view used the sheet is accepted. */
export function useSheetView(actorId: string, kind: string): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/sheet/views/${encodeURIComponent(kind)}/use`, {
    method: "POST",
    body: "{}",
    headers: JSON_HEADERS,
  });
}

/** Post-S13 L1c: use every view of the actor's sheet at once (the sheet is accepted when all five exist). */
export function useAllSheetViews(actorId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/sheet/use-all`, { method: "POST", body: "{}", headers: JSON_HEADERS });
}

/** Post-S13 C2f: whether the next reference sheets are made from the photos as they are or cut out. */
export function setSheetSources(mode: string): Promise<CastView> {
  return call<CastView>("/api/cast/sheets/sources", { method: "PUT", body: JSON.stringify({ mode }), headers: JSON_HEADERS });
}

export function cancelSheet(): Promise<CastView> {
  return call<CastView>("/api/cast/sheets/cancel", { method: "POST", body: "{}", headers: JSON_HEADERS });
}

/** Fill a subject of the current scene from a cast actor (from the next segment). */
export function addActorReference(actorId: string): Promise<ReferencesView> {
  return call<ReferencesView>("/api/references/actor", {
    method: "POST",
    body: JSON.stringify({ actor: actorId }),
    headers: JSON_HEADERS,
  });
}

// --- the timeline (post-S13 D7): every scene, earlier ones view-only, history, export ------------------

/** One scene of the scene list (GET /api/scenes), newest first. */
export interface SceneSummary {
  epoch: number;
  current: boolean;
  view_only: boolean; // an earlier scene: it can be watched and exported, not continued
  status: "initializing" | "ready" | "failed";
  mode: string;
  started_at: string;
  title: string | null; // the seed prompt, else the first direction; null for an image alone
  size: Size;
  segments: number; // segments that can still be played
  missing: number; // published segments whose video is gone (removed to stay under the media cap)
  frames: number;
  fps: number;
  duration_s: number;
  directions: number;
  preview: PreviewView | null;
  model?: SceneModelView | null; // post-S13 I8: the GPU bundle the scene started on
}

export interface ScenesView {
  current: number;
  scenes: SceneSummary[];
}

export interface MissingSegment {
  bundle_id: string;
  revision: number | null;
  reason: string;
}

/** A history entry as GET /api/scenes/{epoch} and GET /api/history return it (no verified media view). */
export interface HistoryRevision extends RevisionView {
  bundle_id?: string | null;
  segment?: boolean; // its segment can still be played
  segment_missing?: boolean; // it was published, but its video is gone
  active_take?: boolean; // post-S13 R1: it is its segment's active take (only those are in the timeline)
}

export interface SceneDetail {
  scene: SceneSummary;
  segments: SegmentView[];
  missing: MissingSegment[];
  revisions: HistoryRevision[];
  takes?: SlotView[]; // post-S13 R1
}

export interface HistoryView {
  current: number;
  revisions: HistoryRevision[];
}

export interface ExportView {
  id: string;
  epoch: number;
  state: "running" | "done" | "failed" | "downloaded" | "discarded" | "deleted"; // deleted: its scene changed (X1)
  segments: number;
  segment_revisions: (number | null)[];
  missing: MissingSegment[];
  expected_frames: number; // the player's timeline: the sum of the segments' frames
  frames: number | null; // what the joined file holds (verified equal)
  fps: number;
  duration_s: number | null;
  bytes: number | null;
  video: "copy" | "encode" | null;
  audio: string | null;
  error: string | null;
  file_name: string;
  url: string | null;
}

export function fetchScenes(): Promise<ScenesView> {
  return call<ScenesView>("/api/scenes");
}

export function fetchScene(epoch: number): Promise<SceneDetail> {
  return call<SceneDetail>(`/api/scenes/${epoch}`);
}

export function fetchHistory(): Promise<HistoryView> {
  return call<HistoryView>("/api/history");
}

export function postExport(epoch: number): Promise<ExportView> {
  return call<ExportView>(`/api/scenes/${epoch}/export`, {
    method: "POST",
    body: "{}", // a state-changing request declares its body (the loopback guard)
    headers: { "Content-Type": "application/json" },
  });
}

export function fetchExport(id: string): Promise<ExportView> {
  return call<ExportView>(`/api/exports/${encodeURIComponent(id)}`);
}

// --- deleting scenes, segments and history (post-S13 X1) ---------------------------------------------------

/** What to delete: a scene, a segment (and every later one of its scene), a history entry or take, or every scene. */
export type DeleteTarget =
  | { kind: "scene"; epoch: number }
  | { kind: "segment"; epoch: number; slot: number }
  | { kind: "entry"; revision: number }
  | { kind: "all" };

interface DeleteCounts {
  kind: "scene" | "segment" | "entry" | "take" | "all"; // the server's reading (an opening segment is its scene)
  epoch: number | null;
  epochs: number[];
  target: number | null;
  scenes: number;
  revisions: number;
  segments: number; // segments that played in the timeline
  takes: number; // other takes of segments
  entries: number; // history entries without media (failed, superseded)
  files: number;
  bytes: number;
}

export interface DeletePreview extends DeleteCounts {
  live: boolean; // it touches the current scene
  ends_scene: boolean; // the current scene goes: the app returns to "Add a starting image"
  blocked: string | null; // why it cannot be deleted right now
  clears_waiting?: number; // post-S13 W2: waiting directions that leave the queue with the scene
  in_use: { files: number; bytes: number }; // kept until playback, an export or a running job lets go
  exports: { files: number; bytes: number };
}

export interface DeleteReport extends DeleteCounts {
  ended_scene: boolean;
  bundle_ids: string[]; // segments that left the timeline
  head_bundle_id: string | null;
  freed: { files: number; bytes: number };
  deferred: { files: number; bytes: number };
}

function deleteQuery(target: DeleteTarget): string {
  const params = new URLSearchParams({ kind: target.kind });
  if (target.kind === "scene" || target.kind === "segment") params.set("epoch", String(target.epoch));
  if (target.kind === "segment") params.set("slot", String(target.slot));
  if (target.kind === "entry") params.set("revision", String(target.revision));
  return params.toString();
}

export function fetchDeletePreview(target: DeleteTarget): Promise<DeletePreview> {
  return call<DeletePreview>(`/api/deletion?${deleteQuery(target)}`);
}

function deletePath(target: DeleteTarget): string {
  switch (target.kind) {
    case "scene":
      return `/api/scenes/${target.epoch}`;
    case "segment":
      return `/api/scenes/${target.epoch}/segments/${target.slot}`;
    case "entry":
      return `/api/history/${target.revision}`;
    case "all":
      return "/api/scenes";
  }
}

export function deleteTarget(target: DeleteTarget): Promise<DeleteReport> {
  // Sent only after the confirmation dialog: the server refuses a delete without ``confirm``.
  return call<DeleteReport>(deletePath(target), { method: "DELETE", body: JSON.stringify({ confirm: true }), headers: JSON_HEADERS });
}
