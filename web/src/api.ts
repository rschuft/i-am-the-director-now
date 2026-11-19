// Loopback API client (same origin; the HttpOnly launch-token cookie is sent automatically).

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
  default?: boolean;
}

/** The GPU worker's latest progress of the active job's render. */
export interface RenderProgressView {
  render: string;
  phase: string; // accepted | conditioning | diffusion | decode | encode
  step: number | null;
  steps: number | null;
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
  segments: SegmentView[]; // every playable segment of the scene, oldest first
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

export function postSeed(image: File, seedPrompt: string, direct = false): Promise<SeedAccepted> {
  const form = new FormData();
  form.append("image", image, image.name || "image");
  if (seedPrompt.trim()) form.append("seed_prompt", seedPrompt);
  if (direct) form.append("direct", "true");
  return call<SeedAccepted>("/api/seed", {
    method: "POST",
    body: form,
    headers: { "Idempotency-Key": idempotencyKey() },
  });
}

export interface SceneAccepted {
  revision: number;
  epoch: number | null;
  status: string | null;
  instruction: string;
}

export function postScene(instruction: string, direct = false): Promise<SceneAccepted> {
  return call<SceneAccepted>("/api/scene", {
    method: "POST",
    body: JSON.stringify({ instruction, direct }),
    headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey() },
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

export interface SettingsView {
  prompts: PromptSetting[];
  size: { next: Size; scene: Size | null; choices: Profile[]; applies_to: string };
  prompts_apply_to: string;
}

export function fetchSettings(): Promise<SettingsView> {
  return call<SettingsView>("/api/settings");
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
