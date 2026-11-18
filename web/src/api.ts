// Loopback API client (same origin; the HttpOnly launch-token cookie is sent automatically).

export interface MediaView {
  bundle_id: string;
  kind: string;
  action_url: string | null;
  idle_url: string | null;
  anchor_url?: string;
  anchor_sha256?: string;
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
  direction_mode: string | null;
  director_failure: string | null;
  error: string | null;
  idle_source: string | null;
  media: MediaView | null;
}

export interface Profile {
  width: number;
  height: number;
  fps: number;
}

export interface StateSnapshot {
  stream: string;
  seq: number;
  epoch: number;
  mode: string | null;
  epoch_status: "none" | "initializing" | "ready" | "failed";
  preview: PreviewView | null;
  current: (MediaView & { revision: number | null }) | null;
  rendering: {
    active: { revision: number; stage: string; kind: string } | null;
    pending_revision: number | null;
    director_busy: boolean;
  };
  revisions: RevisionView[];
  preferences: Profile;
  profiles: Profile[];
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

export function postSeed(image: File, seedPrompt: string): Promise<SeedAccepted> {
  const form = new FormData();
  form.append("image", image, image.name || "image");
  if (seedPrompt.trim()) form.append("seed_prompt", seedPrompt);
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

export function postScene(instruction: string): Promise<SceneAccepted> {
  return call<SceneAccepted>("/api/scene", {
    method: "POST",
    body: JSON.stringify({ instruction }),
    headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey() },
  });
}

export function patchPreferences(profile: Profile): Promise<unknown> {
  return call("/api/preferences", {
    method: "PATCH",
    body: JSON.stringify(profile),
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
