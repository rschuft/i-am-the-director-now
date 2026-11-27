// The models an operation needs and the app's one model download (models/downloads.py): pure rules for the question
// every operation asks (ModelsQuestion) and the download bar (DownloadBar).

/** A size as the server's question writes it: "1.8 TB", "42.0 GB", "444 MB" (decimal units). */
export function decimalSize(bytes: number | null | undefined): string {
  const b = Math.max(0, bytes ?? 0);
  if (b >= 1e12) return `${(b / 1e12).toFixed(1)} TB`;
  return b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${Math.round(b / 1e6)} MB`;
}

export interface NeededModelLike {
  label: string;
  size_text: string;
  drive: string;
  free_bytes: number;
}

/** One line of the question per model: "LTX-2.5 dev transformer · 42.0 GB · D: has 120.3 GB free". */
export function neededModelText(m: NeededModelLike): string {
  return `${m.label} · ${m.size_text} · ${m.drive} has ${decimalSize(m.free_bytes)} free`;
}

/** A gated repository's license page (opened in the browser; the address is never shown as text). */
export interface LicenseLink {
  repo: string;
  url: string;
}

/** W16c: why a yes could not download yet: not signed in, a license not accepted, or no answer from Hugging Face. */
export interface AccessProblem {
  state: "not_signed_in" | "license" | "network" | string;
  text: string;
  name?: string | null;
  repos?: { repo: string; url: string; accepted: boolean | null }[];
}

export const TOKENS_URL = "https://huggingface.co/settings/tokens";

export interface ModelsOfferLike {
  licenses?: LicenseLink[]; // the gated repositories this download needs
  access?: AccessProblem | null; // after a yes: what to do first (Check again asks once more)
  operation?: string; // training | length | hold | sheet | generate | fit | identity | scene-model | detection
  operations?: string[]; // a question for several operations at once (a new scene)
  subject?: string;
  models: NeededModelLike[];
  enough_space: boolean;
  text: string;
  no_text?: string; // what No means for this operation
  space_text: string | null;
}

/** The question in a refused request's body (409 ``models_needed``), or in an answer that asks (a picture added
 * without the face detector), or null. */
export function modelsOfferFrom(body: unknown): ModelsOfferLike | null {
  if (!body || typeof body !== "object" || !("models_needed" in body)) return null;
  const offer = (body as { models_needed: unknown }).models_needed;
  if (!offer || typeof offer !== "object" || !Array.isArray((offer as { models?: unknown }).models)) return null;
  return offer as ModelsOfferLike;
}

/** Whether an accepted request only started the download it waits for (202 ``download``, ``waiting``). */
export function isWaiting(body: unknown): boolean {
  return Boolean(body && typeof body === "object" && (body as { waiting?: unknown }).waiting === true);
}

export interface DownloadLike {
  running: boolean;
  state: string;
  operation?: string;
  subject?: string;
  model?: string;
  index?: number;
  count?: number;
  done_bytes?: number;
  total_bytes?: number;
  percent?: number | null;
  message?: string;
  kind?: string;
  licenses?: LicenseLink[]; // an access failure's license pages
}

/** The download's line: "Downloading LTX-2.5 dev transformer (1 of 2) · 12.3 of 42.5 GB · 29%". */
export function downloadProgressText(d: DownloadLike): string {
  const which = d.count && d.count > 1 ? ` (${d.index} of ${d.count})` : "";
  if (d.state === "verifying") return `Verifying ${d.model ?? "the download"}${which}`;
  const total = d.total_bytes ?? 0;
  const done = Math.min(d.done_bytes ?? 0, total);
  const parts = [`Downloading ${d.model ?? "the models"}${which}`];
  if (total > 0) {
    parts.push(total >= 1e9 ? `${(done / 1e9).toFixed(1)} of ${decimalSize(total)}` : `${decimalSize(done)} of ${decimalSize(total)}`);
    parts.push(`${Math.floor((100 * done) / total)}%`);
  }
  return parts.join(" · ");
}

/** The fraction the download's bar shows (null: no bar). */
export function downloadFraction(d: DownloadLike): number | null {
  if (!d.running || !d.total_bytes) return null;
  return Math.max(0, Math.min(1, (d.done_bytes ?? 0) / d.total_bytes));
}

/** What the app-wide bar says a download is for: "for Automatic segment lengths" (none for a training: the Cast
 * shows its own). */
export function downloadPurpose(d: DownloadLike): string | null {
  return d.subject ? `For ${d.subject.charAt(0).toLowerCase()}${d.subject.slice(1)}` : null;
}

/** The answer to a question: Download (yes) and the decline button's words ("No" for an operation that goes on
 * without the model, "Cancel" for one that then does not run). */
export function declineLabel(offer: ModelsOfferLike): string {
  const ops = offer.operations ?? (offer.operation ? [offer.operation] : []);
  return ops.some((op) => op === "length" || op === "hold" || op === "detection") ? "No" : "Cancel";
}

/** A finished download's operation, once the bar saw it end without a failure (the page then reloads what it shows). */
export function finishedOperation(before: DownloadLike | null, after: DownloadLike | null): string | null {
  if (!before?.running) return null;
  if (after && (after.running || after.state === "failed" || after.state === "cancelled")) return null;
  return before.operation ?? null;
}

// What a request that waits for its models says until they are there.
export const WAITING_DIRECTION = "Downloading the model it needs; the direction is sent when it is ready.";
export const WAITING_SCENE = "Downloading the models it needs; the scene starts when they are ready.";
export const WAITING_HOLD = "Downloading the image model; Preserve styling turns on when it is ready.";
export const WAITING_IDENTITY = "Downloading the LoRA identity hold needs; it turns on when it is ready, without a restart.";
export const WAITING_PICTURE = "Downloading the models it needs; the picture is made when they are ready.";

/** The license pages a question shows (an access problem's not-yet-accepted ones first, else every gated one). */
export function licenseLinks(offer: ModelsOfferLike): LicenseLink[] {
  const pending = (offer.access?.repos ?? []).filter((r) => r.accepted === false).map((r) => ({ repo: r.repo, url: r.url }));
  return pending.length > 0 ? pending : (offer.licenses ?? []);
}
