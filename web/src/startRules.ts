// (the Owner's requests of 2026-11-24): three ways to begin a scene. Pure rules of the starting-image
// panel: which modes can be picked, what the buttons say, when Start scene is possible and what the progress line says.

import type { KeyframeView } from "./apiKeyframes";

export type StartMode = "fill" | "fit" | "generate";
// (the Owner's decision of 2026-11-25): how Fit fills the empty sides. Blurred sides needs no image model;
// outpaint: the image model paints them. (the Owner's decision of 2026-11-25): the server says which is in
// use (``fit_mode``: the user's last choice, else outpaint when it takes the green-border path, else blurred sides);
// DEFAULT_FIT_MODE is only what the panel assumes before the server answered.
export type FitMode = "blurred" | "outpaint";
export const DEFAULT_FIT_MODE: FitMode = "blurred";

export interface StartModeView {
  id: StartMode;
  label: string;
  available: boolean;
  note: string | null; // why not, when unavailable
  model: { id: string; family: string; label: string } | null;
  notes: string[]; // what the user's picks changed
  caveat?: string | null; // a mode that did not pass its measured test (still offered, experimental)
  download?: boolean; // not installed, but making a picture asks to download its model first
}

/** One of Fit's ways to fill the sides: available or why not, the model (outpaint), its caveat. */
export interface FitModeView {
  id: FitMode;
  label: string;
  available: boolean;
  note: string | null;
  model: { id: string; family: string; label: string } | null;
  notes: string[];
  caveat?: string | null;
  green?: boolean; // outpaint takes the green-border path (klein + its outpaint LoRA)
  download?: boolean; // its models are not installed: Fit asks to download them first
}

export interface StartJobView {
  job_id: string;
  mode: "fit" | "generate";
  state: string;
  label: string;
  attempt: number;
  seed: number;
  step: number | null;
  steps: number | null;
  fraction: number | null;
  message: string | null;
  model: { id: string; family: string; revision: string | null } | null;
  running: boolean;
  rendering_paused: boolean;
  cut_done: number | null;
  cut_total: number | null;
  fit_mode?: FitMode | null;
  kept?: KeyframeView | null; // W86: the picture its job kept in its place (an end picture's, made by Generate)
}

export interface StartResultView {
  job_id: string;
  mode: "fit" | "generate";
  url: string;
  size: [number, number];
  attempt: number;
  seed: number | null;
  model: { id: string; family: string } | null;
  prompt: string | null;
  text: string | null;
  actors: string[];
  box: { x: number; y: number; w: number; h: number } | null;
  exact: boolean;
  fit_mode?: FitMode | null; // how a Fit result's sides were filled
  notes: string[];
  sha256: string;
  kept?: string; // W86: the kept starting picture's id (a draft the server keeps; Start scene starts from it)
}

export interface StartView {
  modes: StartModeView[];
  running: StartJobView | null;
  last: StartJobView | null;
  result: StartResultView | null;
  paused_note: string | null;
  max_actors: number;
  max_text_chars: number;
  actors_caveat?: string | null; // Generate with actors did not pass its measured test
  fit_modes?: FitModeView[]; // Fit's ways to fill the sides
  fit_mode?: FitMode; // the user's last choice (a preference)
}

/** The Fit mode in use, as the server decides it (the user's last choice, else outpaint on the green
 * path, else blurred sides); blurred sides before the server answered. */
export function fitModeOf(view: StartView | null): FitMode {
  return view?.fit_mode === "outpaint" ? "outpaint" : DEFAULT_FIT_MODE;
}

/** What the server says about one Fit mode (available, model, caveat), or null before it answered. */
export function fitModeView(view: StartView | null, fitMode: FitMode): FitModeView | null {
  return view?.fit_modes?.find((m) => m.id === fitMode) ?? null;
}

/** The experimental note a mode shows (its measured result), or null; Fit's is its outpaint's. */
export function caveatFor(view: StartView | null, mode: StartMode, actors: number, fitMode: FitMode = DEFAULT_FIT_MODE): string | null {
  if (mode === "fit") return fitModeView(view, fitMode)?.caveat ?? null;
  const own = view?.modes.find((m) => m.id === mode)?.caveat ?? null;
  if (own) return own;
  return mode === "generate" && actors > 0 ? (view?.actors_caveat ?? null) : null;
}

export const MODE_HELP: Record<StartMode, string> = {
  fill: "Fill: the photo is cut to the scene's shape (the part you choose).",
  fit: "Fit: the whole photo, its pixels unchanged; the image model paints the empty sides, or they are a blurred copy of it.",
  generate: "Generate: the image model makes the starting image from your words (and the actors you pick).",
};

export const FIT_MODE_HELP: Record<FitMode, string> = {
  blurred: "Blurred sides: the empty sides are a blurred, darker copy of the photo, made at once without the image model.",
  outpaint: "Outpaint (experimental): the image model paints the empty sides; the edge between the photo and the sides may show.",
};

/** Outpaint's help on the green-border path (klein with its outpaint LoRA, matched to the photo). */
export const GREEN_OUTPAINT_HELP =
  "Outpaint: the image model paints the empty sides to continue the scene, matched to your photo's colours.";

/** A mode whose model is not installed is still offered: making the picture asks to download it first. */
export const ASKS_DOWNLOAD = "Its image model is not downloaded yet: making the picture asks to download it first.";

/** Fit's mode buttons: each one's label, whether it can be picked and why not. */
export function fitModeChoices(view: StartView | null): { id: FitMode; label: string; disabled: boolean; title: string }[] {
  return (["blurred", "outpaint"] as FitMode[]).map((id) => {
    const m = fitModeView(view, id);
    const label = m?.label ?? { blurred: "Blurred sides", outpaint: "Outpaint" }[id];
    if (id === "blurred") return { id, label, disabled: false, title: FIT_MODE_HELP.blurred };
    if (!m) return { id, label, disabled: true, title: "Checking the image models…" };
    if (!m.available && !m.download) return { id, label, disabled: true, title: m.note ?? "Not available" };
    if (!m.available) return { id, label, disabled: false, title: `${FIT_MODE_HELP.outpaint} ${ASKS_DOWNLOAD}` };
    const help = m.green ? GREEN_OUTPAINT_HELP : FIT_MODE_HELP.outpaint;
    return { id, label, disabled: false, title: `${help} (${m.model?.id ?? "image model"})` };
  });
}

/** The mode buttons: each one's label, whether it can be picked and why not. */
export function modeChoices(view: StartView | null): { id: StartMode; label: string; disabled: boolean; title: string }[] {
  const byId = new Map((view?.modes ?? []).map((m) => [m.id, m]));
  return (["fill", "fit", "generate"] as StartMode[]).map((id) => {
    const mode = byId.get(id);
    const label = mode?.label ?? { fill: "Fill", fit: "Fit", generate: "Generate" }[id];
    if (id === "fill") return { id, label, disabled: false, title: MODE_HELP.fill };
    if (!mode) return { id, label, disabled: true, title: "Checking the image models…" };
    if (!mode.available && !mode.download) return { id, label, disabled: true, title: mode.note ?? "Not available" };
    if (id === "fit") return { id, label, disabled: false, title: MODE_HELP.fit }; // blurred needs no model
    if (!mode.available) return { id, label, disabled: false, title: `${MODE_HELP[id]} ${ASKS_DOWNLOAD}` };
    return { id, label, disabled: false, title: `${MODE_HELP[id]} (${mode.model?.id ?? "image model"})` };
  });
}

/** The result shown for ``mode``: only a finished result of that mode, made for the current input (``key``). */
export function resultFor(view: StartView | null, mode: StartMode, madeFor: Record<string, string>, key: string): StartResultView | null {
  const result = view?.result ?? null;
  if (!result || mode === "fill" || result.mode !== mode) return null;
  return madeFor[result.job_id] === key ? result : null;
}

/** W86 (ruling C4): the server's kept starting picture (the next new scene's storyboard ``start``, its record made by
 * Fit or Generate) as the panel shows a made picture; null: none, or one made another way (an upload's cut). */
export function keptResult(start: { id: string; url: string; sha256: string; width: number; height: number; made: unknown } | null): StartResultView | null {
  const made = (start?.made ?? null) as { start_record?: Record<string, unknown>; job_id?: string } | null;
  const record = made?.start_record;
  if (!start || !record || (record.mode !== "fit" && record.mode !== "generate")) return null;
  const actors = Array.isArray(record.actors)
    ? record.actors.map((a) => (typeof a === "string" ? a : String((a as { actor_id?: unknown }).actor_id ?? ""))).filter((a) => a !== "")
    : [];
  const text = (key: string) => (typeof record[key] === "string" ? (record[key] as string) : null);
  return {
    job_id: typeof made?.job_id === "string" ? made.job_id : "",
    kept: start.id,
    mode: record.mode,
    url: start.url,
    size: [start.width, start.height],
    attempt: typeof record.attempt === "number" ? record.attempt : 0,
    seed: typeof record.seed === "number" ? record.seed : null,
    model: (record.model as StartResultView["model"]) ?? null,
    prompt: text("prompt"),
    text: text("text"),
    actors,
    box: (record.box as StartResultView["box"]) ?? null,
    exact: Boolean(record.exact),
    fit_mode: record.fit_mode === "outpaint" || record.fit_mode === "blurred" ? record.fit_mode : null,
    notes: Array.isArray(record.selection_notes) ? (record.selection_notes as string[]) : [],
    sha256: start.sha256,
  };
}

/** W86: a Generate picture kept in an end-picture place (``picture``: the job's ``kept``, or the place's result not used
 * yet) as the Generate panel shows a made picture; ``job``: the job that made it now (its input decides whether it is
 * shown), null for one made before. */
export function generatedResult(picture: KeyframeView, job: StartJobView | null): StartResultView {
  const made = picture.made as Record<string, unknown>;
  const model = made.model as { id?: unknown; family?: unknown } | null | undefined;
  return {
    job_id: job?.job_id ?? "",
    kept: picture.id,
    mode: "generate",
    url: picture.url,
    size: [picture.width, picture.height],
    attempt: typeof made.attempt === "number" ? made.attempt : 0,
    seed: typeof made.seed === "number" ? made.seed : null,
    model: model && typeof model.id === "string" ? { id: model.id, family: String(model.family ?? "") } : null,
    prompt: null,
    text: typeof made.text === "string" ? made.text : null,
    actors: Array.isArray(made.actors) ? made.actors.filter((a): a is string => typeof a === "string") : [],
    box: null,
    exact: false,
    fit_mode: null,
    notes: [],
    sha256: picture.sha256,
  };
}

/** The picture the panel shows for ``mode``: a result made for the current input, else W86's kept starting picture
 * when it is that mode's: the one this page asked for only while its input is unchanged; one from before (another tab,
 * an earlier launch) unless a new photo was chosen for Fit. */
export function shownResult(view: StartView | null, kept: StartResultView | null, mode: StartMode, madeFor: Record<string, string>,
  key: string, hasFile: boolean): StartResultView | null {
  const own = resultFor(view, mode, madeFor, key);
  if (own || !kept || mode === "fill" || kept.mode !== mode) return own;
  if (kept.job_id !== "" && kept.job_id in madeFor) return madeFor[kept.job_id] === key ? kept : null;
  return mode === "fit" && hasFile ? null : kept;
}

/** The input a result belongs to: Fit's chosen file and Fit mode, Generate's words and actors. */
export function inputKey(mode: StartMode, file: File | null, text: string, actors: string[], fitMode: FitMode = DEFAULT_FIT_MODE): string {
  if (mode === "fit") return file ? `fit:${fitMode}:${file.name}:${file.size}:${file.lastModified}` : "";
  if (mode === "generate") return `generate:${text.replace(/\s+/g, " ").trim()}|${actors.join(",")}`;
  return "";
}

/** The next attempt (the seed): one more than the shown result's for *again*, else 0. */
export function nextAttempt(result: StartResultView | null): number {
  return result ? result.attempt + 1 : 0;
}

/** The make button's words; null: no button (blurred sides are the same every time, so there is no "again"). */
export function makeLabel(mode: StartMode, result: StartResultView | null, fitMode: FitMode = DEFAULT_FIT_MODE): string | null {
  if (mode === "fit" && fitMode === "blurred") return result ? null : "Blur the sides";
  if (mode === "fit") return result ? "Fill again" : "Fill the sides";
  return result ? "Generate again" : "Generate";
}

/** Whether Start scene can be pressed. */
export function canStart(mode: StartMode, file: File | null, result: StartResultView | null, running: boolean): boolean {
  if (running) return false;
  if (mode === "fill") return file !== null;
  return result !== null;
}

/** What the progress line says about a running (or just ended) job. */
export function jobLine(job: StartJobView | null): string | null {
  if (!job) return null;
  if (job.state === "rendering" && job.steps) return `${job.label} · step ${job.step ?? 0} of ${job.steps}`;
  if (job.state === "cutting" && job.cut_total) return `${job.label} (${job.cut_done ?? 0} of ${job.cut_total})`;
  if (job.running) return `${job.label}…`;
  return job.message;
}

/** Keep asking the server while a job runs. */
export function shouldPoll(view: StartView | null): boolean {
  return Boolean(view?.running);
}
