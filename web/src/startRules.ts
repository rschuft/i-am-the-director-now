// Post-S13 S1 (the Owner's requests of 2026-11-24): three ways to begin a scene. Pure rules of the starting-image
// panel: which modes can be picked, what the buttons say, when Start scene is possible and what the progress line says.

export type StartMode = "fill" | "fit" | "generate";

export interface StartModeView {
  id: StartMode;
  label: string;
  available: boolean;
  note: string | null; // why not, when unavailable
  model: { id: string; family: string; label: string } | null;
  notes: string[]; // what the Owner's picks changed
  caveat?: string | null; // a mode that did not pass its measured test (still offered, experimental)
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
  notes: string[];
  sha256: string;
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
}

/** The experimental note a mode shows (its measured result), or null. */
export function caveatFor(view: StartView | null, mode: StartMode, actors: number): string | null {
  const own = view?.modes.find((m) => m.id === mode)?.caveat ?? null;
  if (own) return own;
  return mode === "generate" && actors > 0 ? (view?.actors_caveat ?? null) : null;
}

export const MODE_HELP: Record<StartMode, string> = {
  fill: "Fill: the photo is cut to the scene's shape (the part you choose).",
  fit: "Fit: the whole photo, nothing cut; the image model paints the empty sides. The photo's own pixels stay as they are.",
  generate: "Generate: the image model makes the starting image from your words (and the actors you pick).",
};

/** The mode buttons: each one's label, whether it can be picked and why not. */
export function modeChoices(view: StartView | null): { id: StartMode; label: string; disabled: boolean; title: string }[] {
  const byId = new Map((view?.modes ?? []).map((m) => [m.id, m]));
  return (["fill", "fit", "generate"] as StartMode[]).map((id) => {
    const mode = byId.get(id);
    const label = mode?.label ?? { fill: "Fill", fit: "Fit", generate: "Generate" }[id];
    if (id === "fill") return { id, label, disabled: false, title: MODE_HELP.fill };
    if (!mode) return { id, label, disabled: true, title: "Checking the image models…" };
    if (!mode.available) return { id, label, disabled: true, title: mode.note ?? "Not available" };
    return { id, label, disabled: false, title: `${MODE_HELP[id]} (${mode.model?.id ?? "image model"})` };
  });
}

/** The result shown for ``mode``: only a finished result of that mode, made for the current input (``key``). */
export function resultFor(view: StartView | null, mode: StartMode, madeFor: Record<string, string>, key: string): StartResultView | null {
  const result = view?.result ?? null;
  if (!result || mode === "fill" || result.mode !== mode) return null;
  return madeFor[result.job_id] === key ? result : null;
}

/** The input a result belongs to: Fit's chosen file, Generate's words and actors. */
export function inputKey(mode: StartMode, file: File | null, text: string, actors: string[]): string {
  if (mode === "fit") return file ? `fit:${file.name}:${file.size}:${file.lastModified}` : "";
  if (mode === "generate") return `generate:${text.replace(/\s+/g, " ").trim()}|${actors.join(",")}`;
  return "";
}

/** The next attempt (the seed): one more than the shown result's for *again*, else 0. */
export function nextAttempt(result: StartResultView | null): number {
  return result ? result.attempt + 1 : 0;
}

/** The make button's words. */
export function makeLabel(mode: StartMode, result: StartResultView | null): string {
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
