// The header's progress bar for the current direction (pure; post-S13 D-ui).
//
// A direction moves through steps: the director writes (CPU), the action renders (GPU: conditioning,
// diffusion, decode, encode), the action is packaged, the idle renders, the bundle publishes. A step
// is determinate only where a real count exists: inside the diffusion phase the GPU worker reports
// finished denoising steps (step of steps). Every other step is shown as running without a fraction;
// nothing here is ever derived from elapsed time.

import type { ActiveJob, RevisionView, StateSnapshot } from "./api";

export type StepState = "done" | "active" | "pending";

export interface ProgressStep {
  key: "director" | "action" | "package" | "idle" | "publish";
  label: string;
  state: StepState;
  fraction: number | null; // 0..1 only when a real count exists (diffusion steps), else null
}

export interface ProgressView {
  revision: number;
  title: string; // what is running now, e.g. "Rendering action · diffusion 5/11"
  steps: ProgressStep[];
  waiting: number; // further directions waiting behind this one
}

const OPEN = new Set(["received", "queued", "directing", "directed", "rendering", "packaged", "validated"]);
const PHASE_TEXT: Record<string, string> = {
  accepted: "starting",
  conditioning: "conditioning",
  diffusion: "diffusion",
  decode: "decoding",
  encode: "encoding",
};

function plan(record: RevisionView | undefined, kind: string): ProgressStep["key"][] {
  if (kind === "literal_anchor") return ["idle", "publish"];
  const direct = record?.direct || record?.direction_mode === "direct";
  const steps: ProgressStep["key"][] = direct ? [] : ["director"];
  return [...steps, "action", "package", "idle", "publish"];
}

const LABELS: Record<ProgressStep["key"], string> = {
  director: "Director",
  action: "Action",
  package: "Finishing",
  idle: "Idle",
  publish: "Publishing",
};

function renderDetail(active: ActiveJob): { text: string; fraction: number | null } {
  const p = active.progress;
  if (!p) return { text: "starting", fraction: null };
  const phase = PHASE_TEXT[p.phase] ?? p.phase;
  if (p.phase === "diffusion" && p.step !== null && p.steps !== null && p.steps > 0) {
    return { text: `${phase} ${p.step}/${p.steps}`, fraction: Math.min(1, Math.max(0, p.step / p.steps)) };
  }
  return { text: phase, fraction: null };
}

/** The progress of the direction being worked on now, or null when nothing runs (the status says Ready). */
export function progressFor(snapshot: StateSnapshot | null): ProgressView | null {
  if (!snapshot) return null;
  const r = snapshot.rendering;
  const records = snapshot.revisions;
  const open = records.filter((rec) => rec.epoch === snapshot.epoch && OPEN.has(rec.status));
  let revision: number | null = null;
  let current: ProgressStep["key"] | null = null;
  let detail: { text: string; fraction: number | null } = { text: "", fraction: null };
  const active = r.active;
  if (active) {
    revision = active.revision;
    if (active.stage === "render") {
      current = "action";
      detail = renderDetail(active);
    } else if (active.stage === "idle") {
      current = "idle";
      detail = active.progress ? renderDetail(active) : { text: "starting", fraction: null };
    } else if (active.stage === "package") {
      current = "package";
    } else {
      current = "publish";
    }
  } else {
    const directing = open.find((rec) => rec.status === "directing");
    if (directing) {
      revision = directing.revision;
      current = "director";
      detail = { text: "writing the prompt", fraction: null };
    }
  }
  if (revision === null || current === null) return null;
  const record = records.find((rec) => rec.revision === revision);
  const kind = active?.kind ?? record?.kind ?? "continuation";
  const keys = plan(record, kind);
  const at = keys.indexOf(current);
  const steps = keys.map<ProgressStep>((key, i) => ({
    key,
    label: LABELS[key],
    state: at < 0 || i > at ? "pending" : i < at ? "done" : "active",
    fraction: i === at ? detail.fraction : i < at ? 1 : 0,
  }));
  const title = detail.text ? `${LABELS[current]} · ${detail.text}` : LABELS[current];
  const waiting = open.filter((rec) => rec.revision !== revision).length;
  return { revision, title, steps, waiting };
}
