// The header's progress bar for the current direction (pure; post-S13 D-ui; one bar since P1).
//
// A direction moves through phases: the director writes (CPU), the action renders (starting; the prompt encoded on the
// GPU worker while the duration head picks the length; then the worker's conditioning, diffusion, decode, encode), the
// segment is finished (packaged), the bundle publishes. The Owner (2026-11-24): "The
// three part bar for progress at the top never seems to progress past the first bar. Maybe just one progress bar would
// suffice." The old bar had one segment per step and filled only the Action segment, only during diffusion; decode,
// encode, finishing and publishing showed no fill, so it sat on its first segments, then cleared.
//
// One bar, filled by position in the known phase sequence: each phase has a fixed declared share (PHASE_SHARES, from
// C2f's live measurement on the target PC, 2026-11-24: an opening and a direction, director on, weighted to the
// direction; never measured or timed by the page), the fill is the shares of the phases already
// finished plus, inside diffusion only, the share times the worker's finished denoising steps (step of steps). A split
// direction's parts divide the bar equally, so it moves through the whole direction. The fill moves only on real
// events (a phase reported, a step finished), never on elapsed time; a phase without a count shows a striped span
// for its share, and the caller keeps the fill from going backward (advance).

import type { ActiveJob, RevisionView, StateSnapshot } from "./api";

export type Phase =
  | "director"
  | "starting"
  | "prompt"
  | "conditioning"
  | "diffusion"
  | "decode"
  | "encode"
  | "finishing"
  | "publishing";

export interface ProgressView {
  revision: number;
  direction: string; // the direction this bar belongs to (a split direction's parts share it)
  title: string; // what is running now, e.g. "Action · 6.0 s · diffusion 5/8 (part 1/3)"
  phase: Phase;
  fill: number; // 0..1: the finished share of the whole direction
  phaseEnd: number; // 0..1: where the current phase's share ends (the striped span runs from fill to here)
  counted: boolean; // the current phase has a real count (diffusion steps)
  waiting: number; // further directions waiting behind this one
  // Post-S13 W3: the video model is loading (a cold load inside the render, or the warm-up after a worker crash); the
  // page shows the elapsed time from ``loadingSince`` (epoch ms; null: from when the page first saw it).
  loading?: boolean;
  loadingSince?: number | null;
}

/** Each phase's fixed share of a direction (post-S13 P2: declared from C2f's wall-time shares on the target PC,
 * direction / opening: director 0.21 / 0.31, the prompt encoding 0.20 / 0.28, conditioning 0.03 / 0.015, diffusion
 * 0.45 / 0.30, decode 0.08 / 0.05, encode 0.02 / 0.01, finishing 0.02 / 0.03, publishing 0 / 0). */
export const PHASE_SHARES: Record<Phase, number> = {
  director: 0.25,
  starting: 0.02,
  prompt: 0.2,
  conditioning: 0.03,
  diffusion: 0.38,
  decode: 0.07,
  encode: 0.02,
  finishing: 0.02,
  publishing: 0.01,
};

const RENDER: Phase[] = ["starting", "prompt", "conditioning", "diffusion", "decode", "encode"];
const OPEN = new Set(["received", "queued", "directing", "directed", "rendering", "packaged", "validated"]);
const PHASE_TEXT: Record<string, string> = {
  encoding_prompt: "encoding the prompt", // post-S13 P2: the length prediction encodes the prompt on the worker
  end_state: "writing the end state", // post-S13 P2: the end-frame hold's director step
  end_still: "making the end still", // post-S13 P2: ... and its image-model still
  length: "length chosen", // post-S13 D6: the segment's length was predicted (or fell back to 10 s)
  accepted: "starting",
  conditioning: "conditioning",
  diffusion: "diffusion",
  decode: "decoding",
  encode: "encoding",
  switching_model: "switching model…", // post-S13 I8: the worker restarts on the scene's bundle first
  loading: "loading the video model…", // post-S13 W3: a cold model load inside the render (its own phase)
};
const RENDER_PHASES: Record<string, Phase> = {
  switching_model: "starting",
  end_state: "starting",
  end_still: "starting",
  encoding_prompt: "prompt",
  length: "conditioning", // reported once the prompt is encoded and the length chosen: the prompt's share is done
  accepted: "conditioning", // the worker took the render
  conditioning: "conditioning",
  diffusion: "diffusion",
  decode: "decode",
  encode: "encode",
  loading: "diffusion", // post-S13 W3: the transformer fills before the first step (the striped span shows it)
};

const LABELS: Record<Phase, string> = {
  director: "Director",
  starting: "Action",
  prompt: "Action",
  conditioning: "Action",
  diffusion: "Action",
  decode: "Action",
  encode: "Action",
  finishing: "Finishing",
  publishing: "Publishing",
};

/** The phases a direction goes through, in order. */
export function phasePlan(record: RevisionView | undefined, kind: string): Phase[] {
  if (kind === "literal_anchor") return ["publishing"];
  const direct = record?.direct || record?.direction_mode === "direct";
  return [...(direct ? [] : (["director"] as Phase[])), ...RENDER, "finishing", "publishing"];
}

/** "6.0 s · " for a known segment length (post-S13 D6: each segment has its own), else "". */
export function segmentSeconds(frames: number | undefined, fps = 24): string {
  if (!frames || !(frames > 0)) return "";
  const s = frames / fps;
  return `${s % 1 === 0 ? s.toFixed(0) : s.toFixed(1)} s · `;
}

function renderDetail(active: ActiveJob): { phase: Phase; text: string; fraction: number | null } {
  const p = active.progress;
  if (!p) return { phase: "starting", text: "starting", fraction: null };
  const phase = RENDER_PHASES[p.phase] ?? "starting";
  const text = PHASE_TEXT[p.phase] ?? p.phase;
  const length = p.phase === "loading" ? "" : segmentSeconds(p.frames); // post-S13 W3: the header keeps it short
  if (p.phase === "diffusion" && p.step !== null && p.steps !== null && p.steps > 0) {
    return { phase, text: `${length}${text} ${p.step}/${p.steps}`, fraction: Math.min(1, Math.max(0, p.step / p.steps)) };
  }
  return { phase, text: `${length}${text}`, fraction: null };
}

/** The progress of the direction being worked on now, or null when nothing runs (the status says Ready). */
export function progressFor(snapshot: StateSnapshot | null): ProgressView | null {
  if (!snapshot) return null;
  const records = snapshot.revisions;
  const open = records.filter((rec) => rec.epoch === snapshot.epoch && OPEN.has(rec.status));
  let revision: number | null = null;
  let detail: { phase: Phase; text: string; fraction: number | null } | null = null;
  let loading = false;
  let loadingSince: number | null = null;
  const active = snapshot.rendering.active;
  const recovery = snapshot.gpu?.recovery ?? null;
  if (active) {
    revision = active.revision;
    if (active.stage === "render") detail = renderDetail(active);
    else if (active.stage === "package") detail = { phase: "finishing", text: "", fraction: null };
    else detail = { phase: "publishing", text: "", fraction: null }; // publish, or a literal opening's anchor
    loading = active.stage === "render" && active.progress?.phase === "loading";
  } else {
    const directing = open.find((rec) => rec.status === "directing");
    if (directing) {
      revision = directing.revision;
      detail = { phase: "director", text: "writing the prompt", fraction: null };
    } else if (recovery && recovery.rerun !== null && (recovery.phase === "restarting" || recovery.phase === "loading")) {
      // Post-S13 W3: after a crash the re-run waits for the worker: restarting it, then loading the video model.
      revision = recovery.rerun;
      loading = recovery.phase === "loading";
      loadingSince = loading && recovery.ready_at ? recovery.ready_at * 1000 : null;
      detail = { phase: "starting", text: loading ? PHASE_TEXT.loading : "restarting the video worker…", fraction: null };
    }
  }
  if (revision === null || detail === null) return null;
  const record = records.find((rec) => rec.revision === revision);
  const kind = active?.kind ?? record?.kind ?? "continuation";
  const phases = phasePlan(record, kind);
  const total = phases.reduce((sum, p) => sum + PHASE_SHARES[p], 0);
  const at = Math.max(0, phases.indexOf(detail.phase));
  const start = phases.slice(0, at).reduce((sum, p) => sum + PHASE_SHARES[p], 0) / total;
  const share = PHASE_SHARES[phases[at]] / total;
  const within = start + share * (detail.fraction ?? 0);
  // A split direction's parts divide the bar equally (part n of m covers its own n-th of it).
  const part = record?.part && record.part.count > 1 ? record.part : null;
  // Rounded to a millionth: the same point reached through different sums (the last diffusion step, decoding's
  // start) must compare equal, never a float's width apart.
  const scale = (x: number) => Math.round((part ? (part.index - 1 + x) / part.count : x) * 1e6) / 1e6;
  const label = detail.text ? `${LABELS[detail.phase]} · ${detail.text}` : LABELS[detail.phase];
  return {
    revision,
    direction: part ? `${snapshot.epoch}:d${part.direction}` : `${snapshot.epoch}:r${revision}`,
    title: label + (part ? ` (part ${part.index}/${part.count})` : ""),
    phase: detail.phase,
    fill: scale(within),
    phaseEnd: scale(start + share),
    counted: detail.fraction !== null,
    waiting: open.filter((rec) => rec.revision !== revision).length,
    ...(loading ? { loading: true, loadingSince } : {}),
  };
}

/** The bar never goes backward within a direction: ``next`` with its fill raised to ``previous``'s. */
export function advance(previous: ProgressView | null, next: ProgressView | null): ProgressView | null {
  if (!next || !previous || previous.direction !== next.direction || next.fill >= previous.fill) return next;
  return { ...next, fill: previous.fill, phaseEnd: Math.max(next.phaseEnd, previous.fill) };
}
