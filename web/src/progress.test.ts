import { describe, expect, it } from "vitest";
import type { ActiveJob, RevisionView, ServerEvent, StateSnapshot } from "./api";
import { initialModel, reduceModel, type Model, type ModelAction } from "./model";
import { advance, PHASE_SHARES, phasePlan, progressFor, type ProgressView } from "./progress";

function revision(n: number, kind: string, status: string, patch: Partial<RevisionView> = {}): RevisionView {
  return {
    revision: n,
    epoch: 1,
    kind,
    status,
    instruction: "x",
    resolved_prompt: null,
    direction_mode: null,
    director_failure: null,
    error: null,
    media: null,
    ...patch,
  };
}

function snapshot(patch: Partial<StateSnapshot> = {}): StateSnapshot {
  return {
    stream: "s1",
    seq: 0,
    epoch: 1,
    mode: "literal_anchor",
    epoch_status: "ready",
    preview: null,
    segments: [],
    current: null,
    rendering: { active: null, pending_revision: null, director_busy: false },
    revisions: [],
    preferences: { width: 576, height: 320, fps: 24 },
    profiles: [{ width: 576, height: 320, fps: 24 }],
    last_error: null,
    ...patch,
  };
}

function active(stage: string, progress: ActiveJob["progress"] = null, revision = 2): ActiveJob {
  return { revision, stage, kind: "continuation", progress };
}

const idle = { pending_revision: null, director_busy: false };

function at(rec: RevisionView, job: ActiveJob | null): StateSnapshot {
  return snapshot({ revisions: [rec], rendering: { active: job, ...idle } });
}

function renderAt(phase: string, step: number | null = null, steps: number | null = null, n = 2): ActiveJob {
  return active("render", { render: "action", phase, step, steps }, n);
}

/** Every snapshot a direction goes through, in order, as the runtime, the coordinator and the worker report it. */
function journey(rec: RevisionView, n = 2): StateSnapshot[] {
  const directing = { ...rec, status: "directing" };
  const rendering = { ...rec, status: "rendering" };
  const out: StateSnapshot[] = [];
  if (!(rec.direct || rec.direction_mode === "direct")) out.push(at(directing, null));
  out.push(at(rendering, active("render", null, n)));
  out.push(at(rendering, renderAt("encoding_prompt", null, null, n))); // post-S13 P2: the length prediction
  out.push(at(rendering, active("render", { render: "action", phase: "length", step: null, steps: null, frames: 144 }, n)));
  out.push(at(rendering, renderAt("accepted", null, null, n)));
  out.push(at(rendering, renderAt("conditioning", null, null, n)));
  out.push(at(rendering, renderAt("diffusion", null, null, n)));
  for (let step = 1; step <= 8; step += 1) out.push(at(rendering, renderAt("diffusion", step, 8, n)));
  out.push(at(rendering, renderAt("decode", null, null, n)));
  out.push(at(rendering, renderAt("encode", null, null, n)));
  out.push(at(rendering, active("package", null, n)));
  out.push(at(rendering, active("publish", null, n)));
  return out;
}

function fills(views: (ProgressView | null)[]): number[] {
  return views.map((v) => v?.fill ?? -1);
}

function neverBackward(values: number[]): boolean {
  return values.every((v, i) => i === 0 || v >= values[i - 1]);
}

function strictlyRising(values: number[]): boolean {
  return values.every((v, i) => i === 0 || v > values[i - 1]);
}

describe("progress bar (post-S13 P1: one bar; P2: measured shares)", () => {
  it("is absent when nothing runs (the status says Ready)", () => {
    expect(progressFor(null)).toBeNull();
    expect(progressFor(snapshot({ revisions: [revision(1, "literal_anchor", "published")] }))).toBeNull();
  });

  it("declares its shares from C2f's live measurement (they fill the whole bar)", () => {
    expect(PHASE_SHARES).toEqual({
      director: 0.25,
      starting: 0.02,
      prompt: 0.2,
      conditioning: 0.03,
      diffusion: 0.38,
      decode: 0.07,
      encode: 0.02,
      finishing: 0.02,
      publishing: 0.01,
    });
    expect(Object.values(PHASE_SHARES).reduce((a, b) => a + b, 0)).toBeCloseTo(1);
  });

  it("fills forward through every phase of a direction with the director on", () => {
    const views = journey(revision(2, "continuation", "rendering")).map(progressFor);
    expect(views.every((v) => v !== null)).toBe(true);
    expect(views.map((v) => v?.phase)).toEqual([
      "director",
      "starting",
      "prompt",
      "conditioning",
      "conditioning",
      "conditioning",
      "diffusion",
      "diffusion",
      "diffusion",
      "diffusion",
      "diffusion",
      "diffusion",
      "diffusion",
      "diffusion",
      "diffusion",
      "decode",
      "encode",
      "finishing",
      "publishing",
    ]);
    const f = fills(views);
    expect(f[0]).toBe(0); // the director has written nothing yet
    expect(neverBackward(f)).toBe(true);
    // Every phase change and every diffusion step moves the fill; the length and accepted reports stay at the
    // conditioning's start, and the last step ends the diffusion share exactly where decoding starts.
    expect(strictlyRising([f[0], f[1], f[2], f[3], ...f.slice(6, 14), f[15], f[16], f[17], f[18]])).toBe(true);
    expect([f[3], f[4], f[5]]).toEqual([f[3], f[3], f[3]]);
    expect(f[14]).toBeCloseTo(f[15]);
    expect(f[1]).toBeCloseTo(PHASE_SHARES.director); // the director's share is done once the render starts
    expect(f[3] - f[2]).toBeCloseTo(PHASE_SHARES.prompt); // the prompt encoded: its share is done
    expect(f[18]).toBeCloseTo(1 - PHASE_SHARES.publishing); // publishing: all but its own share
    // The diffusion steps fill the diffusion share step by step (the only real count).
    expect(f[10] - f[6]).toBeCloseTo(PHASE_SHARES.diffusion * (4 / 8));
    expect(views[10]?.title).toBe("Action · diffusion 4/8");
    expect(views[10]?.counted).toBe(true);
    expect(views[15]?.counted).toBe(false); // decoding: no count, a striped span for its share
    expect(views[15]?.phaseEnd).toBeCloseTo((views[15]?.fill ?? 0) + PHASE_SHARES.decode);
    expect(views[0]?.title).toBe("Director · writing the prompt");
    expect(views[1]?.title).toBe("Action · starting");
    expect(views[2]?.title).toBe("Action · encoding the prompt");
    expect(views[2]?.phaseEnd).toBeCloseTo(f[3]); // its striped span is the prompt's share
    expect(views[3]?.title).toBe("Action · 6 s · length chosen");
    expect(views[17]?.title).toBe("Finishing");
    expect(views[18]?.title).toBe("Publishing");
  });

  it("names the end-frame hold's steps at the render's start", () => {
    const rec = revision(2, "continuation", "rendering");
    const state = progressFor(at(rec, renderAt("end_state")));
    const still = progressFor(at(rec, renderAt("end_still")));
    expect(state?.title).toBe("Action · writing the end state");
    expect(still?.title).toBe("Action · making the end still");
    expect(state?.phase).toBe("starting");
    expect(still?.fill).toBe(state?.fill);
    expect(progressFor(at(rec, renderAt("encoding_prompt")))?.fill).toBeGreaterThan(still?.fill ?? 1);
  });

  it("fills forward with the director off, over the render's own phases only", () => {
    const rec = revision(2, "continuation", "rendering", { direction_mode: "direct", direct: true });
    expect(phasePlan(rec, "continuation")).toEqual([
      "starting",
      "prompt",
      "conditioning",
      "diffusion",
      "decode",
      "encode",
      "finishing",
      "publishing",
    ]);
    const f = fills(journey(rec).map(progressFor));
    expect(f[0]).toBe(0);
    expect(neverBackward(f)).toBe(true);
    const total = 1 - PHASE_SHARES.director;
    expect(f[f.length - 1]).toBeCloseTo((total - PHASE_SHARES.publishing) / total);
    expect(f[1]).toBeCloseTo(PHASE_SHARES.starting / total); // the prompt's encoding starts right away
    // Past the diffusion steps the fill keeps moving (decode, encode, finishing, publishing).
    expect(strictlyRising(f.slice(-4))).toBe(true);
    expect(f[f.length - 4]).toBeGreaterThan(0.8);
  });

  it("a render without a length prediction goes from starting to conditioning", () => {
    const rec = revision(2, "continuation", "rendering");
    const started = progressFor(at(rec, active("render", null)));
    const accepted = progressFor(at(rec, renderAt("accepted")));
    expect(accepted?.phase).toBe("conditioning");
    expect(accepted?.fill).toBeCloseTo((started?.fill ?? 0) + PHASE_SHARES.starting + PHASE_SHARES.prompt);
  });

  it("moves through a split direction's parts as one bar, with the part in the label", () => {
    const parts = [1, 2, 3].map((index) =>
      journey(revision(index + 1, "continuation", "rendering", { part: { direction: 2, index, count: 3, text: "x" } }), index + 1),
    );
    const views = parts.flat().map(progressFor);
    const f = fills(views);
    expect(neverBackward(f)).toBe(true);
    expect(f[0]).toBe(0);
    const perPart = parts[0].length;
    expect(f[perPart]).toBeCloseTo(1 / 3); // part 2 starts where part 1 ends
    expect(f[2 * perPart]).toBeCloseTo(2 / 3);
    expect(new Set(views.map((v) => v?.direction)).size).toBe(1);
    expect(views[perPart + 10]?.title).toBe("Action · diffusion 4/8 (part 2/3)");
  });

  it("never goes backward on a late or repeated report", () => {
    const rec = revision(2, "continuation", "rendering");
    const late = progressFor(at(rec, renderAt("diffusion", 6, 8)));
    const earlier = progressFor(at(rec, renderAt("conditioning")));
    const held = advance(late, earlier);
    expect(held?.fill).toBe(late?.fill);
    expect(held?.title).toBe("Action · conditioning"); // the label still names what is reported now
    const other = progressFor(at(revision(3, "continuation", "rendering"), renderAt("conditioning", null, null, 3)));
    expect(advance(late, other)?.fill).toBe(other?.fill); // a new direction starts its own bar
    expect(advance(null, earlier)).toBe(earlier);
    expect(advance(late, null)).toBeNull();
  });

  it("a literal opening only publishes its anchor", () => {
    const literal = progressFor(
      snapshot({
        revisions: [revision(1, "literal_anchor", "rendering")],
        rendering: { active: { revision: 1, stage: "anchor", kind: "literal_anchor", progress: null }, ...idle },
      }),
    );
    expect(literal?.phase).toBe("publishing");
    expect(literal?.fill).toBe(0);
    expect(literal?.phaseEnd).toBe(1);
  });

  it("shows how many further directions wait", () => {
    const view = progressFor(
      snapshot({
        revisions: [revision(2, "continuation", "rendering"), revision(3, "continuation", "queued")],
        rendering: { active: active("render"), pending_revision: 3, director_busy: false },
      }),
    );
    expect(view?.revision).toBe(2);
    expect(view?.waiting).toBe(1);
  });
});

describe("progress events", () => {
  function ev(seq: number, kind: string, data: Record<string, unknown>, revisionNo = 2): ModelAction {
    const event: ServerEvent = { seq, kind, epoch: 1, revision: revisionNo, data };
    return { type: "event", stream: "s1", event };
  }

  it("job.progress and job.stage update the active job without a snapshot re-read", () => {
    let m: Model = reduceModel(initialModel, {
      type: "snapshot",
      snapshot: snapshot({ seq: 3, revisions: [revision(2, "continuation", "rendering")], rendering: { active: active("render"), pending_revision: null, director_busy: false } }),
    });
    const refetch = m.refetch;
    m = reduceModel(m, ev(4, "job.progress", { stage: "render", render: "action", phase: "diffusion", step: 3, steps: 11 }));
    expect(m.snapshot?.rendering.active?.progress).toEqual({ render: "action", phase: "diffusion", step: 3, steps: 11 });
    m = reduceModel(m, ev(5, "job.stage", { stage: "package" }));
    expect(m.snapshot?.rendering.active).toMatchObject({ stage: "package", progress: null });
    expect(m.refetch).toBe(refetch);
    m = reduceModel(m, ev(6, "revision.phase", { phase: "packaged" }));
    expect(m.refetch).toBe(refetch + 1);
  });

  it("keeps the segment's length on the live events after it (post-S13 P2: the parts contract's flake)", () => {
    // The page read the state before the length was chosen; then only job.progress events arrive (no re-read).
    let m: Model = reduceModel(initialModel, {
      type: "snapshot",
      snapshot: snapshot({ seq: 3, revisions: [revision(2, "continuation", "rendering")], rendering: { active: active("render"), pending_revision: null, director_busy: false } }),
    });
    m = reduceModel(m, ev(4, "job.progress", { stage: "render", render: "action", phase: "length", frames: 72 }));
    expect(m.snapshot?.rendering.active?.progress?.frames).toBe(72);
    expect(progressFor(m.snapshot)?.title).toBe("Action · 3 s · length chosen");
    m = reduceModel(m, ev(5, "job.progress", { stage: "render", render: "action", phase: "diffusion", step: 2, steps: 11 }));
    expect(progressFor(m.snapshot)?.title).toBe("Action · 3 s · diffusion 2/11"); // carried even without the field
    m = reduceModel(m, ev(6, "job.progress", { stage: "render", render: "action", phase: "decode", frames: 72 }));
    expect(m.snapshot?.rendering.active?.progress).toEqual({ render: "action", phase: "decode", step: null, steps: null, frames: 72 });
    // Another job's progress never inherits it.
    m = reduceModel(m, ev(7, "job.progress", { stage: "render", render: "action", phase: "conditioning" }, 3));
    expect(m.snapshot?.rendering.active?.progress?.frames).toBeUndefined();
  });
});
