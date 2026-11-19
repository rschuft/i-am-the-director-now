import { describe, expect, it } from "vitest";
import type { ActiveJob, RevisionView, ServerEvent, StateSnapshot } from "./api";
import { initialModel, reduceModel, type Model, type ModelAction } from "./model";
import { progressFor } from "./progress";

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
    idle_source: null,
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

describe("progress bar", () => {
  it("is absent when nothing runs (the status says Ready)", () => {
    expect(progressFor(null)).toBeNull();
    expect(progressFor(snapshot({ revisions: [revision(1, "literal_anchor", "published")] }))).toBeNull();
  });

  it("walks a direction through director, action phases with diffusion steps, finishing, idle and publish", () => {
    const directing = progressFor(snapshot({ revisions: [revision(2, "continuation", "directing")] }));
    expect(directing?.steps.map((s) => [s.key, s.state])).toEqual([
      ["director", "active"],
      ["action", "pending"],
      ["package", "pending"],
      ["idle", "pending"],
      ["publish", "pending"],
    ]);
    expect(directing?.steps[0].fraction).toBeNull(); // the CPU director has no real count: indeterminate

    const rec = revision(2, "continuation", "rendering");
    const conditioning = progressFor(
      snapshot({ revisions: [rec], rendering: { active: active("render", { render: "action", phase: "conditioning", step: null, steps: null }), pending_revision: null, director_busy: false } }),
    );
    expect(conditioning?.title).toBe("Action · conditioning");
    expect(conditioning?.steps[1]).toMatchObject({ key: "action", state: "active", fraction: null });
    expect(conditioning?.steps[0]).toMatchObject({ state: "done", fraction: 1 });

    const diffusion = progressFor(
      snapshot({ revisions: [rec], rendering: { active: active("render", { render: "action", phase: "diffusion", step: 5, steps: 11 }), pending_revision: null, director_busy: false } }),
    );
    expect(diffusion?.title).toBe("Action · diffusion 5/11");
    expect(diffusion?.steps[1].fraction).toBeCloseTo(5 / 11);

    const idle = progressFor(
      snapshot({ revisions: [rec], rendering: { active: active("idle", { render: "idle", phase: "diffusion", step: 11, steps: 11 }), pending_revision: null, director_busy: false } }),
    );
    expect(idle?.steps.map((s) => s.state)).toEqual(["done", "done", "done", "active", "pending"]);
    expect(idle?.steps[3].fraction).toBe(1);

    const publish = progressFor(snapshot({ revisions: [rec], rendering: { active: active("publish"), pending_revision: null, director_busy: false } }));
    expect(publish?.steps.map((s) => s.state)).toEqual(["done", "done", "done", "done", "active"]);
  });

  it("a direct prompt has no director step and a literal opening only idles", () => {
    const direct = progressFor(
      snapshot({
        revisions: [revision(2, "continuation", "rendering", { direction_mode: "direct", direct: true })],
        rendering: { active: active("render"), pending_revision: null, director_busy: false },
      }),
    );
    expect(direct?.steps.map((s) => s.key)).toEqual(["action", "package", "idle", "publish"]);
    const literal = progressFor(
      snapshot({
        revisions: [revision(1, "literal_anchor", "rendering")],
        rendering: { active: { revision: 1, stage: "idle", kind: "literal_anchor", progress: null }, pending_revision: null, director_busy: false },
      }),
    );
    expect(literal?.steps.map((s) => s.key)).toEqual(["idle", "publish"]);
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
});
