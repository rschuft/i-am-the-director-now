import { describe, expect, it } from "vitest";
import type { RevisionView, ServerEvent, StateSnapshot } from "./api";
import {
  errorSummary,
  initialModel,
  playbackInputsForEvent,
  playbackSyncFor,
  reduceModel,
  statusFor,
  type Model,
  type ModelAction,
} from "./model";
import { initialPlayback, reducePlayback, showing, type PlaybackInput } from "./playback/machine";

const PREVIEW = { id: "upload_0123456789abcdef", url: "/media/upload_0123456789abcdef/image.png", sha256: "a".repeat(64) };
const A0 = { bundle_id: "rev1", kind: "initial-idle", action_url: null, idle_url: "/media/rev1/idle.mp4" };
const B2 = { bundle_id: "rev2", kind: "action+idle", action_url: "/media/rev2/action.mp4", idle_url: "/media/rev2/idle.mp4" };

function revision(n: number, kind: string, status: string, instruction: string | null): RevisionView {
  return {
    revision: n,
    epoch: 1,
    kind,
    status,
    instruction,
    resolved_prompt: null,
    direction_mode: null,
    director_failure: null,
    error: null,
    idle_source: null,
    media: null,
  };
}

function snapshot(patch: Partial<StateSnapshot> = {}): StateSnapshot {
  return {
    stream: "s1",
    seq: 0,
    epoch: 0,
    mode: null,
    epoch_status: "none",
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

function event(seq: number, kind: string, extra: Partial<ServerEvent> = {}): ModelAction {
  return { type: "event", stream: "s1", event: { seq, kind, epoch: 1, revision: null, data: {}, ...extra } };
}

function apply(model: Model, ...actions: ModelAction[]): Model {
  return actions.reduce(reduceModel, model);
}

describe("model reducer", () => {
  const loaded = apply(initialModel, { type: "snapshot", snapshot: snapshot({ seq: 4 }) });

  it("a seed epoch, a queued direction and the A0 publication", () => {
    let m = apply(
      loaded,
      event(5, "scene.epoch", { revision: 1, data: { mode: "literal_anchor" }, preview: PREVIEW }),
      { type: "submitted", revision: 1, epoch: 1, kind: "literal_anchor", status: "received", instruction: null },
    );
    expect(m.snapshot?.epoch_status).toBe("initializing");
    expect(m.snapshot?.preview?.url).toBe(PREVIEW.url);
    expect(statusFor(m, "preview").label).toBe("Initializing");

    // A direction sent before ready is accepted and shown as queued.
    m = apply(m, { type: "submitted", revision: 2, epoch: 1, kind: "continuation", status: "queued", instruction: "set the table" });
    expect(m.snapshot?.revisions.map((r) => [r.revision, r.status])).toEqual([
      [1, "received"],
      [2, "queued"],
    ]);
    const initializing = statusFor(m, "preview");
    expect(initializing.label).toBe("Initializing");
    expect(initializing.detail).toBe("1 direction queued");

    m = apply(m, event(6, "bundle.published", { revision: 1, media: A0 }), event(7, "revision.phase", { revision: 2, data: { phase: "directing" } }));
    expect(m.snapshot?.epoch_status).toBe("ready");
    expect(m.snapshot?.current?.idle_url).toBe(A0.idle_url);
    expect(m.snapshot?.revisions.find((r) => r.revision === 2)?.status).toBe("directing");
    const rendering = statusFor(m, "idle");
    expect(rendering.label).toBe("Rendering next scene");
    expect(rendering.overlay).toBe("Idling while the next scene renders");
    expect(statusFor(m, "action").overlay).toBeNull();
  });

  it("ignores duplicate events and asks for a snapshot after every new one", () => {
    const m = apply(loaded, event(5, "director.prompt"));
    expect(m.refetch).toBe(loaded.refetch + 1);
    expect(apply(m, event(5, "director.prompt"))).toBe(m);
    expect(apply(m, event(3, "director.prompt"))).toBe(m);
  });

  it("keeps the newer view when a snapshot is older than applied events", () => {
    const m = apply(loaded, event(9, "director.prompt"));
    const stale = apply(m, { type: "snapshot", snapshot: snapshot({ seq: 7 }) });
    expect(stale.seq).toBe(9);
    expect(stale.refetch).toBe(m.refetch + 1);
    const fresh = apply(m, { type: "snapshot", snapshot: snapshot({ seq: 9, epoch_status: "ready" }) });
    expect(fresh.snapshot?.epoch_status).toBe("ready");
  });

  it("accepts a lower seq from a new server launch", () => {
    const m = apply(loaded, event(9, "director.prompt"));
    const restarted = apply(m, { type: "snapshot", snapshot: snapshot({ stream: "s2", seq: 0 }) });
    expect(restarted.stream).toBe("s2");
    expect(restarted.seq).toBe(0);
  });

  it("a resync asks for a snapshot", () => {
    expect(apply(loaded, { type: "resync" }).refetch).toBe(loaded.refetch + 1);
  });

  it("ready with nothing pending; failures are reported", () => {
    const ready = snapshot({ seq: 9, epoch: 1, epoch_status: "ready", revisions: [revision(1, "literal_anchor", "published", null)] });
    expect(statusFor(apply(initialModel, { type: "snapshot", snapshot: ready }), "idle")).toMatchObject({ label: "Ready", tone: "ok" });
    const failedDirection = { ...ready, revisions: [...ready.revisions, { ...revision(2, "continuation", "failed", "x"), error: "render failed" }] };
    expect(statusFor(apply(initialModel, { type: "snapshot", snapshot: failedDirection }), "idle")).toMatchObject({ label: "Ready", tone: "error" });
    const failedOpening = snapshot({ epoch: 1, epoch_status: "failed", revisions: [{ ...revision(1, "seeded_opening", "failed", "go"), error: "boom" }] });
    expect(statusFor(apply(initialModel, { type: "snapshot", snapshot: failedOpening }), "preview")).toMatchObject({ label: "The opening failed", detail: "boom" });
    expect(statusFor(initialModel, "empty").label).toBe("Connecting");
    expect(statusFor({ ...initialModel, connection: "stopped" }, "idle").tone).toBe("error");
  });

  it("a failure shows the first line of its error, not a worker log tail", () => {
    const crash = "WorkerCrashed: GPU worker failed during e7-r18 (worker exited, exit 1)\n2026 INFO mem ready: ws=0.81\n2026 INFO text encoder";
    const ready = snapshot({ seq: 9, epoch: 1, epoch_status: "ready", revisions: [revision(1, "literal_anchor", "published", null)] });
    const failed = { ...ready, revisions: [...ready.revisions, { ...revision(2, "continuation", "failed", "x"), error: crash }] };
    expect(statusFor(apply(initialModel, { type: "snapshot", snapshot: failed }), "idle").detail).toBe(
      "The last direction failed: WorkerCrashed: GPU worker failed during e7-r18 (worker exited, exit 1)",
    );
    expect(errorSummary("\n  boom  \r\nmore")).toBe("boom");
    expect(errorSummary("")).toBeNull();
    expect(errorSummary(null)).toBeNull();
    expect(errorSummary("x".repeat(400))).toHaveLength(300);
  });
});

describe("events drive playback", () => {
  function feed(...events: ServerEvent[]): PlaybackInput[] {
    return events.flatMap(playbackInputsForEvent);
  }

  it("image only: still -> A0 loop -> direction action -> next idle", () => {
    const inputs = feed(
      { seq: 1, kind: "scene.epoch", epoch: 1, revision: 1, data: {}, preview: PREVIEW },
      { seq: 2, kind: "revision.phase", epoch: 1, revision: 1, data: { phase: "rendering" } },
      { seq: 3, kind: "bundle.published", epoch: 1, revision: 1, data: {}, media: A0 },
      { seq: 4, kind: "bundle.published", epoch: 1, revision: 2, data: {}, media: B2 },
    );
    expect(inputs.map((i) => i.type)).toEqual(["epoch", "published", "published"]);
    let s = reducePlayback(initialPlayback, inputs[0]);
    expect(showing(s)).toBe("preview");
    s = reducePlayback(s, inputs[1]);
    s = reducePlayback(s, { type: "ready", url: A0.idle_url });
    expect(s.current?.url).toBe(A0.idle_url);
    s = reducePlayback(s, inputs[2]);
    s = reducePlayback(s, { type: "ready", url: B2.action_url }); // preloaded on the standby element
    s = reducePlayback(s, { type: "ended", url: A0.idle_url });
    expect(s.current?.url).toBe(B2.action_url);
    s = reducePlayback(s, { type: "ready", url: B2.idle_url });
    s = reducePlayback(s, { type: "ended", url: B2.action_url });
    expect(s.current?.url).toBe(B2.idle_url);
  });

  it("a snapshot becomes a sync input with the head bundle", () => {
    const input = playbackSyncFor(snapshot({ epoch: 2, epoch_status: "ready", current: { ...B2, revision: 2 }, preview: PREVIEW }));
    expect(input).toEqual({
      type: "sync",
      epoch: 2,
      previewUrl: PREVIEW.url,
      head: { bundleId: "rev2", epoch: 2, revision: 2, actionUrl: B2.action_url, idleUrl: B2.idle_url },
    });
    expect(playbackSyncFor(snapshot({ epoch: 2, epoch_status: "initializing", preview: PREVIEW }))).toMatchObject({ head: null });
  });

  it("a publication without an idle URL is not playable", () => {
    expect(feed({ seq: 1, kind: "bundle.published", epoch: 1, revision: 1, data: {}, media: null })).toEqual([]);
  });
});
