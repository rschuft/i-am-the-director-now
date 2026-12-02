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
import { initialPlayback, nextSegment, reducePlayback, showing, type PlaybackInput } from "./playback/machine";

const PREVIEW = { id: "upload_0123456789abcdef", url: "/media/upload_0123456789abcdef/image.png", sha256: "a".repeat(64) };
const A0 = { bundle_id: "rev1", kind: "anchor", action_url: null };
const B2 = { bundle_id: "rev2", kind: "action", action_url: "/media/rev2/action.mp4" };
const SEG2 = { bundle_id: "rev2", revision: 2, action_url: "/media/rev2/action.mp4", stream_url: "/media/rev2/action.fmp4", frames: 288, fps: 24, duration_s: 12 };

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
    expect(statusFor(m).label).toBe("Initializing");

    // A direction sent before ready is accepted and shown as queued.
    m = apply(m, { type: "submitted", revision: 2, epoch: 1, kind: "continuation", status: "queued", instruction: "set the table" });
    expect(m.snapshot?.revisions.map((r) => [r.revision, r.status])).toEqual([
      [1, "received"],
      [2, "queued"],
    ]);
    const initializing = statusFor(m);
    expect(initializing.label).toBe("Initializing");
    expect(initializing.detail).toBe("1 direction queued");

    m = apply(m, event(6, "bundle.published", { revision: 1, media: A0 }), event(7, "revision.phase", { revision: 2, data: { phase: "directing" } }));
    expect(m.snapshot?.epoch_status).toBe("ready");
    expect(m.snapshot?.current?.kind).toBe("anchor");
    expect(m.snapshot?.revisions.find((r) => r.revision === 2)?.status).toBe("directing");
    expect(statusFor(m).label).toBe("Rendering next segment");
  });

  it("names what the opening does while the scene initializes", () => {
    const opening = (status: string, kind = "seeded_opening") => revision(1, kind, status, "she waves");
    const state = (rec: RevisionView, active: StateSnapshot["rendering"]["active"] = null): Model => ({
      ...loaded,
      snapshot: snapshot({ epoch: 1, epoch_status: "initializing", revisions: [rec],
        rendering: { active, pending_revision: null, director_busy: false } }),
    });
    expect(statusFor(state(opening("received"))).label).toBe("Initializing"); // nothing runs yet
    expect(statusFor(state(opening("directing"))).label).toBe("Directing the opening");
    const render = { revision: 1, stage: "render", kind: "seeded_opening", progress: null };
    expect(statusFor(state(opening("rendering"), render)).label).toBe("Rendering the opening");
    expect(statusFor(state(opening("rendering"), { ...render, stage: "package" })).label).toBe("Rendering the opening");
    const anchor = { revision: 1, stage: "anchor", kind: "literal_anchor", progress: null };
    expect(statusFor(state(opening("rendering", "literal_anchor"), anchor)).label).toBe("Preparing the starting image");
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
    expect(statusFor(apply(initialModel, { type: "snapshot", snapshot: ready }))).toMatchObject({ label: "Ready", tone: "ok" });
    const failedDirection = { ...ready, revisions: [...ready.revisions, { ...revision(2, "continuation", "failed", "x"), error_text: "render failed" }] };
    expect(statusFor(apply(initialModel, { type: "snapshot", snapshot: failedDirection }))).toMatchObject({
      label: "The last direction failed",
      tone: "error",
      detail: "Render failed.",
    });
    const failedOpening = snapshot({ epoch: 1, epoch_status: "failed", revisions: [{ ...revision(1, "seeded_opening", "failed", "go"), error: "boom" }] });
    expect(statusFor(apply(initialModel, { type: "snapshot", snapshot: failedOpening }))).toMatchObject({ label: "The opening failed", detail: null });
    expect(statusFor(initialModel).label).toBe("Connecting");
    expect(statusFor({ ...initialModel, connection: "stopped" }).tone).toBe("error");
  });

  it("a failed direction the user took back no longer sets the status line (the History keeps it)", () => {
    const ready = snapshot({ seq: 9, epoch: 1, epoch_status: "ready", revisions: [revision(1, "literal_anchor", "published", null)] });
    const cut = { ...revision(2, "continuation", "failed", "x"), error_text: "The app stopped before it was finished." };
    const label = (r: RevisionView) => statusFor(apply(initialModel, { type: "snapshot", snapshot: { ...ready, revisions: [...ready.revisions, r] } }));
    expect(label(cut)).toMatchObject({ label: "The last direction failed", tone: "error" }); // not dealt with yet
    expect(label({ ...cut, queue: { interrupted: "restart", cleared: "stop" } })).toMatchObject({ label: "Ready", tone: "ok", detail: null });
    expect(label({ ...cut, queue: { held: true, removed: "you" } })).toMatchObject({ label: "Ready", tone: "ok" });
    expect(label({ ...cut, queue: { interrupted: "restart", rerun_by: 3 } })).toMatchObject({ label: "The last direction failed" });
  });

  it("says when a failed direction holds the queue", () => {
    const held = snapshot({
      seq: 9,
      epoch: 1,
      epoch_status: "ready",
      revisions: [revision(1, "literal_anchor", "published", null), { ...revision(2, "continuation", "failed", "x"), error: "boom" },
        revision(3, "continuation", "queued", "y")],
      queued_revisions: [3],
      queue: { max: 8, count: 1, full: false, waiting: [], held: { revision: 2, instruction: "x", interrupted: false }, cleared: null },
    });
    expect(statusFor(apply(initialModel, { type: "snapshot", snapshot: held }))).toMatchObject({
      label: "Queue waiting",
      tone: "error",
      detail: "Direction #2 failed: retry it or remove it to go on.",
    });
  });

  it("says that a restored queue waits for the user, not that something renders (a redo meanwhile still does)", () => {
    const waits = snapshot({
      seq: 9,
      epoch: 1,
      epoch_status: "ready",
      revisions: [revision(1, "literal_anchor", "published", null), revision(2, "continuation", "queued", "x")],
      rendering: { active: null, pending_revision: 2, director_busy: false },
      queue_wait: { text: "The direction waits for your answer.", action: "Answer", question: null },
    });
    const label = (s: StateSnapshot) => statusFor(apply(initialModel, { type: "snapshot", snapshot: s })).label;
    expect(label(waits)).toBe("Queue waiting");
    expect(label({ ...waits, queue_wait: null })).toBe("Rendering next segment");
    expect(label({ ...waits, rendering: { ...waits.rendering, director_busy: true } })).toBe("Rendering next segment");
  });

  it("a failure shows plain words: no exception class, job id, exit code or worker log tail", () => {
    const crash = "WorkerCrashed: GPU worker failed during e7-r18 (worker exited, exit 1)\n2026 INFO mem ready: ws=0.81\n2026 INFO text encoder";
    const ready = snapshot({ seq: 9, epoch: 1, epoch_status: "ready", revisions: [revision(1, "literal_anchor", "published", null)] });
    const failed = { ...ready, revisions: [...ready.revisions, { ...revision(2, "continuation", "failed", "x"), error: crash, error_text: "The video worker stopped unexpectedly." }] };
    const shown = statusFor(apply(initialModel, { type: "snapshot", snapshot: failed }));
    expect(shown).toMatchObject({ label: "The last direction failed", tone: "error", detail: "The video worker stopped unexpectedly." });
    expect(`${shown.label} ${shown.detail}`).not.toMatch(/e7-r18|exit|WorkerCrashed|0x/);
    // The event that says so carries the same words: they are there before the scene is read again.
    const rendering = { ...ready, revisions: [...ready.revisions, revision(2, "continuation", "rendering", "x")] };
    const words = { error_text: "The GPU ran out of memory.", out_of_memory: true };
    const told = event(10, "revision.phase", { revision: 2, data: { phase: "failed", error: crash }, ...words });
    const next = apply(initialModel, { type: "snapshot", snapshot: rendering }, told).snapshot?.revisions[1];
    expect(next).toMatchObject({ status: "failed", error: crash, ...words });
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

  it("image only: the still stays until the first direction's segment plays", () => {
    const inputs = feed(
      { seq: 1, kind: "scene.epoch", epoch: 1, revision: 1, data: {}, preview: PREVIEW },
      { seq: 2, kind: "revision.phase", epoch: 1, revision: 1, data: { phase: "rendering" } },
      { seq: 3, kind: "bundle.published", epoch: 1, revision: 1, data: {}, media: A0, segment: null },
      { seq: 4, kind: "bundle.published", epoch: 1, revision: 2, data: {}, media: B2, segment: SEG2 },
    );
    expect(inputs.map((i) => i.type)).toEqual(["epoch", "published"]); // the anchor-only bundle plays nothing
    let s = reducePlayback(initialPlayback, inputs[0]);
    expect(showing(s)).toBe("preview");
    s = reducePlayback(s, inputs[1]);
    expect(nextSegment(s)?.url).toBe("/media/rev2/action.fmp4");
    s = reducePlayback(s, { type: "started", bundleId: "rev2" });
    expect(showing(s)).toBe("playing");
  });

  it("a snapshot becomes a sync input with the scene's segments", () => {
    const input = playbackSyncFor(snapshot({ epoch: 2, epoch_status: "ready", segments: [SEG2], preview: PREVIEW }));
    expect(input).toEqual({
      type: "sync",
      epoch: 2,
      previewUrl: PREVIEW.url,
      segments: [{ bundleId: "rev2", epoch: 2, revision: 2, url: "/media/rev2/action.fmp4", duration: 12 }],
    });
    expect(playbackSyncFor(snapshot({ epoch: 2, epoch_status: "initializing", preview: PREVIEW }))).toMatchObject({ segments: [] });
  });

  it("a publication without a segment view is not playable", () => {
    expect(feed({ seq: 1, kind: "bundle.published", epoch: 1, revision: 1, data: {}, media: null })).toEqual([]);
  });

  it("W83: another scene continued, an older one too, resets the player and its sync then shows that scene", () => {
    // The player shows scene 5; the user continues scene 3. Without the reset a sync of epoch 3 is ignored (T4).
    const five = { ...SEG2, bundle_id: "e5", stream_url: "/media/e5/action.fmp4" };
    let s = reducePlayback(initialPlayback, playbackSyncFor(snapshot({ epoch: 5, epoch_status: "ready", segments: [five] })));
    expect(s.epoch).toBe(5);
    const three = snapshot({ epoch: 3, epoch_status: "ready", segments: [SEG2], preview: PREVIEW });
    expect(reducePlayback(s, playbackSyncFor(three))).toBe(s); // ignored: the epochs only grow
    const inputs = feed({ seq: 9, kind: "scene.resumed", epoch: 3, revision: 2, data: { left: 5 } });
    expect(inputs).toEqual([{ type: "reset" }]);
    s = [...inputs, playbackSyncFor(three)].reduce(reducePlayback, s);
    expect(s.epoch).toBe(3);
    expect(s.segments.map((x) => x.bundleId)).toEqual(["rev2"]);
    expect(nextSegment(s)?.url).toBe("/media/rev2/action.fmp4");
    // A segment published for it afterwards joins its timeline.
    const next = { ...SEG2, bundle_id: "rev9", revision: 9, stream_url: "/media/rev9/action.fmp4" };
    s = feed({ seq: 10, kind: "bundle.published", epoch: 3, revision: 9, data: {}, media: B2, segment: next }).reduce(reducePlayback, s);
    expect(s.segments.map((x) => x.bundleId)).toEqual(["rev2", "rev9"]);
  });

  it("W83: the model follows the continued scene at once, before its snapshot is read again", () => {
    let m = apply(initialModel, { type: "snapshot", snapshot: snapshot({ epoch: 5, epoch_status: "ready", seq: 3 }) });
    m = apply(m, event(4, "scene.resumed", { epoch: 3, revision: 2, data: { left: 5 } }));
    expect(m.snapshot?.epoch).toBe(3);
    expect(m.snapshot?.epoch_status).toBe("ready");
    expect(m.refetch).toBeGreaterThan(0); // the rest of the scene comes with the re-read
  });
});

describe("the media cap", () => {
  it("a current scene above the cap is reported, never hidden", () => {
    const over = snapshot({ epoch: 1, epoch_status: "ready", scene_media: { bundles: 9, bytes: 3 * 1024 ** 3, ceiling_bytes: 2 * 1024 ** 3, over_ceiling: true } });
    expect(statusFor(apply(initialModel, { type: "snapshot", snapshot: over }))).toMatchObject({
      label: "Ready",
      detail: "This scene holds 3.0 GiB, above the media cap; every segment is kept.",
    });
  });
});

describe("takes of a segment", () => {
  it("turns a redo's publish and a take switch into an in-place replacement", () => {
    const base = { seq: 9, epoch: 1, revision: 7, segment: { ...SEG2, bundle_id: "rev7", revision: 7 } };
    const redo = { ...base, kind: "bundle.published", data: { bundle_id: "rev7", redo: "body", replaces_bundle_id: "rev2" } };
    const take = { ...base, kind: "take.selected", data: { bundle_id: "rev7", replaces_bundle_id: "rev2" } };
    for (const event of [redo, take]) {
      const [input] = playbackInputsForEvent(event);
      expect(input).toMatchObject({ type: "replaced", old: "rev2", segment: { bundleId: "rev7" } });
    }
    const plain = { ...base, kind: "bundle.published", data: { bundle_id: "rev7" } };
    expect(playbackInputsForEvent(plain)[0]).toMatchObject({ type: "published" });
  });
});
