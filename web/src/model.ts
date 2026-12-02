// Page model: the latest ``GET /api/state`` snapshot kept current by SSE events (pure).

import type { RevisionView, SegmentView, ServerEvent, StateSnapshot } from "./api";
import type { PlaybackInput, PlaybackSegment } from "./playback/machine";
import { recoveryStatus, revisionError } from "./crashRules";
import { heldNext } from "./queueRules";

export type Connection = "connecting" | "live" | "reconnecting" | "stopped";

export interface Model {
  snapshot: StateSnapshot | null;
  seq: number; // newest applied event seq (or snapshot seq)
  stream: string | null;
  connection: Connection;
  refetch: number; // bumped whenever a fresh snapshot is wanted (details an event did not carry)
}

export const initialModel: Model = {
  snapshot: null,
  seq: -1,
  stream: null,
  connection: "connecting",
  refetch: 0,
};

export type ModelAction =
  | { type: "snapshot"; snapshot: StateSnapshot }
  | { type: "event"; event: ServerEvent; stream: string }
  | { type: "resync" }
  | { type: "connection"; connection: Connection }
  | {
      type: "submitted";
      revision: number;
      epoch: number | null;
      kind: string;
      status: string | null;
      instruction: string | null;
      direct?: boolean;
    };

// Events that carry everything the page needs: they never trigger a snapshot re-read.
const SELF_CONTAINED = new Set(["job.progress", "job.stage"]);

function withRevision(snapshot: StateSnapshot, revision: number, patch: Partial<RevisionView>): StateSnapshot {
  const revisions = snapshot.revisions.map((r) => (r.revision === revision ? { ...r, ...patch } : r));
  return { ...snapshot, revisions };
}

function applyEvent(snapshot: StateSnapshot, event: ServerEvent): StateSnapshot {
  switch (event.kind) {
    case "scene.epoch":
      return {
        ...snapshot,
        epoch: event.epoch,
        mode: typeof event.data.mode === "string" ? event.data.mode : snapshot.mode,
        epoch_status: "initializing",
        preview: event.preview ?? null,
        current: null,
      };
    case "revision.phase": {
      if (event.revision === null || typeof event.data.phase !== "string") return snapshot;
      const patch: Partial<RevisionView> = { status: event.data.phase };
      if (typeof event.data.error === "string") {
        patch.error = event.data.error;
        patch.error_text = event.error_text ?? null;
        patch.out_of_memory = event.out_of_memory ?? false;
      }
      return withRevision(snapshot, event.revision, patch);
    }
    case "job.progress": {
      // The worker's progress of the active job's render (phase, diffusion step of steps).
      if (event.revision === null || typeof event.data.phase !== "string") return snapshot;
      const d = event.data;
      const current = snapshot.rendering.active;
      // The segment's chosen length (D6) rides on every event after it; before, this copy dropped it, so
      // the label lost its "N s" until the next snapshot re-read (live, and the parts contract's flake).
      const known = current?.revision === event.revision ? current.progress?.frames : undefined;
      const frames = typeof d.frames === "number" ? d.frames : known;
      const progress = {
        render: typeof d.render === "string" ? d.render : "action",
        phase: d.phase as string,
        step: typeof d.step === "number" ? d.step : null,
        steps: typeof d.steps === "number" ? d.steps : null,
        ...(frames !== undefined ? { frames } : {}),
      };
      const stage = typeof d.stage === "string" ? d.stage : current?.stage ?? "render";
      const active =
        current && current.revision === event.revision
          ? { ...current, stage, progress }
          : { revision: event.revision, stage, kind: current?.kind ?? "continuation", progress };
      return { ...snapshot, rendering: { ...snapshot.rendering, active } };
    }
    case "job.stage": {
      // The active transaction moved on (package, publish): no render progress yet.
      const current = snapshot.rendering.active;
      if (event.revision === null || typeof event.data.stage !== "string") return snapshot;
      const active =
        current && current.revision === event.revision
          ? { ...current, stage: event.data.stage, progress: null }
          : { revision: event.revision, stage: event.data.stage, kind: current?.kind ?? "continuation", progress: null };
      return { ...snapshot, rendering: { ...snapshot.rendering, active } };
    }
    case "scene.resumed":
      // W83: another scene is directed now; the snapshot re-read brings the rest of it.
      return { ...snapshot, epoch: event.epoch, epoch_status: "ready", current: null };
    case "bundle.published": {
      if (!event.media || event.epoch !== snapshot.epoch) return snapshot;
      if (event.data.redo === "body") return snapshot; // an earlier segment's take; the head stays
      return {
        ...snapshot,
        epoch_status: "ready",
        current: { ...event.media, revision: event.revision },
      };
    }
    default:
      return snapshot;
  }
}

export function reduceModel(model: Model, action: ModelAction): Model {
  switch (action.type) {
    case "snapshot": {
      const s = action.snapshot;
      const sameStream = model.stream === null || model.stream === s.stream;
      if (sameStream && s.seq < model.seq) {
        // Older than events already applied: keep the newer view and ask again.
        return { ...model, refetch: model.refetch + 1 };
      }
      return { ...model, snapshot: s, seq: s.seq, stream: s.stream };
    }
    case "event": {
      const e = action.event;
      const sameStream = model.stream === null || model.stream === action.stream;
      if (sameStream && e.seq <= model.seq) return model; // duplicate after a reconnect
      const snapshot = model.snapshot ? applyEvent(model.snapshot, e) : null;
      const refetch = SELF_CONTAINED.has(e.kind) ? model.refetch : model.refetch + 1;
      return { ...model, snapshot, seq: e.seq, stream: action.stream, refetch };
    }
    case "resync":
      return { ...model, refetch: model.refetch + 1 };
    case "connection":
      return { ...model, connection: action.connection };
    case "submitted": {
      const s = model.snapshot;
      if (!s || s.revisions.some((r) => r.revision === action.revision)) return model;
      const record: RevisionView = {
        revision: action.revision,
        epoch: action.epoch ?? s.epoch,
        kind: action.kind,
        status: action.status ?? "received",
        instruction: action.instruction,
        resolved_prompt: null,
        direction_mode: action.direct ? "direct" : null,
        direct: action.direct ?? false,
        director_failure: null,
        error: null,
        media: null,
      };
      return { ...model, snapshot: { ...s, revisions: [...s.revisions, record] } };
    }
  }
}

// --- playback feed --------------------------------------------------------------------------

export function playbackSegment(view: SegmentView | null | undefined, epoch: number): PlaybackSegment | null {
  if (!view || !view.stream_url || !(view.duration_s > 0)) return null;
  return { bundleId: view.bundle_id, epoch, revision: view.revision, url: view.stream_url, duration: view.duration_s };
}

/** Playback inputs an SSE event implies (``bundle.published``, ``scene.epoch``, ``take.selected``, ``history.deleted``,
 * ``scene.resumed``). */
export function playbackInputsForEvent(event: ServerEvent): PlaybackInput[] {
  // W83: another scene is continued, maybe an older one: the player's epochs only grow, so it starts afresh (the
  // feed's sync of the whole snapshot follows).
  if (event.kind === "scene.resumed") return [{ type: "reset" }];
  if (event.kind === "scene.epoch") {
    return [{ type: "epoch", epoch: event.epoch, previewUrl: event.preview?.url ?? null }];
  }
  if (event.kind === "history.deleted") {
    // The current scene ended, or its latest segments left its timeline.
    if (event.data.ended === true) return [{ type: "reset" }];
    const ids = event.data.bundle_ids;
    if (event.data.live === true && Array.isArray(ids) && ids.length > 0) {
      return [{ type: "removed", epoch: event.epoch, bundleIds: ids.filter((id): id is string => typeof id === "string") }];
    }
    return [];
  }
  if (event.kind === "bundle.published" || event.kind === "take.selected") {
    const segment = playbackSegment(event.segment, event.epoch);
    if (!segment) return [];
    // A redo's take or a switched take replaces the slot's old take in place.
    const old = event.data.replaces_bundle_id;
    if (typeof old === "string" && old) return [{ type: "replaced", old, segment }];
    return event.kind === "bundle.published" ? [{ type: "published", segment }] : [];
  }
  return [];
}

/** The playback input of a full snapshot (load, reconnect, resync). */
export function playbackSyncFor(snapshot: StateSnapshot): PlaybackInput {
  const segments = (snapshot.segments ?? [])
    .map((view) => playbackSegment(view, snapshot.epoch))
    .filter((segment): segment is PlaybackSegment => segment !== null);
  return { type: "sync", epoch: snapshot.epoch, previewUrl: snapshot.preview?.url ?? null, segments };
}

// --- status line ----------------------------------------------------------------------------

export type Tone = "neutral" | "busy" | "ok" | "error";

export interface Status {
  label: string; // the status line: Initializing / Rendering next scene / Ready / errors
  tone: Tone;
  detail: string | null;
}

export const OPEN_STATUSES = new Set(["received", "queued", "directing", "directed", "rendering", "packaged", "validated"]);

export function queuedDirections(snapshot: StateSnapshot): number {
  // The parts of one split direction count as one direction (the parts strip shows them).
  const open = snapshot.revisions.filter(
    (r) => r.epoch === snapshot.epoch && r.kind === "continuation" && OPEN_STATUSES.has(r.status),
  );
  return new Set(open.map((r) => r.part?.direction ?? r.revision)).size;
}

// A stored error can carry a diagnostic tail (a crashed GPU worker's last log lines): the status line
// and the history show its first line only; the record keeps the whole text.
const ERROR_SUMMARY_CHARS = 300;

export function errorSummary(error: string | null | undefined): string | null {
  const first = (error ?? "").split(/\r?\n/).find((line) => line.trim() !== "")?.trim() ?? "";
  if (!first) return null;
  return first.length > ERROR_SUMMARY_CHARS ? `${first.slice(0, ERROR_SUMMARY_CHARS - 1)}…` : first;
}

function status(label: string, tone: Tone, detail: string | null = null): Status {
  return { label, tone, detail };
}

/** What the opening is doing while the scene initializes (the status said "Initializing" for the whole
 * opening render). */
function openingLabel(s: StateSnapshot): string {
  const opening = s.revisions.find((r) => r.epoch === s.epoch && r.kind !== "continuation");
  const active = s.rendering.active;
  if (active && (opening === undefined || active.revision === opening.revision)) {
    return active.kind === "literal_anchor" ? "Preparing the starting image" : "Rendering the opening";
  }
  if (opening?.status === "directing") return "Directing the opening";
  return "Initializing";
}

/** A failed direction the user has taken back since: Stop took back its re-run (a direction the app's stop cut off),
 * or it was removed from holding the queue. The History keeps it and its failure. */
function takenBack(r: RevisionView): boolean {
  return Boolean(r.queue?.cleared || r.queue?.removed);
}

export function statusFor(model: Model): Status {
  const s = model.snapshot;
  if (model.connection === "stopped") return status("The app stopped", "error", "Restart it, then reload this page.");
  if (!s) return status("Connecting", "neutral");
  const queued = queuedDirections(s);
  const waiting = queued > 0 ? `${queued} direction${queued > 1 ? "s" : ""} queued` : null;
  if (s.epoch_status === "none") return status("Add a starting image", "neutral");
  if (s.epoch_status === "failed") {
    // W6b: the short state only; the reason, in plain words, is in the Start again box (screenRules.failedOpening).
    return status("The opening failed", "error");
  }
  if (s.epoch_status === "initializing") return status(openingLabel(s), "busy", waiting);
  const r = s.rendering;
  // After a GPU worker crash: the worker restarts, the direction runs again (its render loads the video model).
  const recovery = recoveryStatus(s.gpu?.recovery);
  if (recovery) return status(recovery.label, recovery.tone, recovery.detail);
  // A failed direction holds the queue; nothing behind it is made until it is retried or removed.
  const held = s.queue?.held ?? null;
  if (held && r.active === null && r.pending_revision === null) {
    const what = held.interrupted ? "was interrupted" : "failed";
    return status("Queue waiting", "error", `Direction #${held.revision} ${what}: ${heldNext(Boolean(s.renders_paused))}.`);
  }
  // W66: a restored queue waits for the user (the queue says what for); a redo may still be made meanwhile.
  if (s.queue_wait && r.active === null && !r.director_busy) return status("Queue waiting", "neutral");
  if (r.active !== null || r.pending_revision !== null || r.director_busy || queued > 0) {
    return status("Rendering next segment", "busy"); // W6: the progress beside it says how many wait
  }
  const last = [...s.revisions].reverse().find((rec) => rec.epoch === s.epoch && rec.kind === "continuation");
  // Plain words (no exception class, job id or exit code), and the label says what happened. Once the user has taken
  // that direction back, the scene's status as it is now.
  if (last?.status === "failed" && !takenBack(last)) {
    return status("The last direction failed", "error", revisionError(last, true, Boolean(s.renders_paused)));
  }
  if (s.scene_media?.over_ceiling) {
    const gib = (s.scene_media.bytes / 1024 ** 3).toFixed(1);
    return status("Ready", "ok", `This scene holds ${gib} GiB, above the media cap; every segment is kept.`);
  }
  return status("Ready", "ok");
}
