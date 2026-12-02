// The timeline: every scene (another one is watched, or continued: W83), history, export and deleting.

import { call, JSON_HEADERS } from "./apiCore";
import type { PreviewView, RevisionView, SceneModelView, SegmentView, Size, SlotView } from "./apiState";

// --- the timeline: every scene, history, export ------------------

/** One scene of the scene list (GET /api/scenes), newest first. */
export interface SceneSummary {
  epoch: number;
  current: boolean;
  // W83: another scene can be continued (made the one being directed); null for the current scene.
  continue: { can: boolean; why: string | null } | null;
  status: "initializing" | "ready" | "failed";
  mode: string;
  started_at: string;
  title: string | null; // the seed prompt, else the first direction; null for an image alone
  size: Size;
  segments: number; // segments that can still be played
  missing: number; // published segments whose video is gone (removed to stay under the media cap)
  frames: number;
  fps: number;
  duration_s: number;
  directions: number;
  preview: PreviewView | null;
  model?: SceneModelView | null; // the GPU bundle the scene started on
}

export interface ScenesView {
  current: number;
  scenes: SceneSummary[];
}

export interface MissingSegment {
  bundle_id: string;
  revision: number | null;
  reason: string;
}

/** A history entry as GET /api/scenes/{epoch} and GET /api/history return it (no verified media view). */
export interface HistoryRevision extends RevisionView {
  bundle_id?: string | null;
  segment?: boolean; // its segment can still be played
  segment_missing?: boolean; // it was published, but its video is gone
  active_take?: boolean; // it is its segment's active take (only those are in the timeline)
}

export interface SceneDetail {
  scene: SceneSummary;
  segments: SegmentView[];
  missing: MissingSegment[];
  revisions: HistoryRevision[];
  takes?: SlotView[];
}

export interface HistoryView {
  current: number;
  revisions: HistoryRevision[];
}

export interface ExportView {
  id: string;
  epoch: number;
  state: "running" | "done" | "failed" | "downloaded" | "discarded" | "deleted"; // deleted: its scene changed (X1)
  segments: number;
  segment_revisions: (number | null)[];
  missing: MissingSegment[];
  expected_frames: number; // the player's timeline: the sum of the segments' frames
  frames: number | null; // what the joined file holds (verified equal)
  fps: number;
  duration_s: number | null;
  bytes: number | null;
  video: "copy" | "encode" | null;
  audio: string | null;
  error: string | null;
  file_name: string;
  url: string | null;
}

export function fetchScenes(): Promise<ScenesView> {
  return call<ScenesView>("/api/scenes");
}

export function fetchScene(epoch: number): Promise<SceneDetail> {
  return call<SceneDetail>(`/api/scenes/${epoch}`);
}

export function fetchHistory(): Promise<HistoryView> {
  return call<HistoryView>("/api/history");
}

export function postExport(epoch: number): Promise<ExportView> {
  return call<ExportView>(`/api/scenes/${epoch}/export`, {
    method: "POST",
    body: "{}", // a state-changing request declares its body (the loopback guard)
    headers: { "Content-Type": "application/json" },
  });
}

/** W83: what continuing a scene would do (GET /api/scenes/{epoch}/continue): whether it can be continued (and why
 * not), and one sentence for each thing that stops or is gone (none: no confirmation is needed). */
export interface ContinueView {
  epoch: number;
  can: boolean;
  why: string | null;
  notes: string[];
}

export function fetchContinue(epoch: number): Promise<ContinueView> {
  return call<ContinueView>(`/api/scenes/${epoch}/continue`);
}

export function postContinue(epoch: number): Promise<{ epoch: number }> {
  return call<{ epoch: number }>(`/api/scenes/${epoch}/continue`, {
    method: "POST",
    body: "{}", // a state-changing request declares its body (the loopback guard)
    headers: { "Content-Type": "application/json" },
  });
}

export function fetchExport(id: string): Promise<ExportView> {
  return call<ExportView>(`/api/exports/${encodeURIComponent(id)}`);
}

// --- deleting scenes, segments and history ---------------------------------------------------

/** What to delete: a scene, a segment (and every later one of its scene), a history entry or take, or every scene. */
export type DeleteTarget =
  | { kind: "scene"; epoch: number }
  | { kind: "segment"; epoch: number; slot: number }
  | { kind: "entry"; revision: number }
  | { kind: "all" };

interface DeleteCounts {
  kind: "scene" | "segment" | "entry" | "take" | "all"; // the server's reading (an opening segment is its scene)
  epoch: number | null;
  epochs: number[];
  target: number | null;
  scenes: number;
  revisions: number;
  segments: number; // segments that played in the timeline
  takes: number; // other takes of segments
  entries: number; // history entries without media (failed, superseded)
  files: number;
  bytes: number;
}

export interface DeletePreview extends DeleteCounts {
  live: boolean; // it touches the current scene
  ends_scene: boolean; // the current scene goes: the app returns to "Add a starting image"
  blocked: string | null; // why it cannot be deleted right now
  clears_waiting?: number; // waiting directions that leave the queue with the scene
  in_use: { files: number; bytes: number }; // kept until playback, an export or a running job lets go
  exports: { files: number; bytes: number };
}

export interface DeleteReport extends DeleteCounts {
  ended_scene: boolean;
  bundle_ids: string[]; // segments that left the timeline
  head_bundle_id: string | null;
  freed: { files: number; bytes: number };
  deferred: { files: number; bytes: number };
}

function deleteQuery(target: DeleteTarget): string {
  const params = new URLSearchParams({ kind: target.kind });
  if (target.kind === "scene" || target.kind === "segment") params.set("epoch", String(target.epoch));
  if (target.kind === "segment") params.set("slot", String(target.slot));
  if (target.kind === "entry") params.set("revision", String(target.revision));
  return params.toString();
}

export function fetchDeletePreview(target: DeleteTarget): Promise<DeletePreview> {
  return call<DeletePreview>(`/api/deletion?${deleteQuery(target)}`);
}

function deletePath(target: DeleteTarget): string {
  switch (target.kind) {
    case "scene":
      return `/api/scenes/${target.epoch}`;
    case "segment":
      return `/api/scenes/${target.epoch}/segments/${target.slot}`;
    case "entry":
      return `/api/history/${target.revision}`;
    case "all":
      return "/api/scenes";
  }
}

export function deleteTarget(target: DeleteTarget): Promise<DeleteReport> {
  // Sent only after the confirmation dialog: the server refuses a delete without ``confirm``.
  return call<DeleteReport>(deletePath(target), { method: "DELETE", body: JSON.stringify({ confirm: true }), headers: JSON_HEADERS });
}
