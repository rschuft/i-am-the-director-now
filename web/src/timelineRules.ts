// Pure rules of the timeline: the scene list's lines, the export's plain report, and the
// history merged per scene or across all scenes. No React, no fetch: vitest covers them.

import { failed, TRY_AGAIN } from "./errorWords";
import type { ExportView, HistoryRevision, MissingSegment, RevisionView, SceneSummary } from "./api";

/** ``m:ss`` (or ``h:mm:ss``) of a duration in seconds. */
export function durationText(seconds: number | null | undefined): string {
  const total = Math.max(0, Math.round(seconds ?? 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export function bytesText(bytes: number | null | undefined): string {
  const b = Math.max(0, bytes ?? 0);
  if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(2)} GB`;
  if (b >= 1024 ** 2) return `${(b / 1024 ** 2).toFixed(1)} MB`;
  if (b >= 1024) return `${Math.round(b / 1024)} KB`;
  return `${b} bytes`;
}

function plural(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
}

/** ``2026-11-23 14:05`` in local time (empty for an unreadable timestamp). */
export function startedText(iso: string | null | undefined): string {
  const at = iso ? new Date(iso) : null;
  if (!at || Number.isNaN(at.getTime())) return "";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${at.getFullYear()}-${pad(at.getMonth() + 1)}-${pad(at.getDate())} ${pad(at.getHours())}:${pad(at.getMinutes())}`;
}

/** The scene list's second line: what can be watched, and what is gone. */
export function sceneLine(scene: SceneSummary): string {
  const parts: string[] = [];
  if (scene.segments === 0 && scene.missing === 0) {
    parts.push(scene.status === "failed" ? "The opening failed" : scene.status === "initializing" ? "Opening…" : "No segments");
  } else {
    parts.push(`${plural(scene.segments, "segment")} · ${durationText(scene.duration_s)}`);
  }
  if (scene.missing > 0) parts.push(`${scene.missing} missing`);
  parts.push(`${scene.size.width}×${scene.size.height}`);
  return parts.join(" · ");
}

export function sceneTitle(scene: SceneSummary): string {
  return scene.title ?? (scene.mode === "literal_anchor" ? "Starting image" : "Untitled scene");
}

/** Segments (by direction number) whose video is gone: what the player skips (``"player"``) and the export
 * leaves out (``"export"``). */
export function missingText(missing: MissingSegment[], remaining: number, about: "export" | "player" = "export"): string | null {
  if (missing.length === 0) return null;
  const which = missing.map((m) => (m.revision === null ? m.bundle_id : `#${m.revision}`)).join(", ");
  const verb = missing.length === 1 ? "segment is" : "segments are";
  const left = `${plural(remaining, "segment")} that ${remaining === 1 ? "remains" : "remain"}`;
  const rest =
    remaining === 0
      ? "Nothing is left to play or join."
      : about === "export"
        ? `The export joins the ${left}.`
        : `The player plays the ${left}, and an export joins them.`;
  return `${missing.length} ${verb} missing (the video was removed to keep the media folder under its size cap): ${which}. ${rest}`;
}

/** The export's plain report, in frames: the joined file holds exactly the frames the player shows. */
export function exportText(view: ExportView): string {
  const scene = `Scene ${view.epoch}`;
  switch (view.state) {
    case "running":
      return `Exporting ${scene}: joining ${plural(view.segments, "segment")} (${plural(view.expected_frames, "frame")})…`;
    case "done": {
      const frames = view.frames ?? view.expected_frames;
      const how = view.video === "copy" ? "video copied, not re-encoded" : "video re-encoded";
      return (
        `${scene} is ready: ${plural(view.segments, "segment")}, ${plural(frames, "frame")} ` +
        `(${durationText(view.duration_s)} at ${view.fps} FPS, the same frames the player shows), ` +
        `${bytesText(view.bytes)}, ${how}.`
      );
    }
    case "failed":
      return failed(`The export of ${scene} failed`, view.error, TRY_AGAIN);
    case "downloaded":
      return `${scene} was downloaded; the temporary file was removed.`;
    case "discarded":
      return `The export of ${scene} was replaced; export it again to download it.`;
    case "deleted":
      return `The export of ${scene} was removed: the scene, or part of it, was deleted.`;
  }
}

export function exportActive(view: ExportView | null): boolean {
  return view !== null && (view.state === "running" || view.state === "done");
}

/** One scene's history: the stored records, with the live page model's newer statuses laid over them. */
export function mergeRevisions(stored: HistoryRevision[], live: RevisionView[], epoch: number): HistoryRevision[] {
  const byRevision = new Map<number, HistoryRevision>();
  for (const r of stored) byRevision.set(r.revision, r);
  for (const r of live) {
    if (r.epoch !== epoch) continue;
    const base = byRevision.get(r.revision);
    const segment = base?.segment ?? (r.status === "published" && r.kind !== "literal_anchor" && r.media?.action_url != null);
    byRevision.set(r.revision, {
      ...base,
      ...r,
      bundle_id: base?.bundle_id ?? r.media?.bundle_id ?? null,
      segment,
      segment_missing: base?.segment_missing ?? false,
    });
  }
  return [...byRevision.values()].sort((a, b) => a.revision - b.revision);
}

export interface SceneGroup {
  epoch: number;
  current: boolean;
  revisions: HistoryRevision[]; // newest first
}

/** Every scene's history, newest scene first, each newest revision first. */
export function groupByScene(revisions: HistoryRevision[], current: number): SceneGroup[] {
  const groups = new Map<number, HistoryRevision[]>();
  for (const r of revisions) {
    const list = groups.get(r.epoch) ?? [];
    list.push(r);
    groups.set(r.epoch, list);
  }
  return [...groups.entries()]
    .sort((a, b) => b[0] - a[0])
    .map(([epoch, list]) => ({
      epoch,
      current: epoch === current,
      revisions: [...list].sort((a, b) => b.revision - a.revision),
    }));
}
