// Pure rules of deleting (post-S13 X1): which delete a history entry offers, and the plain words of the confirmation
// dialog and its result. No React, no fetch: vitest covers them. The server decides; these only explain.

import type { DeletePreview, DeleteReport, DeleteTarget, HistoryRevision, SlotView } from "./api";
import { bytesText } from "./timelineRules";

const OPEN = new Set(["received", "queued", "directing", "directed", "rendering", "packaged", "validated"]);

export interface DeleteAction {
  label: string; // the link's text
  title: string; // its tooltip
  target: DeleteTarget;
}

function plural(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
}

/** The delete a history entry offers (null: none, while it is still queued or being made). */
export function entryDeleteAction(r: HistoryRevision, slots: SlotView[] | undefined): DeleteAction | null {
  if (OPEN.has(r.status)) return null;
  const opening = r.kind !== "continuation" && (r.slot ?? r.revision) === r.revision && !r.redo;
  if (opening) {
    return { label: "Delete scene…", title: `Delete Scene ${r.epoch}: its segments, history and files`, target: { kind: "scene", epoch: r.epoch } };
  }
  if (r.status === "published" && r.bundle_id) {
    const slotId = r.slot ?? r.revision;
    const slot = slots?.find((s) => s.slot === slotId);
    const active = slot ? slot.active === r.revision : r.active_take !== false;
    if (active) {
      const which = slot ? `segment ${slot.position}` : "this segment";
      return {
        label: "Delete segment…",
        title: `Delete ${which} and every later segment of the scene (the next segments continue from it)`,
        target: { kind: "segment", epoch: r.epoch, slot: slotId },
      };
    }
    return { label: "Delete take…", title: "Delete this take (it does not play)", target: { kind: "entry", revision: r.revision } };
  }
  return { label: "Delete…", title: "Delete this history entry (it holds no video)", target: { kind: "entry", revision: r.revision } };
}

/** The dialog's heading. */
export function deleteTitle(target: DeleteTarget, preview: DeletePreview | null): string {
  const kind = preview?.kind ?? target.kind;
  if (kind === "all") return "Delete all scenes?";
  if (kind === "scene") return `Delete Scene ${preview?.epoch ?? (target.kind === "scene" || target.kind === "segment" ? target.epoch : "")}?`;
  if (kind === "segment") return preview && preview.segments > 1 ? "Delete these segments?" : "Delete this segment?";
  if (kind === "take") return "Delete this take?";
  return "Delete this history entry?";
}

/** What goes, one line each (counts; the disk space is :func:`spaceLine`). */
export function deleteLines(p: DeletePreview): string[] {
  const lines: string[] = [];
  if (p.kind === "all") lines.push(`${plural(p.scenes, "scene")}, with ${p.scenes === 1 ? "its" : "their"} history`);
  else if (p.kind === "scene") lines.push(`Scene ${p.epoch}${p.live ? " (the current scene)" : ""}, with its history`);
  if (p.segments > 0) {
    lines.push(p.kind === "segment" && p.segments > 1 ? `${plural(p.segments, "segment")}: this one and every later one` : plural(p.segments, "segment"));
  }
  if (p.takes > 0) lines.push(`${plural(p.takes, "other take")} of ${p.takes === 1 ? "a segment" : "segments"}`);
  if (p.entries > 0) lines.push(plural(p.entries, "history entry", "history entries") + " without video (failed or replaced)");
  if (p.exports.files > 0) lines.push(plural(p.exports.files, "export file"));
  return lines;
}

export function spaceLine(p: DeletePreview): string {
  if (p.files === 0) return "No files on disk: only the history entry goes.";
  return `Frees ${bytesText(p.bytes)} of disk space (${plural(p.files, "file")}).`;
}

/** The notes under the list: what changes for the current scene, what stays, what is in use. */
export function deleteNotes(p: DeletePreview): string[] {
  const notes: string[] = [];
  if (p.ends_scene) notes.push("This is the current scene: it ends, and the app returns to “Add a starting image”.");
  else if (p.live && p.kind === "segment") notes.push("The scene continues from the segment before, as if these were never made.");
  // Post-S13 W2: deleting the scene clears its queue.
  if (p.ends_scene && (p.clears_waiting ?? 0) > 0) {
    notes.push(`${plural(p.clears_waiting ?? 0, "waiting direction")} ${(p.clears_waiting ?? 0) === 1 ? "leaves" : "leave"} the queue with it.`);
  }
  if (p.kind === "all") {
    notes.push("The cast, actors, trained LoRAs, reference sheets, settings and models are kept.");
  }
  if (p.in_use.files > 0) {
    notes.push(
      `${plural(p.in_use.files, "file")} (${bytesText(p.in_use.bytes)}) ${p.in_use.files === 1 ? "is" : "are"} in use ` +
        "(playing, exporting or read by a running job): removed as soon as that ends.",
    );
  }
  notes.push("This cannot be undone.");
  return notes;
}

/** The plain result once it is done. */
export function deleteDoneText(r: DeleteReport): string {
  const what =
    r.kind === "all"
      ? `Deleted ${plural(r.scenes, "scene")}`
      : r.kind === "scene"
        ? `Deleted Scene ${r.epoch}`
        : r.kind === "segment"
          ? `Deleted ${plural(r.segments, "segment")}`
          : r.kind === "take"
            ? "Deleted the take"
            : "Deleted the history entry";
  let text = `${what}. Freed ${bytesText(r.freed.bytes)}.`;
  if (r.deferred.files > 0) {
    text += ` ${plural(r.deferred.files, "file")} (${bytesText(r.deferred.bytes)}) still in use ${r.deferred.files === 1 ? "is" : "are"} removed as soon as ${r.deferred.files === 1 ? "it is" : "they are"} let go.`;
  }
  if (r.ended_scene) text += " The current scene ended: add a starting image to start a new one.";
  return text;
}

/** The scenes a delete touched (to close or reload what the page shows of them). */
export function touchedScenes(r: DeleteReport): { gone: Set<number>; changed: Set<number>; all: boolean } {
  const gone = new Set(r.epochs);
  const changed = new Set<number>(r.epoch !== null && !gone.has(r.epoch) ? [r.epoch] : []);
  return { gone, changed, all: r.kind === "all" };
}
