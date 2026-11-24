// Deleting (post-S13 X1): which delete a history entry offers, the dialog's words, and how the players follow.

import { describe, expect, it } from "vitest";
import type { DeletePreview, DeleteReport, HistoryRevision, ServerEvent, SlotView } from "./api";
import { deleteDoneText, deleteLines, deleteNotes, deleteTitle, entryDeleteAction, spaceLine, touchedScenes } from "./deleteRules";
import { playbackInputsForEvent } from "./model";
import { initialPlayback, reducePlayback, type PlaybackSegment, type PlaybackState } from "./playback/machine";

function rev(revision: number, patch: Partial<HistoryRevision> = {}): HistoryRevision {
  return {
    revision, epoch: 3, kind: "continuation", status: "published", instruction: `r${revision}`, resolved_prompt: null,
    direction_mode: null, director_failure: null, error: null, media: null, bundle_id: `b${revision}`, ...patch,
  };
}

const SLOTS: SlotView[] = [
  { slot: 10, position: 1, latest: false, active: 10, takes: [] },
  { slot: 11, position: 2, latest: false, active: 14, takes: [] },
  { slot: 12, position: 3, latest: true, active: 12, takes: [] },
];

function preview(patch: Partial<DeletePreview> = {}): DeletePreview {
  return {
    kind: "segment", epoch: 3, epochs: [], target: 11, scenes: 0, revisions: 4, segments: 2, takes: 1, entries: 1,
    files: 3, bytes: 5 * 1024 ** 2, live: true, ends_scene: false, blocked: null, in_use: { files: 0, bytes: 0 },
    exports: { files: 0, bytes: 0 }, ...patch,
  };
}

function report(patch: Partial<DeleteReport> = {}): DeleteReport {
  return {
    kind: "segment", epoch: 3, epochs: [], target: 11, scenes: 0, revisions: 4, segments: 2, takes: 1, entries: 1,
    files: 3, bytes: 5 * 1024 ** 2, ended_scene: false, bundle_ids: ["b11", "b12"], head_bundle_id: "b10",
    freed: { files: 3, bytes: 5 * 1024 ** 2 }, deferred: { files: 0, bytes: 0 }, ...patch,
  };
}

describe("what a history entry offers", () => {
  it("an opening deletes its scene, the playing take its segment, another take itself, a failed entry itself", () => {
    expect(entryDeleteAction(rev(10, { kind: "seeded_opening" }), SLOTS)?.target).toEqual({ kind: "scene", epoch: 3 });
    expect(entryDeleteAction(rev(9, { kind: "literal_anchor" }), undefined)?.label).toBe("Delete scene…");
    const segment = entryDeleteAction(rev(14, { slot: 11, redo: { mode: "body", replaces: 11 } as never }), SLOTS);
    expect(segment?.target).toEqual({ kind: "segment", epoch: 3, slot: 11 });
    expect(segment?.title).toContain("segment 2 and every later segment");
    expect(entryDeleteAction(rev(11, { slot: 11 }), SLOTS)).toMatchObject({ label: "Delete take…", target: { kind: "entry", revision: 11 } });
    expect(entryDeleteAction(rev(15, { status: "failed", bundle_id: null }), SLOTS)).toMatchObject({ label: "Delete…", target: { kind: "entry", revision: 15 } });
    expect(entryDeleteAction(rev(16, { status: "superseded", bundle_id: null }), SLOTS)?.target).toEqual({ kind: "entry", revision: 16 });
  });

  it("nothing is offered while an entry is queued or being made", () => {
    for (const status of ["received", "queued", "directing", "directed", "rendering", "packaged", "validated"]) {
      expect(entryDeleteAction(rev(17, { status, bundle_id: null }), SLOTS)).toBeNull();
    }
  });

  it("without the take lists (every scene's history) the server's active-take flag decides", () => {
    expect(entryDeleteAction(rev(11, { active_take: false }), undefined)?.label).toBe("Delete take…");
    expect(entryDeleteAction(rev(12, { active_take: true }), undefined)?.target).toEqual({ kind: "segment", epoch: 3, slot: 12 });
  });
});

describe("the confirmation dialog's words", () => {
  it("states what goes and the disk space it frees", () => {
    const p = preview();
    expect(deleteTitle({ kind: "segment", epoch: 3, slot: 11 }, p)).toBe("Delete these segments?");
    expect(deleteLines(p)).toEqual([
      "2 segments: this one and every later one",
      "1 other take of a segment",
      "1 history entry without video (failed or replaced)",
    ]);
    expect(spaceLine(p)).toBe("Frees 5.0 MB of disk space (3 files).");
    expect(deleteNotes(p)).toEqual([
      "The scene continues from the segment before, as if these were never made.",
      "This cannot be undone.",
    ]);
  });

  it("a scene, the current scene, every scene, an entry", () => {
    const current = preview({ kind: "scene", epochs: [3], ends_scene: true, segments: 1, takes: 0, entries: 0 });
    expect(deleteTitle({ kind: "scene", epoch: 3 }, current)).toBe("Delete Scene 3?");
    expect(deleteLines(current)[0]).toBe("Scene 3 (the current scene), with its history");
    expect(deleteNotes(current)[0]).toContain("returns to “Add a starting image”");
    const all = preview({ kind: "all", epoch: null, scenes: 4, live: true, ends_scene: true, exports: { files: 1, bytes: 9 } });
    expect(deleteTitle({ kind: "all" }, all)).toBe("Delete all scenes?");
    expect(deleteLines(all)).toContain("4 scenes, with their history");
    expect(deleteLines({ ...all, scenes: 1 })).toContain("1 scene, with its history");
    expect(deleteLines(all)).toContain("1 export file");
    expect(deleteNotes(all)).toContain("The cast, actors, trained LoRAs, reference sheets, settings and models are kept.");
    const entry = preview({ kind: "entry", segments: 0, takes: 0, entries: 1, files: 0, bytes: 0 });
    expect(deleteTitle({ kind: "entry", revision: 15 }, entry)).toBe("Delete this history entry?");
    expect(spaceLine(entry)).toBe("No files on disk: only the history entry goes.");
    expect(deleteTitle({ kind: "segment", epoch: 3, slot: 10 }, preview({ kind: "scene", epoch: 3 }))).toBe("Delete Scene 3?");
  });

  it("names what is in use and is removed later", () => {
    const p = preview({ in_use: { files: 1, bytes: 2 * 1024 ** 2 } });
    expect(deleteNotes(p)).toContain(
      "1 file (2.0 MB) is in use (playing, exporting or read by a running job): removed as soon as that ends.",
    );
    expect(deleteDoneText(report({ freed: { files: 2, bytes: 1024 ** 2 }, deferred: { files: 1, bytes: 2 * 1024 ** 2 } }))).toBe(
      "Deleted 2 segments. Freed 1.0 MB. 1 file (2.0 MB) still in use is removed as soon as it is let go.",
    );
    expect(deleteDoneText(report({ kind: "all", scenes: 2, ended_scene: true }))).toBe(
      "Deleted 2 scenes. Freed 5.0 MB. The current scene ended: add a starting image to start a new one.",
    );
  });

  it("the scenes a delete touched", () => {
    expect(touchedScenes(report())).toEqual({ gone: new Set(), changed: new Set([3]), all: false });
    expect(touchedScenes(report({ kind: "scene", epochs: [3] }))).toEqual({ gone: new Set([3]), changed: new Set(), all: false });
    expect(touchedScenes(report({ kind: "all", epoch: null, epochs: [1, 3] })).all).toBe(true);
  });
});

function segment(id: string): PlaybackSegment {
  return { bundleId: id, epoch: 3, revision: null, url: `/media/${id}/action.fmp4`, duration: 12 };
}

function playing(current: string | null): PlaybackState {
  return { ...initialPlayback, epoch: 3, segments: ["b10", "b11", "b12"].map(segment), current, generation: 4 };
}

function deleted(data: Record<string, unknown>, epoch = 3): ServerEvent {
  return { seq: 9, kind: "history.deleted", epoch, revision: null, data } as ServerEvent;
}

describe("the player follows a delete (post-S13 X1)", () => {
  it("deleted segments leave the timeline, which starts over at the segment on screen", () => {
    const next = reducePlayback(playing("b10"), { type: "removed", epoch: 3, bundleIds: ["b11", "b12"] });
    expect(next.segments.map((s) => s.bundleId)).toEqual(["b10"]);
    expect([next.current, next.start, next.generation]).toEqual([null, "b10", 5]);
  });

  it("when the segment on screen goes, the timeline starts at the new last segment", () => {
    const next = reducePlayback(playing("b12"), { type: "removed", epoch: 3, bundleIds: ["b12"] });
    expect([next.start, next.segments.length]).toEqual(["b11", 2]);
  });

  it("another scene's or an unknown segment changes nothing", () => {
    const state = playing("b10");
    expect(reducePlayback(state, { type: "removed", epoch: 2, bundleIds: ["b11"] })).toBe(state);
    expect(reducePlayback(state, { type: "removed", epoch: 3, bundleIds: ["zz"] })).toBe(state);
  });

  it("the server's event: the current scene ended resets the player; deleted latest segments are removed", () => {
    expect(playbackInputsForEvent(deleted({ ended: true, live: true, bundle_ids: [] }, 0))).toEqual([{ type: "reset" }]);
    expect(playbackInputsForEvent(deleted({ ended: false, live: true, bundle_ids: ["b12"] }))).toEqual([
      { type: "removed", epoch: 3, bundleIds: ["b12"] },
    ]);
    expect(playbackInputsForEvent(deleted({ ended: false, live: false, bundle_ids: ["b2"] }, 1))).toEqual([]);
  });
});
