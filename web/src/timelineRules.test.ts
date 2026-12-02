// The timeline's pure rules: scene lines, the export report in frames, missing segments,
// and the history per scene or across every scene.

import { describe, expect, it } from "vitest";
import type { ExportView, HistoryRevision, RevisionView, SceneSummary } from "./api";
import {
  bytesText,
  durationText,
  exportActive,
  exportText,
  groupByScene,
  mergeRevisions,
  missingText,
  sceneLine,
  sceneTitle,
  startedText,
} from "./timelineRules";

function scene(patch: Partial<SceneSummary> = {}): SceneSummary {
  return {
    epoch: 2, current: false, continue: { can: true, why: null }, status: "ready", mode: "seeded_opening", started_at: "2026-11-23T10:00:00+00:00",
    title: "he waves", size: { width: 768, height: 448 }, segments: 5, missing: 0, frames: 1440, fps: 24, duration_s: 60,
    directions: 4, preview: null, ...patch,
  };
}

function exported(patch: Partial<ExportView> = {}): ExportView {
  return {
    id: "x", epoch: 2, state: "done", segments: 5, segment_revisions: [7, 8, 9, 10, 11], missing: [], expected_frames: 1440,
    frames: 1440, fps: 24, duration_s: 60, bytes: 23_400_000, video: "copy", audio: "aac", error: null,
    file_name: "scene-2.mp4", url: "/api/exports/x/file", ...patch,
  };
}

function rev(revision: number, epoch: number, patch: Partial<HistoryRevision> = {}): HistoryRevision {
  return {
    revision, epoch, kind: "continuation", status: "published", instruction: `r${revision}`, resolved_prompt: null,
    direction_mode: null, director_failure: null, error: null, media: null, ...patch,
  };
}

describe("durations and sizes", () => {
  it("reads like a clock", () => {
    expect(durationText(0)).toBe("0:00");
    expect(durationText(36)).toBe("0:36");
    expect(durationText(60)).toBe("1:00");
    expect(durationText(3725)).toBe("1:02:05");
    expect(durationText(null)).toBe("0:00");
  });

  it("bytes", () => {
    expect(bytesText(512)).toBe("512 bytes");
    expect(bytesText(23_400_000)).toBe("22.3 MB");
    expect(bytesText(2 * 1024 ** 3)).toBe("2.00 GB");
  });

  it("an unreadable start time is left out", () => {
    expect(startedText("nope")).toBe("");
    expect(startedText("2026-11-23T10:00:00+00:00")).toMatch(/^2026-11-2\d \d\d:\d\d$/);
  });
});

describe("the scene list", () => {
  it("says what can be watched and what is gone", () => {
    expect(sceneLine(scene())).toBe("5 segments · 1:00 · 768×448");
    expect(sceneLine(scene({ segments: 3, missing: 2, duration_s: 36 }))).toBe("3 segments · 0:36 · 2 missing · 768×448");
    expect(sceneLine(scene({ segments: 0, status: "failed", duration_s: 0 }))).toBe("The opening failed · 768×448");
    expect(sceneLine(scene({ segments: 1, duration_s: 12 }))).toBe("1 segment · 0:12 · 768×448");
  });

  it("titles a scene by its words, else by its image", () => {
    expect(sceneTitle(scene())).toBe("he waves");
    expect(sceneTitle(scene({ title: null, mode: "literal_anchor" }))).toBe("Starting image");
  });
});

describe("the export report", () => {
  it("is in frames: the joined file holds the frames the player shows", () => {
    expect(exportText(exported())).toBe(
      "Scene 2 is ready: 5 segments, 1,440 frames (1:00 at 24 FPS, the same frames the player shows), 22.3 MB, " +
        "video copied, not re-encoded.",
    );
    expect(exportText(exported({ state: "running", frames: null, bytes: null }))).toBe(
      "Exporting Scene 2: joining 5 segments (1,440 frames)…",
    );
    expect(exportText(exported({ video: "encode" }))).toContain("video re-encoded");
    expect(exportText(exported({ state: "failed", error: "disk full" }))).toBe("The export of Scene 2 failed: disk full.");
    expect(exportText(exported({ state: "failed", error: null }))).toBe("The export of Scene 2 failed. Try again; if it fails again, restart the app.");
    expect(exportText(exported({ state: "downloaded" }))).toBe("Scene 2 was downloaded; the temporary file was removed.");
  });

  it("names missing segments plainly", () => {
    const missing = [
      { bundle_id: "e1-r4", revision: 4, reason: "its video file was removed" },
      { bundle_id: "e1-r7", revision: 7, reason: "its video file was removed" },
    ];
    expect(missingText([], 3)).toBeNull();
    expect(missingText(missing, 3)).toBe(
      "2 segments are missing (the video was removed to keep the media folder under its size cap): #4, #7. " +
        "The export joins the 3 segments that remain.",
    );
    expect(missingText(missing.slice(0, 1), 1)).toContain("1 segment is missing");
    expect(missingText(missing.slice(0, 1), 1)).toContain("The export joins the 1 segment that remains.");
    expect(missingText(missing, 2, "player")).toContain("The player plays the 2 segments that remain, and an export joins them.");
    expect(missingText(missing, 0)).toContain("Nothing is left to play or join.");
  });

  it("is active while it runs and while its file waits", () => {
    expect(exportActive(null)).toBe(false);
    expect(exportActive(exported({ state: "running" }))).toBe(true);
    expect(exportActive(exported())).toBe(true);
    expect(exportActive(exported({ state: "downloaded" }))).toBe(false);
  });
});

describe("history per scene or across all scenes", () => {
  it("lays the live statuses over the stored scene history", () => {
    const stored = [rev(5, 2, { bundle_id: "b5", segment: true }), rev(6, 2, { status: "rendering" })];
    const live: RevisionView[] = [
      rev(6, 2, { status: "published", media: { bundle_id: "b6", kind: "action", action_url: "/media/b6/action.mp4" } }),
      rev(7, 2, { status: "queued" }),
      rev(3, 1), // another scene: not this one's
    ];
    const merged = mergeRevisions(stored, live, 2);
    expect(merged.map((r) => [r.revision, r.status, r.segment ?? false])).toEqual([
      [5, "published", true],
      [6, "published", true],
      [7, "queued", false],
    ]);
    expect(merged[1].bundle_id).toBe("b6");
  });

  it("groups every scene, newest first", () => {
    const groups = groupByScene([rev(1, 1), rev(2, 1), rev(3, 2), rev(4, 3)], 3);
    expect(groups.map((g) => [g.epoch, g.current, g.revisions.map((r) => r.revision)])).toEqual([
      [3, true, [4]],
      [2, false, [3]],
      [1, false, [2, 1]],
    ]);
  });
});
