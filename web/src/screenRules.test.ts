import { describe, expect, it } from "vitest";

import type { RevisionView, StateSnapshot } from "./api";
import { CRASH_TEXT, STOPPED_TEXT } from "./crashRules";
import { failedOpening, seedShowsDirector, showsDirectionBar } from "./screenRules";

function rec(n: number, kind: string, status: string, error: string | null, epoch = 2): RevisionView {
  return { revision: n, epoch, kind, status, instruction: "she drops the vase", resolved_prompt: null, direction_mode: null,
    director_failure: null, error, media: null };
}

function snap(patch: Partial<StateSnapshot>): StateSnapshot {
  return {
    stream: "s1", seq: 0, epoch: 2, mode: "seeded_opening", epoch_status: "failed", preview: null, segments: [], current: null,
    rendering: { active: null, pending_revision: null, director_busy: false }, revisions: [],
    preferences: { width: 768, height: 448, fps: 24 }, profiles: [], last_error: null, ...patch,
  } as StateSnapshot;
}

describe("what the main screen shows (W6)", () => {
  it("shows the direction bar only with a scene to direct (or an earlier scene on screen)", () => {
    expect(showsDirectionBar(false, false)).toBe(false);
    expect(showsDirectionBar(true, false)).toBe(true);
    expect(showsDirectionBar(false, true)).toBe(true);
  });

  it("puts one director switch on screen: the bar's, else the starting-image panel's", () => {
    expect(seedShowsDirector(false)).toBe(true);
    expect(seedShowsDirector(true)).toBe(false);
  });

  it("says why an opening failed in plain words, never the raw error", () => {
    const failed = failedOpening(snap({ revisions: [rec(4, "seeded_opening", "failed", "WorkerJobError: INTERNAL: scripted render failure")] }));
    expect(failed).toEqual({ revision: 4, reason: "Scripted render failure." });
    const crash = "WorkerCrashed: GPU worker failed during e0002-r000004-action (worker exited, exit 15 (0x0000000F))";
    expect(failedOpening(snap({ revisions: [rec(4, "seeded_opening", "failed", crash)] }))?.reason).toBe(CRASH_TEXT);
    expect(failedOpening(snap({ revisions: [rec(4, "literal_anchor", "failed", "interrupted: the app stopped")] }))?.reason).toBe(STOPPED_TEXT);
    expect(failedOpening(snap({ revisions: [], last_error: null }))).toEqual({ revision: null, reason: "It could not be made." });
  });

  it("is nothing for a scene that did not fail, or an earlier scene's failed opening", () => {
    expect(failedOpening(snap({ epoch_status: "ready" }))).toBeNull();
    expect(failedOpening(null)).toBeNull();
    const other = failedOpening(snap({ revisions: [rec(1, "seeded_opening", "failed", "boom", 1)], last_error: "boom 2" }));
    expect(other).toEqual({ revision: null, reason: "Boom 2." });
  });
});
