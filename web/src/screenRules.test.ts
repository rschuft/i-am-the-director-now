import { describe, expect, it } from "vitest";

import type { RevisionView, StateSnapshot } from "./api";
import { failedOpening, seedShowsDirector, showsDirectionBar, startAgainHint, startAgainLabel } from "./screenRules";

describe("Start again with a storyboard (W66)", () => {
  const board = (beats: number[], planned: number[] = [], blocked: { beat: number; reason: string } | null = null) => ({ beats, planned, blocked });
  const SAME = "A new scene from the same image, words and settings";
  const OTHER = "Or choose another image below: the storyboard then stays with this scene.";

  it("stays as it is without one", () => {
    expect(startAgainLabel(null)).toBe("Start again");
    expect(startAgainHint(null)).toBe(`${SAME}. Or choose another image below.`);
  });

  it("names how many beats it sends and what happens to each", () => {
    expect(startAgainLabel(board([1, 2, 3]))).toBe("Start again (3 beats)");
    expect(startAgainLabel(board([1]))).toBe("Start again (1 beat)");
    expect(startAgainHint(board([1, 2, 3]))).toBe(
      `${SAME}, with its storyboard. Beats 1–3 are sent to the video model, in order. ${OTHER}`,
    );
    expect(startAgainHint(board([1], [2]))).toBe(
      `${SAME}, with its storyboard. Beat 1 is sent to the video model. Beat 2 stays planned. ${OTHER}`,
    );
    expect(startAgainHint(board([1, 3], [2, 4]))).toBe(
      `${SAME}, with its storyboard. Beats 1 and 3 are sent to the video model, in order. Beats 2 and 4 stay planned. ${OTHER}`,
    );
  });

  it("says why a beat is not sent, and that those after it stay planned", () => {
    // W86 (ruling C1) changed this on purpose: only a picture still being made holds a beat back now.
    expect(startAgainHint(board([1, 2], [3, 4], { beat: 3, reason: "its end picture is still being made" }))).toBe(
      `${SAME}, with its storyboard. Beats 1–2 are sent to the video model, in order. ` +
        `Beat 3 is not sent: its end picture is still being made. Beat 4 stays planned. ${OTHER}`,
    );
  });

  it("names the beats it sends without their end picture, which is undone (W86, C1)", () => {
    expect(startAgainHint({ ...board([1, 2, 3]), bare: [2] })).toBe(
      `${SAME}, with its storyboard. Beats 1–3 are sent to the video model, in order. ` +
        `Beat 2 goes without its end picture, which is not done. ${OTHER}`,
    );
    expect(startAgainHint({ ...board([1, 2, 3]), bare: [1, 3] })).toContain(
      "Beats 1 and 3 go without their end pictures, which are not done.",
    );
    expect(startAgainHint({ ...board([1, 2]), bare: [] })).toBe(startAgainHint(board([1, 2])));
  });

  it("sends the opening alone when none of its beats goes along", () => {
    expect(startAgainLabel(board([], [1, 2]))).toBe("Start again");
    expect(startAgainHint(board([], [1, 2]))).toBe(`${SAME}, with its storyboard. Beats 1–2 stay planned. ${OTHER}`);
  });
});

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
    const opening = rec(4, "seeded_opening", "failed", "WorkerJobError: INTERNAL: scripted render failure");
    const reason = (error_text: string | null) => failedOpening(snap({ revisions: [{ ...opening, error_text }] }));
    expect(reason("The video worker stopped unexpectedly.")).toEqual({ revision: 4, reason: "The video worker stopped unexpectedly." });
    const unsaid = "It could not be made. If Start again fails too, restart the app.";
    expect([reason(null)?.reason, reason(".")?.reason]).toEqual([unsaid, unsaid]);
    // Start again is refused while a job holds the GPU: nothing says to press it then.
    const paused = snap({ revisions: [{ ...opening, error_text: null }], renders_paused: "Rendering is paused while the starting image is made." });
    expect(failedOpening(paused)?.reason).toBe("It could not be made.");
    expect(failedOpening(snap({ revisions: [], last_error: "revision 4 render: KeyError: 'x'" }))).toEqual({ revision: null, reason: unsaid });
  });

  it("is nothing for a scene that did not fail, or an earlier scene's failed opening", () => {
    expect(failedOpening(snap({ epoch_status: "ready" }))).toBeNull();
    expect(failedOpening(null)).toBeNull();
    const other = failedOpening(snap({ revisions: [rec(1, "seeded_opening", "failed", "boom", 1)], last_error_text: "boom 2" }));
    expect(other).toEqual({ revision: null, reason: "Boom 2." });
  });
});
