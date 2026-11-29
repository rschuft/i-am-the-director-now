import { describe, expect, it } from "vitest";
import type { RevisionView, StateSnapshot } from "./api";
import { lengthText, partLabel, partsActive, partsOf, segmentLengthNote, splitNote } from "./partRules";
import { queuedDirections } from "./model";
import { progressFor, segmentSeconds } from "./progress";

function rec(n: number, status: string, patch: Partial<RevisionView> = {}): RevisionView {
  return {
    revision: n,
    epoch: 1,
    kind: "continuation",
    status,
    instruction: `beat ${n}`,
    resolved_prompt: null,
    direction_mode: null,
    director_failure: null,
    error: null,
    media: null,
    ...patch,
  };
}

function part(direction: number, index: number, count: number) {
  return { direction, index, count, text: "she stands, walks to the window, then waves" };
}

function snap(revisions: RevisionView[], patch: Partial<StateSnapshot> = {}): StateSnapshot {
  return {
    stream: "s",
    seq: 1,
    epoch: 1,
    mode: "literal_anchor",
    epoch_status: "ready",
    preview: null,
    segments: [],
    current: null,
    rendering: { active: null, pending_revision: null, director_busy: false },
    revisions,
    preferences: { width: 768, height: 448, fps: 24 },
    profiles: [],
    last_error: null,
    ...patch,
  };
}

describe("segment lengths", () => {
  it("shows the chosen length, and a fallback as such", () => {
    expect(lengthText({ frames: 144, seconds: 6, source: "duration-head", predicted_s: 6.2 })).toBe("6 s");
    expect(lengthText({ frames: 76, seconds: 3.167, source: "duration-head" })).toBe("3.2 s");
    expect(lengthText({ frames: 240, seconds: 10, source: "fallback", reason: "no head" })).toBe("10 s (default length)");
    expect(lengthText(null)).toBeNull();
    expect(segmentSeconds(144)).toBe("6 s · ");
    expect(segmentSeconds(undefined)).toBe("");
  });
});

describe("parts of a direction", () => {
  it("lists the latest split direction's parts in order with their state, length and playing part", () => {
    const records = [
      rec(1, "published", { kind: "literal_anchor", instruction: null }),
      rec(2, "published", { part: part(2, 1, 3), length: { frames: 72, seconds: 3, source: "duration-head", predicted_s: 2.9 } }),
      rec(4, "queued", { part: part(2, 3, 3) }),
      rec(3, "rendering", { part: part(2, 2, 3) }),
    ];
    const view = partsOf(snap(records), 2);
    expect(view?.direction).toBe(2);
    expect(view?.text).toBe("she stands, walks to the window, then waves");
    expect(view?.parts.map((p) => [p.revision, p.index, p.state, p.length])).toEqual([
      [2, 1, "playing", "3 s"],
      [3, 2, "rendering", null],
      [4, 3, "waiting", null],
    ]);
    expect(view?.parts[0].title).toContain("Predicted 2.9 s");
    expect(partsActive(view)).toBe(true);
  });

  it("follows the newest direction; a superseded one is no longer active", () => {
    const records = [
      rec(2, "published", { part: part(2, 1, 2) }),
      rec(3, "superseded", { part: part(2, 2, 2) }),
      rec(4, "directing", { part: { direction: 4, index: 1, count: 2, text: "jump, then sit" }, instruction: "jump" }),
      rec(5, "queued", { part: { direction: 4, index: 2, count: 2, text: "jump, then sit" }, instruction: "sit" }),
    ];
    const view = partsOf(snap(records));
    expect(view?.parts.map((p) => [p.beat, p.state])).toEqual([
      ["jump", "directing"],
      ["sit", "waiting"],
    ]);
    const old = partsOf(snap(records.slice(0, 2).map((r, i) => (i === 1 ? r : { ...r, status: "superseded" }))));
    expect(partsActive(old)).toBe(false);
  });

  it("has nothing to show for unsplit directions; labels parts; explains the setting", () => {
    expect(partsOf(snap([rec(2, "published", { part: { direction: 2, index: 1, count: 1 } })]))).toBeNull();
    expect(partLabel(rec(3, "queued", { part: part(2, 2, 3) }))).toBe("part 2 of 3");
    expect(partLabel(rec(3, "queued"))).toBeNull();
    const split = { enabled: true, max_parts: 4, lengths: { min_s: 2, max_s: 10, fallback_s: 10 } };
    expect(splitNote(split)).toContain("up to 4 segments");
    expect(splitNote({ ...split, enabled: false })).toContain("one segment of 2–10 s");
  });

  // W38: the longest segment is a setting (2-20 s, 20 by default) and predicting the length can be turned off.
  it("says the longest and predicting in plain words, and labels a length made at the longest", () => {
    const split = { enabled: false, max_parts: 4, lengths: { min_s: 2, max_s: 20, fallback_s: 20, predicted: true } };
    expect(splitNote(split)).toBe("Off: every direction is one segment of 2–20 s, as long as its action.");
    const fixed = { ...split, lengths: { ...split.lengths, max_s: 12, fallback_s: 12, predicted: false } };
    expect(splitNote(fixed)).toBe("Off: every direction is one segment of 12 s.");
    expect(splitNote({ ...fixed, enabled: true })).toContain("up to 4 segments of 12 s, played in order");
    const setting = { longest_s: 20, predict: true, choices_s: [2, 20], min_s: 2 };
    expect(segmentLengthNote(setting)).toBe(
      "On: each new segment is as long as its action, from 2 s up to 20 s; when its length can't be predicted it is the longest.",
    );
    expect(segmentLengthNote({ ...setting, longest_s: 8, predict: false })).toBe("Off: every new segment is 8 s.");
    // W38c: a continuing segment is at most 19 s, said once the longest is above it.
    const capped = { ...setting, continuation_max_s: 19 };
    expect(segmentLengthNote(capped)).toBe(
      "On: each new segment is as long as its action, from 2 s up to 20 s (a continuing segment up to 19 s); " +
        "when its length can't be predicted it is the longest.",
    );
    expect(segmentLengthNote({ ...capped, predict: false })).toBe("Off: every new segment is 20 s (a continuing segment 19 s).");
    expect(segmentLengthNote({ ...capped, longest_s: 19, predict: false })).toBe("Off: every new segment is 19 s.");
    expect(segmentLengthNote(null)).toBe("");
    const reason = "Predict length from the prompt is off (Settings), so every segment is the longest";
    const longest = { frames: 480, seconds: 20, source: "longest", reason, longest_s: 20 };
    expect(lengthText(longest)).toBe("20 s (longest)");
    expect(lengthText({ frames: 480, seconds: 20, source: "fallback", reason: "no head", longest_s: 20 })).toBe(
      "20 s (default length)",
    );
    expect(lengthText({ frames: 408, seconds: 17, source: "duration-head", predicted_s: 17.2, longest_s: 20 })).toBe("17 s");
    const records = [
      rec(2, "published", { part: part(2, 1, 2), length: longest }),
      rec(3, "published", { part: part(2, 2, 2), length: { frames: 240, seconds: 10, source: "fallback", reason: "no head" } }),
    ];
    const view = partsOf(snap(records));
    expect(view?.parts.map((p) => p.length)).toEqual(["20 s (longest)", "10 s (default length)"]);
    expect(view?.parts[0].title).toContain(`Length: 20 s longest (${reason}).`);
    expect(view?.parts[1].title).toContain("Length: 10 s fallback (no head)."); // a D6 record reads as before
  });

  it("names the part and its length in the progress title", () => {
    const records = [rec(3, "rendering", { part: part(2, 2, 3) })];
    const view = progressFor(
      snap(records, {
        rendering: {
          active: {
            revision: 3,
            stage: "render",
            kind: "continuation",
            progress: { render: "action", phase: "diffusion", step: 4, steps: 11, frames: 96 },
          },
          pending_revision: null,
          director_busy: false,
        },
      }),
    );
    expect(view?.title).toBe("Action · 4 s · diffusion 4/11 (part 2/3)");
  });

  it("counts a split direction's parts as one queued direction", () => {
    const records = [
      rec(3, "rendering", { part: part(3, 1, 3) }),
      rec(4, "queued", { part: part(3, 2, 3) }),
      rec(5, "queued", { part: part(3, 3, 3) }),
      rec(6, "queued"),
    ];
    expect(queuedDirections(snap(records))).toBe(2);
  });
});
