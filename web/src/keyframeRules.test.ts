import { describe, expect, it } from "vitest";

import { editBases, editRunning, frameAt, frameChoices, historyKeyframeText, jobFinished, jobWords, keyframeCaption, placeUndone, SOURCES, timeOf } from "./keyframeRules";

describe("an undone end picture on the bar (W86, slice 3)", () => {
  const asked = { description: "she stands by the window" };
  const place = (undone: { keyframe: "file" | "source" | null; request: "unfinished" | null } | null, extra: object = {}) => ({
    keyframe: null,
    result: null,
    asked: asked as { description: string } | null,
    undone,
    ...extra,
  });

  it("says why, and offers Remake when its edit is recorded", () => {
    expect(placeUndone(place({ keyframe: "file", request: null }))).toEqual({
      text: "The end picture's file is missing or changed: remake it, or choose another.",
      remake: true,
      error: true,
    });
    expect(placeUndone(place({ keyframe: "source", request: null }))?.text).toBe(
      "The end picture was made from a picture that is gone: remake it, or choose another.",
    );
    expect(placeUndone(place({ keyframe: null, request: "unfinished" }))).toEqual({
      text: "The end picture you asked for was not finished: remake it, or choose another.",
      remake: true,
      error: false, // a note: nothing broke
    });
    expect(placeUndone(place({ keyframe: "file", request: null }, { asked: null }))).toEqual({
      text: "The end picture's file is missing or changed: choose another.",
      remake: false,
      error: true,
    });
  });

  it("says nothing when nothing is undone, or a usable picture is kept beside an unfinished request", () => {
    expect(placeUndone(null)).toBeNull();
    expect(placeUndone(place(null))).toBeNull();
    expect(placeUndone(place({ keyframe: null, request: null }))).toBeNull();
    expect(placeUndone(place({ keyframe: null, request: "unfinished" }, { keyframe: { id: "k" } }))).toBeNull();
    expect(placeUndone(place({ keyframe: null, request: "unfinished" }, { result: { id: "k" } }))).toBeNull();
  });
});

describe("the end keyframe's slot", () => {
  it("offers the four sources in one small menu", () => {
    expect(SOURCES.map((s) => s.id)).toEqual(["edit", "generate", "upload", "frame"]);
  });

  it("edits the current keyframe, the last frame or the starting image (an opening has no last frame)", () => {
    expect(editBases(false, true).map((b) => b.id)).toEqual(["keyframe", "last", "start"]);
    expect(editBases(false, false).map((b) => b.id)).toEqual(["last", "start"]);
    expect(editBases(true, false).map((b) => b.id)).toEqual(["start"]);
  });

  it("says how a keyframe was made", () => {
    expect(keyframeCaption({ source_label: "edited with the image model", made: { description: "she stands" } })).toBe(
      "edited with the image model: “she stands”",
    );
    expect(keyframeCaption({ source_label: "a frame of a segment", made: { frame: 0 } })).toBe("a frame of a segment (frame 1)");
    expect(keyframeCaption({ source_label: "uploaded", made: {} })).toBe("uploaded");
    expect(keyframeCaption(null)).toBe("");
  });
});

describe("the frame picker", () => {
  it("maps a time to a frame inside the video, and back to the frame's middle", () => {
    expect(frameAt(0, 24, 240)).toBe(0);
    expect(frameAt(1, 24, 240)).toBe(24);
    expect(frameAt(99, 24, 240)).toBe(239);
    expect(frameAt(-1, 24, 240)).toBe(0);
    expect(frameAt(Number.NaN, 24, 240)).toBe(0);
    for (const f of [0, 1, 23, 239]) expect(frameAt(timeOf(f, 24), 24, 240)).toBe(f);
  });

  it("lists the scene's segments by their place", () => {
    const segs = [
      { bundle_id: "e0001-r000001-opening", revision: 1, frames: 240, fps: 24 },
      { bundle_id: "e0001-r000002-action", revision: 2, frames: 120, fps: 24 },
    ];
    expect(frameChoices(segs).map((c) => [c.id, c.label, c.frames])).toEqual([
      ["e0001-r000001-opening", "Segment 1", 240],
      ["e0001-r000002-action", "Segment 2", 120],
    ]);
  });
});

describe("the history's keyframe", () => {
  it("names the source, and why it was not used", () => {
    expect(historyKeyframeText(null)).toBeNull();
    expect(historyKeyframeText({ source_label: "uploaded", guided: true, reason: null })).toBe("End picture (uploaded)");
    expect(historyKeyframeText({ source_label: "uploaded", guided: false, reason: "the keyframe's picture is missing" })).toBe(
      "End picture (uploaded): not used (the keyframe's picture is missing)",
    );
  });

  it("knows when a job has finished", () => {
    expect(jobFinished("done") && jobFinished("failed")).toBe(true);
    expect(jobFinished("rendering") || jobFinished(undefined)).toBe(false);
  });

  it("ends an edit for the panel once its own picture shows, whatever its last polled state (#88)", () => {
    const waiting = { id: "kfjob_b", state: "waiting" };
    expect(editRunning(waiting, null)).toBe(true); // nothing shown yet
    expect(editRunning(waiting, { made: { job: "kfjob_a" } })).toBe(true); // an earlier picture: a Redo still runs
    expect(editRunning(waiting, { made: { job: "kfjob_b" } })).toBe(false); // its own picture, through its place
    expect(editRunning({ id: "kfjob_b", state: "editing" }, { made: { job: "kfjob_b" } })).toBe(false);
    expect(editRunning({ id: "kfjob_b", state: "done" }, null)).toBe(false);
    expect(editRunning(waiting, { made: {} })).toBe(true); // a picture no edit made (an upload, a frame)
    expect(editRunning(null, { made: { job: "kfjob_b" } })).toBe(false);
  });

  it("tells an edit's picture by its job, not by a seed JavaScript rounds (#149)", () => {
    // Two 63-bit seeds 1 apart are one number in JavaScript: the earlier picture is not the Redo's.
    const earlier = { made: { job: "kfjob_a", seed: 2 ** 62 } };
    expect(2 ** 62 + 1).toBe(2 ** 62);
    expect(editRunning({ id: "kfjob_b", state: "editing" }, earlier)).toBe(true);
  });

  it("says a running job's step, and that an edit on a small card takes longer", () => {
    expect(jobWords({ state: "editing" })).toBe("The image model is editing…");
    expect(jobWords({ state: "editing", slow: false })).toBe("The image model is editing…");
    expect(jobWords({ state: "editing", slow: true })).toBe("The image model is editing (this card is small, so it takes longer)…");
    expect(jobWords({ state: "rendering", slow: true })).toBe("The video model is rendering the preview…");
    const unloading = "Unloading the video model for this picture; it loads again for the next segment…";
    expect(jobWords({ state: "unloading", swapped: true })).toBe(unloading); // said once, not also as the note
    expect(jobWords({ state: "unloading", slow: true, swapped: true })).toBe(unloading);
    expect(jobWords({ state: "editing", swapped: true })).toBe(
      "The image model is editing… The video model is unloaded for it and loads again for the next segment.",
    );
    expect(jobWords({ state: "editing", slow: true, swapped: true })).toBe(
      "The image model is editing (this card is small, so it takes longer)… The video model is unloaded for it and loads again for the next segment.",
    );
    expect(jobWords({ state: "rendering", swapped: true })).toBe("The video model is rendering the preview…");
    expect(jobWords({ state: "unknown" })).toBe("Working…");
  });
});
