import { describe, expect, it } from "vitest";
import {
  aspectOf,
  boxHint,
  captionProgressText,
  captionStatusText,
  clampBox,
  drawnBox,
  moveBox,
  orientationOf,
  rebucket,
  resizeBox,
  trainingCaption,
  triggerProblem,
  upscaled,
} from "./castRules";

describe("cast boxes", () => {
  it("keeps a box inside the photo, shrinking it around its centre", () => {
    expect(clampBox({ x: -50, y: 10, w: 200, h: 100 }, 1000, 800)).toEqual({ x: 0, y: 10, w: 200, h: 100 });
    expect(clampBox({ x: 0, y: 0, w: 2000, h: 1000 }, 1000, 800)).toEqual({ x: 0, y: 250, w: 1000, h: 500 });
  });

  it("moves inside the photo", () => {
    expect(moveBox({ x: 900, y: 0, w: 100, h: 60 }, 50, -20, 1000, 800)).toEqual({ x: 900, y: 0, w: 100, h: 60 });
    expect(moveBox({ x: 10, y: 10, w: 100, h: 60 }, 5, 5, 1000, 800)).toEqual({ x: 15, y: 15, w: 100, h: 60 });
  });

  it("resizes with the bucket aspect locked and never past the photo", () => {
    const grown = resizeBox({ x: 0, y: 0, w: 768, h: 448 }, 100, "landscape", 2000, 2000);
    expect(grown.w / grown.h).toBeCloseTo(aspectOf("landscape"), 1);
    const capped = resizeBox({ x: 500, y: 0, w: 448, h: 768 }, 5000, "portrait", 1000, 1000);
    expect(capped.x + capped.w).toBeLessThanOrEqual(1000);
    expect(capped.h).toBeLessThanOrEqual(1000);
    const tiny = resizeBox({ x: 0, y: 0, w: 100, h: 58 }, -500, "landscape", 1000, 1000);
    expect(Math.min(tiny.w, tiny.h)).toBeGreaterThanOrEqual(63);
  });

  it("draws from either corner at the bucket aspect", () => {
    const box = drawnBox(500, 500, 300, 100, "portrait", 2000, 2000);
    expect(orientationOf(box)).toBe("portrait");
    expect(box.x + box.w).toBe(500);
    expect(box.w / box.h).toBeCloseTo(aspectOf("portrait"), 1);
  });

  it("switches the bucket around the same centre", () => {
    const box = rebucket({ x: 100, y: 100, w: 768, h: 448 }, "portrait", 3000, 3000);
    expect(orientationOf(box)).toBe("portrait");
    expect(Math.abs(box.x + box.w / 2 - 484)).toBeLessThanOrEqual(1);
  });

  it("flags a region under 448 px on its short side", () => {
    expect(upscaled({ x: 0, y: 0, w: 600, h: 350 })).toBe(true);
    expect(upscaled({ x: 0, y: 0, w: 768, h: 448 })).toBe(false);
  });
});

describe("cast texts", () => {
  it("prepends the trigger as the trainer will", () => {
    expect(trainingCaption("annakzq", "A woman with short hair.")).toBe("annakzq A woman with short hair.");
    expect(trainingCaption("annakzq", "  ")).toBeNull();
  });

  it("checks triggers", () => {
    expect(triggerProblem("annakzq", [])).toBeNull();
    expect(triggerProblem("Anna kzq", [])).not.toBeNull();
    expect(triggerProblem("ann", [])).not.toBeNull();
    expect(triggerProblem("benqq1", ["BENQQ1"])).toMatch(/already/);
  });

  it("says what the user has to do, and only that", () => {
    expect(boxHint(1, true, true)).toBeNull();
    expect(boxHint(2, false, true)).toMatch(/click/);
    expect(boxHint(0, false, true)).toMatch(/draw/i);
    expect(boxHint(0, false, false)).toMatch(/draw/i);
  });

  it("reports caption progress", () => {
    expect(captionProgressText({ pending: 0, batch: 0, done: 0 })).toBeNull();
    expect(captionProgressText({ pending: 2, batch: 5, done: 3 })).toBe("Drafting captions: 3 of 5 done");
    expect(captionStatusText("drafting", null)).toBe("Drafting…");
    expect(captionStatusText(null, "edited")).toBe("Edited");
  });
});
