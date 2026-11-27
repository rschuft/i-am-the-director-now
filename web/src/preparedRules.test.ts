import { describe, expect, it } from "vitest";
import { leftOutText, maskCaption, preparedHeadline } from "./castRules";

describe("preparedHeadline", () => {
  const img = { photo_id: "p", url: "/u", background: "neutral grey" };
  it("names the background the photos were trained on, and the time it took", () => {
    expect(preparedHeadline({ used: "grey", reason: null, s: 6.4, images: [img, img] }, "now")).toBe(
      "Training on 2 photos on a plain grey studio background · prepared in 6 s",
    );
    expect(preparedHeadline({ used: "varied", reason: null, s: null, images: [img] }, "result")).toBe(
      "Trained on 1 photo on varied plain backgrounds",
    );
  });
  it("says why the backgrounds were kept", () => {
    expect(preparedHeadline({ used: "keep", reason: "the model is not installed", s: null, images: [] }, "last")).toBe(
      "The photos' backgrounds were kept: the model is not installed",
    );
    expect(preparedHeadline({ used: "keep", reason: null, s: null, images: [] }, "result")).toBe("The photos' backgrounds were kept");
  });
});

describe("the mask setting", () => {
  const m = (fraction: number, guarded = false) => ({ photo_id: "p", url: "/u", background: null, mask: { fraction, person_tokens: 1, loss_tokens: 1, tokens: 336, guarded } });
  it("says the LoRA learns the person only, and how many crops trained unmasked", () => {
    expect(preparedHeadline({ mode: "mask", used: "mask", reason: null, s: 5.6, images: [m(0.4), m(0.3)] }, "now")).toBe(
      "Training on 2 photos, learning the person only · prepared in 6 s",
    );
    expect(preparedHeadline({ mode: "mask", used: "mask", reason: null, s: null, images: [m(0.4), m(0.03, true)] }, "result")).toBe(
      "Trained on 2 photos, learning the person only (1 unmasked: too little of the person found)",
    );
  });
  it("says why a masked training trained unmasked", () => {
    expect(preparedHeadline({ mode: "mask", used: "keep", reason: "the model is not installed", s: null, images: [] }, "last")).toBe(
      "Trained unmasked: the model is not installed",
    );
    expect(preparedHeadline({ mode: "mask", used: "keep", reason: null, s: null, images: [] }, "now")).toBe("Training unmasked");
  });
  it("captions each masked image with the person's share", () => {
    expect(maskCaption({ fraction: 0.4123, guarded: false })).toBe("person 41% · rest ignored");
    expect(maskCaption({ fraction: 0.031, guarded: true })).toBe("unmasked: person 3% (under 5%)");
    expect(maskCaption(null)).toBeNull();
  });
});

describe("Face and hair only", () => {
  const f = (fraction: number) => ({ photo_id: "p", url: "/u", background: null, mask: { fraction, person_tokens: 90, loss_tokens: 30, tokens: 336, guarded: false } });
  it("says the LoRA learns the face and hair only", () => {
    expect(preparedHeadline({ mode: "face", used: "face", reason: null, s: 5.6, images: [f(0.09), f(0.1)] }, "now")).toBe(
      "Training on 2 photos, learning the face and hair only · prepared in 6 s",
    );
    expect(preparedHeadline({ mode: "face", used: "face", reason: null, s: null, images: [f(0.09)] }, "result")).toBe(
      "Trained on 1 photo, learning the face and hair only",
    );
  });
  it("never says a face training trained unmasked: nothing was trained", () => {
    expect(preparedHeadline({ mode: "face", used: "keep", reason: "the background step failed: exit 1", s: null, images: [] }, "last")).toBe(
      "Nothing trained: the face and hair could not be found (the background step failed: exit 1)",
    );
  });
  it("captions each image with the face and hair's share, and passes the left-out note on", () => {
    expect(maskCaption({ fraction: 0.0921, guarded: false }, "face")).toBe("face and hair 9% · rest ignored");
    expect(leftOutText({ note: "2 photos left out: the face is too small or not found" })).toBe(
      "2 photos left out: the face is too small or not found",
    );
    expect(leftOutText({ note: null })).toBeNull();
    expect(leftOutText(undefined)).toBeNull();
  });
});
