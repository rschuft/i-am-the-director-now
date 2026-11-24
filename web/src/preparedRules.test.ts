import { describe, expect, it } from "vitest";
import { preparedHeadline } from "./castRules";

describe("preparedHeadline (post-S13 C2c)", () => {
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
