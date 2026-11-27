import { describe, expect, it } from "vitest";

import type { SceneModelView } from "./api";
import { OTHER_FILES_TEXT, historyModelIds, historyModelLine, sceneModelNotice } from "./sceneModelRules";

const official: SceneModelView = {
  bundle_id: "ltx25-distilled@5ee7c0ffee00",
  model: "official",
  ingredients: true,
  wanted: true,
  reason: null,
  note: "This scene uses Ingredients, so it renders on the official LTX transformer.",
};
const released: SceneModelView = {
  bundle_id: "ltx25-distilled@0123456789ab",
  model: "default",
  ingredients: false,
  wanted: true,
  reason: "the official LTX transformer is not installed or does not verify",
  note: "Ingredients is off for this scene: the official LTX transformer is not installed or does not verify. It renders on the default model.",
};
const plain: SceneModelView = { ...released, wanted: false, reason: null, note: null };

describe("scene model (post-S13 I8)", () => {
  it("notices the official model and a released Ingredients, nothing for a default scene", () => {
    expect(sceneModelNotice(official)).toEqual({ text: official.note, released: false });
    expect(sceneModelNotice(released)).toEqual({ text: released.note, released: true });
    expect(sceneModelNotice(plain)).toBeNull();
    expect(sceneModelNotice(null)).toBeNull();
  });

  it("names the scene's model on its opening, and a segment's own files only where they differ, in plain words", () => {
    const opening = { kind: "seeded_opening", gpu_bundle_id: official.bundle_id, scene_model: official } as const;
    expect(historyModelLine(opening)).toBe("Video model: official LTX transformer (Ingredients)");
    expect(historyModelLine({ kind: "literal_anchor", gpu_bundle_id: released.bundle_id, scene_model: released })).toBe(
      "Video model: default model · Ingredients released: the official LTX transformer is not installed or does not verify",
    );
    expect(historyModelLine({ kind: "continuation", gpu_bundle_id: official.bundle_id, scene_model: official })).toBeNull();
    const own = { kind: "continuation", gpu_bundle_id: "ltx25-distilled@feedfacecafe", scene_model: plain } as const;
    expect(historyModelLine(own)).toBe(OTHER_FILES_TEXT);
    expect(historyModelLine({ kind: "seeded_opening", gpu_bundle_id: "x@1", scene_model: null })).toBeNull(); // earlier build
    // W4: the ids only in the Details disclosure.
    expect(historyModelLine(opening)).not.toContain("@");
    expect(historyModelIds(opening)).toBe("Scene: ltx25-distilled@5ee7c0ffee00");
    expect(historyModelIds(own)).toBe("Scene: ltx25-distilled@0123456789ab\nThis segment: ltx25-distilled@feedfacecafe");
    expect(historyModelIds({ kind: "continuation", gpu_bundle_id: official.bundle_id, scene_model: official })).toBeNull();
  });
});
