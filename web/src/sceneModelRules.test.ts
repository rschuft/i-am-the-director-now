import { describe, expect, it } from "vitest";

import type { SceneModelView } from "./api";
import {
  NO_OVERRIDES_TEXT,
  OTHER_FILES_TEXT,
  historyModelIds,
  historyModelLine,
  modelName,
  sceneModelNotice,
} from "./sceneModelRules";

const official: SceneModelView = {
  bundle_id: "ltx25-distilled@5ee7c0ffee00",
  model: "official",
  ingredients: true,
  wanted: true,
  reason: null,
  note: "This scene uses Ingredients, so it renders on the official LTX transformer.",
  video_model: "ltx-2.5",
  overrides: [],
  overrides_text: "",
};
const released: SceneModelView = {
  bundle_id: "ltx25-distilled@0123456789ab",
  model: "default",
  ingredients: false,
  wanted: true,
  reason: "the official LTX transformer is not installed or does not verify",
  note: "Ingredients is off for this scene: the official LTX transformer is not installed or does not verify. It renders on the default model (ltx-2.5, no overrides).",
  video_model: "ltx-2.5",
  overrides: [],
  overrides_text: "",
};
const plain: SceneModelView = { ...released, wanted: false, reason: null, note: null };

describe("scene model", () => {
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
      `Video model: ltx-2.5 · ${NO_OVERRIDES_TEXT} · Ingredients released: the official LTX transformer is not installed or does not verify`,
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

// W25: what the bundle was made of when the scene started, as the server recorded it (Settings > Models' names).
const parts = [
  { kind: "text_encoder", name: "my-te.safetensors", label: "Text encoder" },
  { kind: "lora:video", name: "sunbeam-2-base", label: "Video LoRA" },
];
const listed = "text encoder my-te.safetensors, video LoRA sunbeam-2-base";
const withOverrides: SceneModelView = { ...plain, video_model: "ltx-2.5", overrides: parts, overrides_text: listed };
const withoutOverrides: SceneModelView = { ...plain, video_model: "ltx-2.5", overrides: [], overrides_text: "" };

describe("what a scene rendered on (W25)", () => {
  it("names the video model and the overrides the scene's bundle included, never 'default'", () => {
    const line = historyModelLine({ kind: "seeded_opening", gpu_bundle_id: plain.bundle_id, scene_model: withOverrides });
    expect(line).toBe("Video model: ltx-2.5 · your overrides: text encoder my-te.safetensors, video LoRA sunbeam-2-base");
    expect(line).not.toMatch(/default/i);
    expect(historyModelLine({ kind: "literal_anchor", gpu_bundle_id: null, scene_model: withoutOverrides })).toBe(
      `Video model: ltx-2.5 · ${NO_OVERRIDES_TEXT}`,
    );
    // The bundle ids stay in the Details disclosure.
    expect(historyModelIds({ kind: "seeded_opening", gpu_bundle_id: plain.bundle_id, scene_model: withOverrides })).toBe(
      `Scene: ${plain.bundle_id}`,
    );
  });

  it("keeps an Ingredients scene's words and adds the overrides its bundle kept", () => {
    const kept = { ...official, video_model: "ltx-2.5", overrides: parts, overrides_text: listed };
    expect(modelName(kept)).toBe(`official LTX transformer (Ingredients) · your overrides kept: ${listed}`);
    expect(modelName({ ...official, video_model: "ltx-2.5", overrides: [], overrides_text: "" })).toBe(
      "official LTX transformer (Ingredients)",
    );
    expect(modelName({ ...official, overrides: undefined, overrides_text: undefined })).toBeNull(); // an earlier build's record
  });

  it("shows no model line for a scene of an earlier build, keeps its ids in Details and never crashes (W26)", () => {
    const unlisted = { video_model: undefined, overrides: undefined, overrides_text: undefined };
    const olds: SceneModelView[] = [
      { ...plain, ...unlisted },
      { ...plain, video_model: null, overrides: null, overrides_text: null },
      { ...released, ...unlisted, note: "Ingredients is off for this scene: the official LTX transformer is not installed or does not verify." },
      { ...official, ...unlisted },
    ];
    for (const old of olds) {
      expect(modelName(old)).toBeNull();
      const opening = { kind: "seeded_opening", gpu_bundle_id: old.bundle_id, scene_model: old } as const;
      expect(historyModelLine(opening)).toBeNull();
      expect(historyModelIds(opening)).toBe(`Scene: ${old.bundle_id}`);
      const own = { kind: "continuation", gpu_bundle_id: "ltx25-distilled@feedfacecafe", scene_model: old } as const;
      expect(historyModelLine(own)).toBeNull();
      expect(historyModelIds(own)).toBe(`Scene: ${old.bundle_id}\nThis segment: ltx25-distilled@feedfacecafe`);
      expect(historyModelIds({ kind: "continuation", gpu_bundle_id: old.bundle_id, scene_model: old })).toBeNull();
      const notice = sceneModelNotice(old)?.text ?? "";
      expect(notice).not.toMatch(/default|overrides|its record/i);
    }
  });

  it("names the files in a released scene's line too", () => {
    const why = { ...withOverrides, wanted: true, reason: released.reason };
    expect(historyModelLine({ kind: "seeded_opening", gpu_bundle_id: plain.bundle_id, scene_model: why })).toBe(
      `Video model: ltx-2.5 · your overrides: ${listed} · Ingredients released: ${released.reason}`,
    );
  });
});
