import { describe, expect, it } from "vitest";

import type { SceneModelView } from "./api";
import { NO_OVERRIDES_TEXT, OTHER_FILES_TEXT, historyModelIds, historyModelLine, modelName } from "./sceneModelRules";

const plain: SceneModelView = {
  bundle_id: "ltx25-distilled@0123456789ab",
  video_model: "ltx-2.5",
  overrides: [],
  overrides_text: "",
  files: "files-0001",
};

describe("scene model", () => {
  it("names the scene's model on its opening, and a segment's own files only where they differ, in plain words", () => {
    const opening = { kind: "seeded_opening", gpu_bundle_id: plain.bundle_id, scene_model: plain, model_files: "files-0001" } as const;
    expect(historyModelLine(opening)).toBe(`Video model: ltx-2.5 · ${NO_OVERRIDES_TEXT}`);
    expect(historyModelLine({ kind: "literal_anchor", gpu_bundle_id: plain.bundle_id, scene_model: plain })).toBe(
      `Video model: ltx-2.5 · ${NO_OVERRIDES_TEXT}`,
    );
    expect(historyModelLine({ kind: "continuation", gpu_bundle_id: plain.bundle_id, scene_model: plain, model_files: "files-0001" })).toBeNull();
    const own = { kind: "continuation", gpu_bundle_id: "ltx25-distilled@feedfacecafe", scene_model: plain, model_files: "files-0002" } as const;
    expect(historyModelLine(own)).toBe(OTHER_FILES_TEXT);
    expect(historyModelLine({ kind: "seeded_opening", gpu_bundle_id: "x@1", scene_model: null })).toBeNull(); // no record
    // W4: the ids only in the Details disclosure.
    expect(historyModelLine(opening)).not.toContain("@");
    expect(historyModelIds(opening)).toBe("Scene: ltx25-distilled@0123456789ab");
    expect(historyModelIds(own)).toBe("Scene: ltx25-distilled@0123456789ab\nThis segment: ltx25-distilled@feedfacecafe");
    expect(historyModelIds({ kind: "continuation", gpu_bundle_id: plain.bundle_id, scene_model: plain })).toBeNull();
  });
});

// W85 (Q51): "other model files" is one thing: the base model files plus the set of LoRA files, as the server keys them
// (`model_files`, the scene's `files`). A segment's bundle id also changes with a strength, or with the actors' LoRAs
// fused for its cast: neither is another model file.
describe("other model files (W85)", () => {
  const fused = "ltx25-distilled@c0ffee000001"; // the scene's bundle with its actors' LoRAs fused (a per-cast bundle)
  it("says nothing for a segment rendered with an actor's LoRA fused when its files are the scene's", () => {
    expect(historyModelLine({ kind: "continuation", gpu_bundle_id: fused, scene_model: plain, model_files: "files-0001" })).toBeNull();
  });
  it("says nothing for a strength changed inside the scene (another bundle id, the same files)", () => {
    const stronger = { kind: "continuation", gpu_bundle_id: "ltx25-distilled@5157e9900001", scene_model: plain, model_files: "files-0001" } as const;
    expect(historyModelLine(stronger)).toBeNull();
    expect(historyModelIds(stronger)).toBe(`Scene: ${plain.bundle_id}\nThis segment: ltx25-distilled@5157e9900001`); // the ids stay in Details
  });
  it("names other files, also with the same base bundle id (a LoRA switched off)", () => {
    expect(historyModelLine({ kind: "continuation", gpu_bundle_id: plain.bundle_id, scene_model: plain, model_files: "files-0003" })).toBe(OTHER_FILES_TEXT);
  });
  it("says nothing when the scene's record or the segment's does not say which files (an earlier build's)", () => {
    expect(historyModelLine({ kind: "continuation", gpu_bundle_id: fused, scene_model: plain, model_files: null })).toBeNull();
    expect(historyModelLine({ kind: "continuation", gpu_bundle_id: fused, scene_model: { ...plain, files: null }, model_files: "files-0002" })).toBeNull();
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
    expect(modelName(withOverrides)).toBe(`ltx-2.5 · your overrides: ${listed}`);
    expect(historyModelLine({ kind: "literal_anchor", gpu_bundle_id: null, scene_model: withoutOverrides })).toBe(
      `Video model: ltx-2.5 · ${NO_OVERRIDES_TEXT}`,
    );
    // The bundle ids stay in the Details disclosure.
    expect(historyModelIds({ kind: "seeded_opening", gpu_bundle_id: plain.bundle_id, scene_model: withOverrides })).toBe(
      `Scene: ${plain.bundle_id}`,
    );
  });

  it("shows no model line for a record that does not list its files, keeps its ids in Details and never crashes (W26)", () => {
    const unlisted = { video_model: undefined, overrides: undefined, overrides_text: undefined };
    const olds: SceneModelView[] = [
      { ...plain, ...unlisted },
      { ...plain, video_model: null, overrides: null, overrides_text: null },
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
    }
  });
});
