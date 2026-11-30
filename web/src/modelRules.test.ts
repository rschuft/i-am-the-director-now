import { describe, expect, it } from "vitest";

import type { LoraUse, ModelComponent, ModelPicker } from "./api";
import {
  loadedLabel,
  loraDetails,
  pickerChoices,
  pickerFallback,
  sourceLabel,
  switchLabel,
  usedByLabel,
  useNotes,
  useStateLabel,
  useTitle,
} from "./modelRules";

const picker: ModelPicker = {
  key: "video_vae",
  options: [
    { name: "A-vae.safetensors", label: "A-vae.safetensors", path: ".local\\models\\overrides\\video_vae\\A-vae.safetensors" },
    { name: "b-vae.safetensors", label: "b-vae.safetensors", path: ".local\\models\\overrides\\video_vae\\b-vae.safetensors" },
  ],
  selected: null,
  in_effect: "A-vae.safetensors",
  default: "A-vae.safetensors",
  applies_to: "the next scene",
};

const component: ModelComponent = {
  id: "video_vae",
  label: "Video VAE",
  path: ".local\\models\\overrides\\video_vae\\A-vae.safetensors",
  source: "override",
  state: "in use",
  loaded: true,
  loaded_path: null,
  notes: [],
  move_to: null,
  picker,
  role: null,
  strength: null,
  switch: null,
};

describe("models in use", () => {
  it("offers the first found as the no-pick choice, then every candidate", () => {
    expect(pickerChoices(picker)).toEqual([
      { value: "", label: "Automatic: A-vae.safetensors" }, // W39
      { value: "A-vae.safetensors", label: "A-vae.safetensors" },
      { value: "b-vae.safetensors", label: "b-vae.safetensors" },
    ]);
  });

  it("says when a pick fell back to the first found or the default", () => {
    expect(pickerFallback(picker)).toBeNull();
    expect(pickerFallback({ ...picker, selected: "A-vae.safetensors" })).toBeNull();
    expect(pickerFallback({ ...picker, selected: "gone.safetensors" })).toBe(
      "Your pick gone.safetensors is not usable: A-vae.safetensors is used.",
    );
    expect(pickerFallback({ ...picker, selected: "gone.safetensors", in_effect: null })).toBe(
      "Your pick gone.safetensors is not usable: the shipped default is used.",
    );
  });

  it("labels sources and what the running process has loaded", () => {
    expect(sourceLabel("default")).toBe("default (downloaded)");
    expect(sourceLabel("override")).toBe("override");
    expect(loadedLabel(component)).toBe("loaded");
    expect(loadedLabel({ ...component, loaded: false, loaded_path: ".local\\x" })).toBe("not loaded yet"); // U1: path in Details
    expect(loadedLabel({ ...component, loaded: false })).toBe("not loaded");
    expect(loadedLabel({ ...component, loaded: null })).toBe("");
  });

  it("says what uses a model", () => {
    expect(usedByLabel({ used_by: ["the director"] })).toBe("used by the director");
    expect(usedByLabel({ used_by: ["Generate", "Fit", "keyframe edits"] })).toBe("used by Generate, Fit and keyframe edits");
    expect(usedByLabel({ used_by: [] })).toBe("");
    expect(usedByLabel({})).toBe("");
  });

  it("describes a LoRA's role, strength and switch", () => {
    const lora: ModelComponent = {
      ...component,
      role: "camera-angle",
      strength: 0.9,
      switch: { key: "lora-on:qwen-image-edit-2511:angles", on: true, default_on: true, set: false, applies_to: "x" },
    };
    expect(loraDetails(lora)).toBe("role camera-angle · strength 0.9");
    expect(switchLabel(lora)).toBe("on"); // W39: no "(default)"
    expect(switchLabel({ ...lora, switch: { ...lora.switch!, on: false, set: true } })).toBe("off");
    expect(switchLabel(component)).toBe("");
  });

  it("labels an image LoRA's switch per use: default, set, earlier switch, not available", () => {
    const fit: LoraUse = {
      use: "fit",
      label: "Fit",
      key: "lora-use:flux2-klein-4b:t2gloss:fit",
      on: false,
      default_on: false,
      default_why: "Fit keeps the photo's look, so a LoRA that changes the look is off for Fit",
      set: false,
      carried: false,
      available: true,
      reason: null,
      in_use: false,
      note: null,
      applies_to: "the next starting image (Fit)",
    };
    expect(useStateLabel(fit)).toBe("off"); // W39: no "(default)"
    expect(useStateLabel({ ...fit, on: true, set: true })).toBe("on");
    expect(useStateLabel({ ...fit, on: true, carried: true })).toBe("on (earlier switch)");
    const stills: LoraUse = { ...fit, use: "stills", label: "Keyframe edits", available: false, reason: "klein only" };
    expect(useStateLabel(stills)).toBe("n/a");
    expect(useTitle(stills)).toBe("Keyframe edits: not available: klein only");
    expect(useTitle(fit)).toBe(
      "Fit: default off: Fit keeps the photo's look, so a LoRA that changes the look is off for Fit. " +
        "A change applies at the next starting image (Fit).",
    );
    const generate: LoraUse = { ...fit, use: "generate", label: "Generate", on: true, note: "on, but Generate uses klein-2" };
    expect(useNotes([fit, stills, generate, { ...generate, in_use: true }])).toEqual([
      "Keyframe edits: not available: klein only",
      "Generate: on, but Generate uses klein-2",
    ]);
  });
});
