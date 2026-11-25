import { describe, expect, it } from "vitest";

import type { ModelComponent, ModelPicker } from "./api";
import { loadedLabel, loraDetails, pickerChoices, pickerFallback, sourceLabel, switchLabel } from "./modelRules";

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

describe("models in use (post-S13 U5)", () => {
  it("offers the first found as the no-pick choice, then every candidate", () => {
    expect(pickerChoices(picker)).toEqual([
      { value: "", label: "First found (A-vae.safetensors)" },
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
    expect(loadedLabel({ ...component, loaded: false, loaded_path: ".local\\x" })).toBe("not loaded yet (loaded now: .local\\x)");
    expect(loadedLabel({ ...component, loaded: null })).toBe("");
  });

  it("describes a LoRA's role, strength and switch", () => {
    const lora: ModelComponent = {
      ...component,
      role: "camera-angle",
      strength: 0.9,
      switch: { key: "lora-on:qwen-image-edit-2511:angles", on: true, default_on: true, set: false, applies_to: "x" },
    };
    expect(loraDetails(lora)).toBe("role camera-angle · strength 0.9");
    expect(switchLabel(lora)).toBe("on (default)");
    expect(switchLabel({ ...lora, switch: { ...lora.switch!, on: false, set: true } })).toBe("off");
    expect(switchLabel(component)).toBe("");
  });
});
