// Post-S13 P1: the Cast's texts for an actor with a LoRA and no cropped photo, and the portrait made by the LoRA.
import { describe, expect, it } from "vitest";
import {
  loraUseText,
  PORTRAIT_NOT_TRAINED,
  portraitlessNote,
  portraitPhotoText,
  portraitProgressText,
  portraitState,
  sceneUseText,
  trainingSetText,
} from "./castRules";

const WREN = { actor_id: "actor_000000000000000a", lora_id: "wren-v1", lora_loaded: true };
const IDLE = { available: true, running: null };
const FREE = { training: false, sheet: false };

describe("an actor with a LoRA and no cropped photo (the Owner: the Cast gets confused)", () => {
  it("says how to get a portrait, and the LoRA line promises no scene before it", () => {
    const next = sceneUseText("Wren", 0, false, { id: "wren-v1", loaded: true, making: false });
    expect(next).toMatch(/Wren has a LoRA but no cropped photo yet.*press Make portrait/);
    const lora = loraUseText("Wren", "wren-v1", true, 0);
    expect(lora).toBe("LoRA wren-v1: loaded; the scenes Wren joins will use it, once Wren has a cropped photo.");
    expect(lora).not.toMatch(/every scene/);
  });

  it("says a portrait is being made while it is", () => {
    expect(sceneUseText("Wren", 0, true, { id: "wren-v1", loaded: true, making: true })).toMatch(
      /^A portrait of Wren is being made with their LoRA/,
    );
  });

  it("says why no portrait can be made when the LoRA is not loaded", () => {
    expect(sceneUseText("Wren", 0, false, { id: "wren-v1", loaded: false, making: false })).toMatch(
      /once a photo is cropped.*not loaded in this launch, so no portrait/,
    );
  });

  it("gives the normal texts once a photo is cropped (and without a LoRA)", () => {
    const lora = { id: "wren-v1", loaded: true, making: false };
    expect(sceneUseText("Wren", 1, false, lora)).toBe(sceneUseText("Wren", 1, false));
    expect(sceneUseText("Wren", 1, true, lora)).toMatch(/^To use Wren in this scene/);
    expect(loraUseText("Wren", "wren-v1", true, 1)).toMatch(/^LoRA wren-v1: loaded, so every scene Wren joins uses it/);
    expect(sceneUseText("Bea", 0, false, { id: null, loaded: null, making: false })).toBe(
      "Bea can join a scene once a photo is cropped (choose its box above).",
    );
  });

  it("the scene pickers say which actors are not offered and how to fix it", () => {
    expect(portraitlessNote([{ name: "Wren", ready: 0, lora_id: "wren-v1" }])).toBe(
      "Wren has a LoRA but no cropped photo yet, so is not offered here: open Cast and press Make portrait to render one with the LoRA.",
    );
    expect(
      portraitlessNote([
        { name: "Wren", ready: 0, lora_id: "wren-v1" },
        { name: "Ash", ready: 0, lora_id: "ash-v1" },
        { name: "Bea", ready: 0, lora_id: null },
        { name: "Cy", ready: 2, lora_id: "cy-v1" },
      ]),
    ).toMatch(/^Wren and Ash have a LoRA but no cropped photo yet, so are not offered here/);
    expect(portraitlessNote([{ name: "Cy", ready: 2, lora_id: "cy-v1" }, { name: "Bea", ready: 0, lora_id: null }])).toBeNull();
  });
});

describe("Make portrait", () => {
  it("is offered for a loaded LoRA when no other GPU job runs", () => {
    expect(portraitState(IDLE, WREN, FREE)).toEqual({ enabled: true, reason: null });
    expect(portraitState(IDLE, { ...WREN, lora_id: null }, FREE)).toEqual({ enabled: false, reason: null });
    expect(portraitState(IDLE, { ...WREN, lora_loaded: false }, FREE).reason).toMatch(/not loaded in this launch/);
    expect(portraitState(null, WREN, FREE).reason).toMatch(/not available/);
    expect(portraitState({ available: true, running: { actor_id: WREN.actor_id } }, WREN, FREE)).toEqual({ enabled: false, reason: null });
    expect(portraitState({ available: true, running: { actor_id: "actor_x" } }, WREN, FREE).reason).toMatch(/one is made at a time/);
    expect(portraitState(IDLE, WREN, { training: true, sheet: false }).reason).toMatch(/LoRA is training/);
    expect(portraitState(IDLE, WREN, { training: false, sheet: true }).reason).toMatch(/reference sheet/);
  });

  it("shows its progress and marks the photo it made", () => {
    const job = { state: "rendering", label: "Rendering the portrait", phase: "diffusion", step: 3, steps: 8 };
    expect(portraitProgressText(job)).toBe("Rendering the portrait · step 3 of 8");
    expect(portraitProgressText({ ...job, phase: "decode", step: null, steps: null })).toBe("Rendering the portrait");
    expect(portraitProgressText({ ...job, state: "choosing", label: "Choosing a frame" })).toBe("Choosing a frame");
    expect(portraitPhotoText({ lora_id: "wren-v1" })).toBe("Portrait made by LoRA wren-v1");
    expect(portraitPhotoText(null)).toBeNull();
  });
});

describe("a portrait is never trained on (post-S13 P1b)", () => {
  it("the training set line says how many portraits are left out, and the tile says why", () => {
    expect(trainingSetText({ ready: 9, needed: 8, good: 15 })).toBe("9 photos ready · 8 needed · 15+ recommended");
    expect(trainingSetText({ ready: 0, needed: 8, good: 15, portraits: 1 })).toBe("0 photos ready · 8 needed · 15+ recommended · 1 portrait not counted");
    expect(trainingSetText({ ready: 16, needed: 8, good: 15, portraits: 2 })).toBe("16 photos ready · 8 needed · 2 portraits not counted");
    expect(PORTRAIT_NOT_TRAINED).toBe("Not used for training (made by the LoRA)");
  });
});
