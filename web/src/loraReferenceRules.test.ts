// The Cast's texts for the reference image saved with an actor's LoRA, and LoRAs without an actor.
import { describe, expect, it } from "vitest";
import {
  canJoin,
  castPickerNote,
  loraReferenceText,
  loraUseText,
  noImageNote,
  orphanLoraText,
  photoPending,
  sceneUseText,
  trainingSetText,
} from "./castRules";

describe("an actor with a LoRA and no image (the Owner: the Cast gets confused)", () => {
  it("says what to add once, in the reference panel with its button (W6), and the LoRA line promises nothing", () => {
    expect(sceneUseText("Wren", 0, false, { id: "wren-3f9a", reference: false })).toBeNull();
    expect(loraUseText("Wren", "wren-3f9a", true, false)).toBe("LoRA wren-3f9a: loaded.");
    expect(loraReferenceText("Wren", "wren-3f9a", null, 0)).toMatch(/^This LoRA has no reference image: add one so Wren can join scenes/);
  });

  it("joins scenes with the LoRA's reference image: the normal texts apply", () => {
    const withRef = { id: "wren-3f9a", reference: true };
    expect(sceneUseText("Wren", 0, false, withRef)).toBe(sceneUseText("Wren", 1, false));
    expect(sceneUseText("Wren", 0, true, withRef)).toMatch(/^To use Wren in this scene/);
    expect(loraUseText("Wren", "wren-3f9a", true, true)).toMatch(/^LoRA wren-3f9a: loaded, so the segments Wren is in use it, and only those/);
    expect(sceneUseText("Bea", 0, false, { id: null, reference: false })).toBe("Bea can join a scene once a photo is cropped (choose its box above).");
  });

  it("names an actor with a LoRA and no image once, not also as an actor without a cropped photo (W6)", () => {
    const cast = [{ name: "Wren", ready: 0, lora_id: "wren-3f9a", can_join: false }];
    expect(castPickerNote(photoPending(cast), 0)).toBeNull();
    expect(noImageNote(cast)).not.toBeNull();
    expect(photoPending([...cast, { name: "Bea", ready: 0, lora_id: null, can_join: false }])).toBe(1);
  });

  it("the pickers offer an actor with a photo or a reference image and name those with neither", () => {
    expect(canJoin({ ready: 0, can_join: true })).toBe(true);
    expect(canJoin({ ready: 2 })).toBe(true);
    expect(canJoin({ ready: 0, can_join: false })).toBe(false);
    expect(noImageNote([{ name: "Wren", ready: 0, lora_id: "wren-3f9a", can_join: false }])).toBe(
      "Wren is not offered here: the LoRA has no image yet (add one in the Cast).",
    );
    expect(
      noImageNote([
        { name: "Wren", ready: 0, lora_id: "a", can_join: false },
        { name: "Ash", ready: 0, lora_id: "b", can_join: false },
        { name: "Cy", ready: 0, lora_id: "c", can_join: true },
        { name: "Bea", ready: 0, lora_id: null, can_join: false },
      ]),
    ).toBe("Wren and Ash are not offered here: their LoRAs have no image yet (add one in the Cast).");
    expect(noImageNote([{ name: "Cy", ready: 0, lora_id: "c", can_join: true }])).toBeNull();
  });
});

describe("the reference image and LoRAs without an actor", () => {
  it("says where the image came from and when it is used", () => {
    expect(loraReferenceText("Wren", "wren-3f9a", null, 0)).toMatch(/^This LoRA has no reference image: add one so Wren can join scenes\. Add a reference photo here/);
    expect(loraReferenceText("Wren", "wren-3f9a", { origin: "training" }, 3)).toBe(
      "Reference image of LoRA wren-3f9a, saved by its training (one of the photos it was trained on). Wren's own photos come first in scenes; this image is used when there are none.",
    );
    expect(loraReferenceText("Wren", "wren-3f9a", { origin: "chosen" }, 0)).toBe(
      "Reference image of LoRA wren-3f9a, chosen from Wren's photos. Wren joins scenes with this image.",
    );
  });

  it("says what Restore actor gives, or whose LoRA it is", () => {
    const base = { name: "Wren", restore_name: "Wren", reference: {}, sidecar: "ok", owner: null };
    expect(orphanLoraText(base)).toBe("Restore actor recreates the actor Wren, with its reference image as the photo, the LoRA bound.");
    expect(orphanLoraText({ ...base, name: null, restore_name: "Ash", reference: null, sidecar: "missing" })).toBe(
      "Restore actor recreates an actor named Ash, without a photo (add a reference image after), the LoRA bound.",
    );
    expect(orphanLoraText({ ...base, sidecar: "unreadable" })).toMatch(/could not be read\.$/);
    expect(orphanLoraText({ ...base, owner: { name: "Wren" } })).toBe("Belongs to Wren: choose it in Wren's LoRA list.");
  });

  it("says what Restore actor gives for a picture LoRA, and which LoRA comes back with it", () => {
    const base = { name: "Wren", restore_name: "Wren", reference: null, sidecar: "missing", owner: null };
    const video = { ...base, reference: {}, sidecar: "ok", kind: "video" as const };
    expect(orphanLoraText({ ...video, restores_with: "wren-0002" })).toBe(
      "Restore actor recreates the actor Wren, with its reference image as the photo, the LoRA bound, and their picture LoRA wren-0002.",
    );
    expect(orphanLoraText({ ...video, restores_with: null })).toBe("Restore actor recreates the actor Wren, with its reference image as the photo, the LoRA bound.");
    const picture = { ...base, kind: "picture" as const };
    expect(orphanLoraText({ ...picture, restores_with: null })).toBe(
      "Restore actor recreates the actor Wren, without a photo (add photos after), the picture LoRA bound.",
    );
    expect(orphanLoraText({ ...picture, restores_with: "wren-0001" })).toBe("Restore actor recreates the actor Wren with their LoRA wren-0001, this picture LoRA bound too.");
    expect(orphanLoraText({ ...picture, owner: { name: "Wren" } })).toBe(
      "Belongs to Wren. A picture LoRA is given only by training: delete this one when you no longer need it.",
    );
  });

  it("counts the training set's photos", () => {
    expect(trainingSetText({ ready: 0, needed: 8, good: 15 })).toBe("0 photos ready · 8 needed · 15+ recommended");
    expect(trainingSetText({ ready: 16, needed: 8, good: 15 })).toBe("16 photos ready · 8 needed");
  });
});
