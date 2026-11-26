import { describe, expect, it } from "vitest";
import { boundTriggers, LORA_EFFECT_NOTE, triggerHint } from "./referenceRules";

const anna = { label: "Anna", role: "subject", status: "ok", lora: { id: "anna-v1", trigger: "ohwx woman", status: "bound" } };
const ben = { label: "Ben", role: "subject", status: "ok", lora: { id: "ben-v2", trigger: "sks man", status: "bound" } };

describe("identity LoRA bindings (post-S13 I6)", () => {
  it("lists only usable subjects bound to a loaded LoRA with a trigger", () => {
    const plain = { ...ben, label: "Carla", lora: { id: "plain", trigger: null, status: "bound" } };
    const gone = { ...ben, label: "Dora", lora: { id: "gone", trigger: null, status: "unavailable" } };
    const missing = { ...anna, label: "Emil", status: "missing" };
    const unbound = { label: "Fay", role: "subject", status: "ok", lora: null };
    expect(boundTriggers([anna, plain, gone, missing, unbound, ben])).toEqual([
      { label: "Anna", trigger: "ohwx woman" },
      { label: "Ben", trigger: "sks man" },
    ]);
  });

  it("shows the direct-mode hint only when a trigger is bound, and says what LoRAs do", () => {
    expect(triggerHint([])).toBeNull();
    const hint = triggerHint([anna, ben]);
    expect(hint).toContain("Anna: “ohwx woman” · Ben: “sks man”");
    expect(hint).toContain("exactly as typed");
    expect(hint).toContain(LORA_EFFECT_NOTE);
    expect(LORA_EFFECT_NOTE).toBe(
      "An actor's LoRA is used only in the segments that actor is in (adding or removing such an actor reloads the video model once, before the next segment); binding adds the trigger to that person's description.",
    );
  });
});
