import { describe, expect, it } from "vitest";
import { directionHoldDefault, holdNote, holdPill, holdUnavailableHint } from "./holdRules";

describe("end-frame hold switches", () => {
  it("defaults the direction toggle to the scene's switch", () => {
    expect(directionHoldDefault({ enabled: true })).toBe(true);
    expect(directionHoldDefault({ enabled: false })).toBe(false);
    expect(directionHoldDefault(null)).toBe(false);
    expect(directionHoldDefault(undefined)).toBe(false);
  });

  it("warns only when a held direction cannot be held", () => {
    const missing = { enabled: true, available: false, model_note: "No image model that can preserve styling is installed." };
    expect(holdUnavailableHint(missing, true)).toBe(
      "Preserve styling is on, but No image model that can preserve styling is installed. The direction renders without it.",
    );
    expect(holdUnavailableHint(missing, false)).toBeNull();
    expect(holdUnavailableHint({ enabled: true, available: true }, true)).toBeNull();
    expect(holdUnavailableHint(null, true)).toBeNull();
  });
});

describe("end-frame hold history", () => {
  it("shows nothing for a direction that did not ask to be held", () => {
    expect(holdPill({ requested: false, held: false, reason_text: "Styling not preserved: Preserve styling was off for this direction." })).toBeNull();
    expect(holdNote({ requested: false, held: false })).toBeNull();
    expect(holdPill(null)).toBeNull();
  });

  it("names the end state of a held render", () => {
    const held = { requested: true, held: true, end_state: "she smiles at the camera" };
    expect(holdPill(held)).toEqual({ text: "styling preserved", held: true });
    expect(holdNote(held)).toBe("Styling preserved toward: “she smiles at the camera”");
  });

  it("gives the reason a requested hold was released", () => {
    const released = { requested: true, held: false, reason_text: "Styling not preserved: making the end picture failed.", detail: "exit 1" };
    expect(holdPill(released)).toEqual({ text: "not preserved", held: false });
    expect(holdNote(released)).toBe("Styling not preserved: making the end picture failed. (exit 1)");
  });
});
