import { describe, expect, it } from "vitest";
import { holdNote, holdPill } from "./holdRules";

// W41: the switches are gone; an earlier build's held renders still read in the history.
describe("end-frame hold history (an earlier build's renders)", () => {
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
