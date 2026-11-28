import { describe, expect, it } from "vitest";

import { outdatedNote, promptState, restoreTitle } from "./promptRules";

const LABELS = ["Changes:", "People:", "Place:", "Prompt:"];

describe("prompt edits (W22)", () => {
  it("names an edit written for the earlier reply form plainly, keeps it and says what Restore does", () => {
    const outdated = { edited: true, outdated: true, required: LABELS };
    expect(promptState(outdated)).toBe("edit kept, not used");
    const note = outdatedNote(outdated) ?? "";
    expect(note).toMatch(/written for the earlier reply form/);
    expect(note).toMatch(/uses the new original/);
    expect(note).toMatch(/kept exactly as you saved it/);
    expect(note).toMatch(/Restore original removes it/);
    expect(note).toMatch(/Changes: People: Place: Prompt:/);
    expect(restoreTitle(outdated)).toMatch(/Remove your saved edit/);
  });

  it("says nothing more for an edit in use or the original", () => {
    expect(outdatedNote({ outdated: false, required: LABELS })).toBeNull();
    expect(promptState({ edited: true, outdated: false })).toBe("edited");
    expect(promptState({ edited: false, outdated: false })).toBe("original");
    expect(restoreTitle({ edited: false, outdated: false })).toMatch(/Undo/);
  });
});
