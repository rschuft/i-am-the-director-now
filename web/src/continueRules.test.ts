import { describe, expect, it } from "vitest";
import { continueBlocked, continueLabel, needsConfirmation, removedText, watchingText } from "./continueRules";

describe("continuing another scene (W83)", () => {
  it("names the scene on the button", () => {
    expect(continueLabel(3)).toBe("Continue Scene 3");
  });

  it("says why a scene cannot be continued, and nothing for one that can or for the current scene", () => {
    const gone = "The video of this scene's last segment was removed to save space, so the scene cannot be continued.";
    expect(continueBlocked({ continue: { can: false, why: gone } })).toBe(gone);
    expect(continueBlocked({ continue: { can: true, why: null } })).toBeNull();
    expect(continueBlocked({ continue: null })).toBeNull();
  });

  it("asks only when something stops or is gone", () => {
    expect(needsConfirmation({ epoch: 3, can: true, why: null, notes: [] })).toBe(false);
    expect(needsConfirmation({ epoch: 3, can: true, why: null, notes: ["The segment being made in Scene 5 stops."] })).toBe(true);
    expect(needsConfirmation({ epoch: 3, can: false, why: "no", notes: [] })).toBe(false);
  });

  it("says where new directions go while another scene is on screen", () => {
    expect(watchingText(5)).toBe(
      "New directions go to Scene 5, the scene you are directing. Continue this one to direct it instead.",
    );
    expect(watchingText(null)).toContain("Continue it to direct it again");
    expect(watchingText(0)).toContain("Continue it to direct it again");
  });

  it("counts the current scene's removed segments, or says nothing", () => {
    expect(removedText(0)).toBeNull();
    expect(removedText(undefined)).toBeNull();
    expect(removedText(1)).toBe("1 segment of this scene was removed to save space; it cannot be played.");
    expect(removedText(2)).toBe("2 segments of this scene were removed to save space; they cannot be played.");
  });

  it("never says the words of the old rule", () => {
    for (const text of [watchingText(5), watchingText(null), continueLabel(1), removedText(2) ?? ""]) {
      expect(text.toLowerCase()).not.toMatch(/view only|earlier scene/);
    }
  });
});
