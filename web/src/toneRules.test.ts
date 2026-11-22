import { describe, expect, it } from "vitest";
import { TONE_DIRECT_HINT, TONE_HOLD_OFF, TONE_HOLD_ON, toneDirectHint, toneHoldNote } from "./toneRules";

describe("hold opening look texts", () => {
  it("uses the server's note, else the fallback for the state", () => {
    expect(toneHoldNote({ enabled: true, note: "server note" })).toBe("server note");
    expect(toneHoldNote({ enabled: true })).toBe(TONE_HOLD_ON);
    expect(toneHoldNote({ enabled: false })).toBe(TONE_HOLD_OFF);
    expect(toneHoldNote(null)).toBe(TONE_HOLD_OFF);
  });

  it("hints only while the hold is on", () => {
    expect(toneDirectHint({ enabled: false, direct_note: null })).toBeNull();
    expect(toneDirectHint(undefined)).toBeNull();
    expect(toneDirectHint({ enabled: true, direct_note: "typed lights are held" })).toBe("typed lights are held");
    expect(toneDirectHint({ enabled: true })).toBe(TONE_DIRECT_HINT);
  });
});
