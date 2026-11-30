import { describe, expect, it } from "vitest";
import { nextFocus, testId } from "./focusAfter";

const TRY_AGAIN = testId("beat-retry");
const MAKE = testId("beat-make");

describe("the focus after an action whose control went away (W53)", () => {
  it("waits while the action runs, then moves to the first of its next controls that is back", () => {
    expect(TRY_AGAIN).toBe('[data-testid="beat-retry"]');
    // The picture is being made: Try again is gone, the focus waits on the card.
    expect(nextFocus("held", [{ selector: TRY_AGAIN, ready: false }, { selector: MAKE, ready: false }])).toBe("wait");
    // It is made: Try again is back.
    expect(nextFocus("held", [{ selector: TRY_AGAIN, ready: true }, { selector: MAKE, ready: false }])).toBe(TRY_AGAIN);
    // It failed: the card offers "Try again" as its make button instead.
    expect(nextFocus("held", [{ selector: TRY_AGAIN, ready: false }, { selector: MAKE, ready: true }])).toBe(MAKE);
    // The focus fell to the page meanwhile (a re-render took the card's focus): still moved there.
    expect(nextFocus("lost", [{ selector: TRY_AGAIN, ready: true }])).toBe(TRY_AGAIN);
  });

  it("never takes the focus back from where the user moved it", () => {
    expect(nextFocus("moved", [{ selector: TRY_AGAIN, ready: true }])).toBe("drop");
    expect(nextFocus("moved", [])).toBe("drop");
  });

  it("keeps the order it was given: the same arrow first, the other one at the end of the history", () => {
    const earlier = testId("beat-history-earlier");
    const later = testId("beat-history-later");
    expect(nextFocus("held", [{ selector: earlier, ready: true }, { selector: later, ready: true }])).toBe(earlier);
    expect(nextFocus("held", [{ selector: earlier, ready: false }, { selector: later, ready: true }])).toBe(later);
  });
});
