import { describe, expect, it } from "vitest";
import { around, nextFocus, testId } from "./focusAfter";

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

describe("the focus after the History's Delete dialog closes (W54)", () => {
  const own = '[data-revision="7"] [data-testid="history-delete"]';
  const older = '[data-revision="6"] [data-testid="history-delete"]';
  const heading = ":scope > summary";

  it("goes back to the entry's Delete button when nothing was deleted", () => {
    expect(nextFocus("held", [{ selector: own, ready: true }])).toBe(own);
  });

  it("after a delete, waits until the entry has left the list, then takes the nearest entry still listed", () => {
    // Read again yet? Not until the deleted entry is gone: its neighbours may be going with it.
    expect(nextFocus("held", [{ selector: older, ready: true }, { selector: heading, ready: true }], true)).toBe("wait");
    expect(nextFocus("held", [{ selector: older, ready: true }, { selector: heading, ready: true }])).toBe(older);
    // The whole scene went: the History's heading.
    expect(nextFocus("held", [{ selector: older, ready: false }, { selector: heading, ready: true }])).toBe(heading);
    // The user moved on meanwhile: nothing is moved.
    expect(nextFocus("moved", [{ selector: older, ready: true }], true)).toBe("drop");
  });

  it("orders the neighbours nearest first, the ones after the entry (older, below it) before the ones above", () => {
    expect(around(["9", "8", "7", "6", "5"], 2)).toEqual(["6", "5", "8", "9"]);
    expect(around(["7"], 0)).toEqual([]);
    expect(around(["9", "8"], -1)).toEqual(["9", "8"]);
  });
});
