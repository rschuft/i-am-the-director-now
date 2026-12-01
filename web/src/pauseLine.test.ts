import { describe, expect, it } from "vitest";
import { NOT_ACCEPTED, NOT_DONE } from "./apiCore";
import { plainError, TRY_AGAIN, withoutTryAgain } from "./errorWords";
import { outOfMemoryHelp } from "./crashRules";
import { greyedOut, makeRoom } from "./PauseLine";

const LINE = { top: 840, bottom: 900 };

describe("the pause line at the bottom of the window", () => {
  it("moves nothing when it covers nothing that is needed", () => {
    expect(makeRoom(LINE, [], null)).toBe(0);
    expect(makeRoom(LINE, [{ top: 700, bottom: 840 }, { top: 950, bottom: 990 }], null)).toBe(0);
    expect(makeRoom(LINE, [{ top: 880, bottom: 930 }], null)).toBe(0); // it was cut off before
  });

  it("moves the page by just what it covers, with a small gap", () => {
    expect(makeRoom(LINE, [{ top: 830, bottom: 860 }], null)).toBe(28);
    expect(makeRoom(LINE, [{ top: 830, bottom: 860 }, { top: 866, bottom: 900 }], null)).toBe(68);
  });

  it("takes none of them out of the window for another, but what the user is in comes first", () => {
    const covered = { top: 866, bottom: 900 };
    expect(makeRoom(LINE, [covered, { top: 30, bottom: 60 }], null)).toBe(30);
    for (const top of [-0.1, 0.4]) expect(makeRoom(LINE, [covered, { top, bottom: 60 }], null)).toBe(0);
    expect(makeRoom(LINE, [covered], { top: -300, bottom: -260 })).toBe(68); // it is not in the window
    expect(makeRoom(LINE, [{ top: 0, bottom: 30 }], covered)).toBe(68);
  });
});

describe("a button the app would refuse during a pause", () => {
  it("is greyed out with the reason, and stays in the keyboard's order", () => {
    expect(greyedOut(null)).toEqual({});
    expect(greyedOut("The starting image is made.")).toEqual({
      "aria-disabled": true,
      title: "The starting image is made. Wait for it to finish first.",
    });
  });
});

describe("a failure's words while rendering is paused", () => {
  it("do not say to try again, and keep what else can be done", () => {
    const cases: [string, string][] = [
      [`It could not be made. ${TRY_AGAIN}`, "It could not be made."],
      ["it could not be made; try again, and restart the app if it fails again", "it could not be made"],
      [plainError("the image model could not make the picture; try again, and restart the app if it fails again") ?? "", "The image model could not make the picture."],
      ["The graphics card is full. Close other programs that use the card, then try again.", "The graphics card is full. Close other programs that use the card."],
      ["The director could not write the preview's prompt. Try again, or turn the director off.", "The director could not write the preview's prompt."],
      ["it was not made in time; try again", "it was not made in time"],
      ["The disk is full.", "The disk is full."],
      [NOT_DONE, "The app could not do that."],
      [NOT_ACCEPTED, "The app did not accept that. Reload the page."],
      ["", ""],
    ];
    for (const [said, left] of cases) expect(withoutTryAgain(said)).toBe(left);
    const help = withoutTryAgain(outOfMemoryHelp("segment"));
    expect(help).toContain("Close other programs that use the GPU. A lower Longest segment");
    expect(help).not.toMatch(/try again/i);
  });
});
