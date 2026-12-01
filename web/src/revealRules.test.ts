import { describe, expect, it } from "vitest";
import { atButton, revealBy } from "./revealRules";

const VIEW = { top: 0, bottom: 900 };

describe("a message below the button the user pressed", () => {
  it("moves nothing while all of the message is in the window", () => {
    expect(revealBy({ top: 0, bottom: 40 }, VIEW)).toBe(0);
    expect(revealBy({ top: 400, bottom: 440 }, VIEW)).toBe(0);
    expect(revealBy({ top: 860, bottom: 900 }, VIEW)).toBe(0);
  });

  it("moves by just what is cut off, in whole px, at either edge", () => {
    expect(revealBy({ top: 890, bottom: 930 }, VIEW)).toBe(30);
    expect(revealBy({ top: 906.5, bottom: 946.25 }, VIEW)).toBe(47);
    expect(revealBy({ top: -10.5, bottom: 30 }, VIEW)).toBe(-11);
    expect(revealBy({ top: 70, bottom: 110 }, { top: 80, bottom: 900 })).toBe(-10);
  });

  it("keeps the first line of a message taller than the window", () => {
    expect(revealBy({ top: 100, bottom: 1400 }, VIEW)).toBe(100);
  });

  it("counts a button in the window or a line past its edge, and none further away", () => {
    expect(atButton({ top: 400, bottom: 430 }, VIEW)).toBe(true);
    expect(atButton({ top: -20, bottom: 10 }, VIEW)).toBe(true);
    expect(atButton({ top: 910, bottom: 940 }, VIEW)).toBe(true);
    expect(atButton({ top: -90, bottom: -60 }, VIEW)).toBe(false);
    expect(atButton({ top: 960, bottom: 990 }, VIEW)).toBe(false);
    expect(atButton({ top: 0, bottom: 30 }, { top: 80, bottom: 900 })).toBe(false);
  });
});
