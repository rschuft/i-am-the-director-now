import { describe, expect, it } from "vitest";
import type { StrengthControl } from "./apiModels";
import { formatStrength, parseStrength, resetTitle, strengthChanged, strengthLine } from "./strengthRules";

const control = (over: Partial<StrengthControl> = {}): StrengthControl => ({
  key: "lora-strength:ltx-2.5:look",
  value: 0.8,
  app: null,
  file: 0.8,
  default: 1,
  source: "file",
  source_label: "from the LoRA's file",
  min: -2,
  max: 2,
  step: 0.05,
  applies_to: "the next segment",
  note: "Changing it reloads the video model at the next segment, so that segment starts later.",
  ...over,
});

describe("a LoRA's strength control", () => {
  it("shows the value with two decimals and where it comes from", () => {
    expect(formatStrength(0.8)).toBe("0.80");
    expect(formatStrength(-1.25)).toBe("-1.25");
    expect(strengthLine(control())).toBe("Strength 0.80 · from the LoRA's file");
    expect(strengthLine(control({ value: 1.35, app: 1.35, source: "app", source_label: "set here" }))).toBe(
      "Strength 1.35 · set here",
    );
    expect(strengthLine(control({ value: 1, file: null, source: "default", source_label: "default" }))).toBe(
      "Strength 1.00 · default",
    );
  });

  it("says what Reset brings back: the file's value, else the default", () => {
    expect(resetTitle(control({ app: 1.5, source: "app" }))).toBe("Back to the LoRA's file: 0.80");
    expect(resetTitle(control({ app: 1.5, file: null, source: "app" }))).toBe("Back to the default: 1.00");
  });

  it("reads a typed value as a number clamped into the range", () => {
    expect(parseStrength("1.2", control())).toEqual({ value: 1.2, clamped: false });
    expect(parseStrength(" 0,75 ", control())).toEqual({ value: 0.75, clamped: false });
    expect(parseStrength("5", control())).toEqual({ value: 2, clamped: true });
    expect(parseStrength("-9", control())).toEqual({ value: -2, clamped: true });
    for (const bad of ["", "abc", "NaN", "Infinity"]) {
      expect(parseStrength(bad, control())).toEqual({ error: "Type a number from -2 to 2." });
    }
  });

  it("sends nothing when the value did not change", () => {
    expect(strengthChanged(control(), 0.8)).toBe(false);
    expect(strengthChanged(control(), 0.85)).toBe(true);
  });
});
