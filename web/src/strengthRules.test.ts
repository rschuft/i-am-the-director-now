import { describe, expect, it } from "vitest";
import type { StrengthControl } from "./apiModels";
import { formatStrength, parseStrength, resetTitle, strengthChanged, strengthProblem } from "./strengthRules";

const control = (over: Partial<StrengthControl> = {}): StrengthControl => ({
  key: "lora-strength:ltx-2.5:look",
  value: 0.8,
  app: null,
  file: 0.8,
  default: 1,
  source: "file",
  source_label: "from the LoRA's file",
  min: -10,
  max: 10,
  decimals: 3,
  applies_to: "the next segment",
  note: "Changing it reloads the video model at the next segment, so that segment starts later.",
  ...over,
});

const PROBLEM = "Type a number from -10 to 10, with up to 3 decimals.";

describe("a LoRA's strength control", () => {
  it("shows two decimals, and three only when the value has a third", () => {
    expect(formatStrength(1)).toBe("1.00");
    expect(formatStrength(0.8)).toBe("0.80");
    expect(formatStrength(-1.25)).toBe("-1.25");
    expect(formatStrength(0.097)).toBe("0.097");
    expect(formatStrength(-0.097)).toBe("-0.097");
    expect(formatStrength(10)).toBe("10.00");
    expect(formatStrength(-10)).toBe("-10.00");
    expect(formatStrength(7.125)).toBe("7.125");
    expect(formatStrength(0.1 + 0.2)).toBe("0.30"); // float noise beyond 3 decimals is not a third decimal
    expect(formatStrength(-0)).toBe("0.00");
  });

  it("says what Reset brings back: the file's value, else the default", () => {
    expect(resetTitle(control({ app: 1.5, source: "app" }))).toBe("Back to the LoRA's file: 0.80");
    expect(resetTitle(control({ app: 1.5, file: null, source: "app" }))).toBe("Back to the default: 1.00");
    expect(resetTitle(control({ app: 1.5, file: 0.097, source: "app" }))).toBe("Back to the LoRA's file: 0.097");
  });

  it("reads a typed number from -10 to 10 with up to 3 decimals, exactly as typed", () => {
    expect(parseStrength("1.2", control())).toEqual({ value: 1.2 });
    expect(parseStrength(" 0,75 ", control())).toEqual({ value: 0.75 });
    expect(parseStrength("0.097", control())).toEqual({ value: 0.097 });
    expect(parseStrength(".097", control())).toEqual({ value: 0.097 });
    expect(parseStrength("-10", control())).toEqual({ value: -10 });
    expect(parseStrength("10", control())).toEqual({ value: 10 });
    expect(parseStrength("10.000", control())).toEqual({ value: 10 });
    expect(parseStrength("+3", control())).toEqual({ value: 3 });
    expect(parseStrength("-0", control())).toEqual({ value: 0 });
    expect(parseStrength("7.", control())).toEqual({ value: 7 });
  });

  it("refuses anything else with a short message, never clamping or rounding it", () => {
    expect(strengthProblem(control())).toBe(PROBLEM);
    for (const bad of ["", " ", "abc", "NaN", "Infinity", "1e1", "0x1", "1.2.3", "--1", "1,5,0", "10.5", "-10.001",
      "11", "0.0975", "2 3"]) {
      expect(parseStrength(bad, control())).toEqual({ error: PROBLEM });
    }
  });

  it("sends nothing when the value did not change", () => {
    expect(strengthChanged(control(), 0.8)).toBe(false);
    expect(strengthChanged(control(), 0.85)).toBe(true);
  });
});
