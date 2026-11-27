import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { StrengthControl } from "./api";
import { StrengthInput } from "./StrengthControl";

// W12: the strength control rendered in memory (static markup): a slider and a number box over -2..2 in steps of
// 0.05, the source of the value, the reload note, and "Reset" only while the app's own value is set.

const fromFile: StrengthControl = {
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
};

const render = (control: StrengthControl) =>
  renderToStaticMarkup(<StrengthInput control={control} testId="s" busy={false} onSet={() => undefined} />);

describe("the strength control", () => {
  it("offers a slider and a number box over the range, with the source and the reload note", () => {
    const html = render(fromFile);
    expect(html).toContain('type="range"');
    expect(html).toContain('min="-2"');
    expect(html).toContain('max="2"');
    expect(html).toContain('step="0.05"');
    expect(html).toContain('type="number"');
    expect(html).toContain('value="0.80"');
    expect(html).toContain("Strength 0.80 · from the LoRA&#x27;s file");
    expect(html).toContain("reloads the video model at the next segment, so that segment starts later");
    expect(html).not.toContain("Reset");
  });

  it("shows Reset while the app's value is set", () => {
    const html = render({ ...fromFile, value: 1.35, app: 1.35, source: "app", source_label: "set here" });
    expect(html).toContain("Strength 1.35 · set here");
    expect(html).toContain('data-testid="s-reset"');
    expect(html).toContain("Back to the LoRA&#x27;s file: 0.80");
  });
});
