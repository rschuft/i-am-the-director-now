import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { StrengthControl } from "./api";
import { StrengthInput } from "./StrengthControl";

// W12b: the strength control rendered in memory (static markup): one number field (no slider), the source of the
// value, the reload note, and "Reset" only while the app's own value is set.

const fromFile: StrengthControl = {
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
};

const render = (control: StrengthControl) =>
  renderToStaticMarkup(<StrengthInput control={control} testId="s" busy={false} onSet={() => undefined} />);

describe("the strength control", () => {
  it("is one number field with the source and the reload note, and no slider", () => {
    const html = render(fromFile);
    expect(html).not.toContain('type="range"');
    expect(html).not.toContain("slider");
    expect(html.match(/<input/g)).toHaveLength(1);
    expect(html).toContain('inputMode="decimal"');
    expect(html).toContain('value="0.80"');
    expect(html).toContain('data-testid="s-source"');
    expect(html).toContain("from the LoRA&#x27;s file");
    expect(html).toContain("reloads the video model at the next segment, so that segment starts later");
    expect(html).not.toContain("Reset");
    expect(html).not.toContain("±2");
  });

  it("shows 1.00 for a LoRA with no value of its own", () => {
    const html = render({ ...fromFile, value: 1, file: null, source: "default", source_label: "default" });
    expect(html).toContain('value="1.00"');
    expect(html).toContain(">default<");
  });

  it("shows a third decimal only when the value has one", () => {
    expect(render({ ...fromFile, value: 0.097, app: 0.097, source: "app", source_label: "set here" })).toContain(
      'value="0.097"',
    );
    expect(render({ ...fromFile, value: -10, app: -10, source: "app", source_label: "set here" })).toContain(
      'value="-10.00"',
    );
  });

  it("shows Reset while the app's value is set", () => {
    const html = render({ ...fromFile, value: 1.35, app: 1.35, source: "app", source_label: "set here" });
    expect(html).toContain('value="1.35"');
    expect(html).toContain("set here");
    expect(html).toContain('data-testid="s-reset"');
    expect(html).toContain("Back to the LoRA&#x27;s file: 0.80");
  });
});
