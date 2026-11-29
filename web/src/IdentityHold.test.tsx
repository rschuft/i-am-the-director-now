import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { IdentityHold } from "./api";
import { IdentityHoldSwitch } from "./IdentityHold";
import { DraftReferences } from "./References";
import { DIRECTION_HOLD_LABEL, NEW_SCENE_HOLD_LABEL, SCENE_HOLD_LABEL } from "./holdRules";
import { identityHoldNote } from "./referenceRules";

// The Owner: "I should be able to enable identity hold from the references section on the main screen." One control,
// rendered to static markup in memory: Settings' whole section and the panels' switch read the same view and say the
// same plain words, why it cannot be used now included.

const missing: IdentityHold = {
  enabled: false,
  available: false,
  active: false,
  status: "Identity hold is unavailable: No reference adapter is installed.",
  note: "Identity hold is unavailable: No reference adapter is installed: download Licon MSR V2.",
};
const on: IdentityHold = { enabled: true, available: true, active: true, status: "" };

function button(html: string, testId: string): string {
  const found = html.match(new RegExp(`<button[^>]*data-testid="${testId}"[^>]*>.*?</button>`));
  expect(found).not.toBeNull();
  return found![0];
}

describe("identity hold's switch", () => {
  it("says why it cannot be used now in the words Settings uses", () => {
    const panel = renderToStaticMarkup(<IdentityHoldSwitch hold={missing} testId="seed-identity-hold" />);
    const settings = renderToStaticMarkup(<IdentityHoldSwitch hold={missing} testId="identity-hold" details />);
    const reason = identityHoldNote(missing);
    expect(reason).toBe("Unavailable: No reference adapter is installed: download Licon MSR V2.");
    expect(panel).toContain(`data-testid="seed-identity-hold-note">${reason}</p>`);
    expect(settings).toContain(`data-testid="identity-hold-note">${reason}</p>`);
    expect(button(panel, "seed-identity-hold-switch")).toMatch(/aria-checked="false"/);
  });

  it("shows on as on, with Settings' details only in Settings", () => {
    const panel = renderToStaticMarkup(<IdentityHoldSwitch hold={on} testId="ref-identity-hold" note={false} />);
    expect(button(panel, "ref-identity-hold-switch")).toMatch(/aria-checked="true"/);
    expect(panel).toContain("Identity hold on");
    expect(panel).not.toMatch(/ref-identity-hold-note|ref-identity-hold-caveat/);
    const settings = renderToStaticMarkup(<IdentityHoldSwitch hold={on} testId="identity-hold" details />);
    expect(settings).toMatch(/data-testid="identity-hold-caveat"/);
    // W37: one mechanism (the reference adapter): Settings offers no choice of one.
    expect(settings).not.toMatch(/mechanism|radiogroup|Ingredients/);
  });

  it("sits with the new scene's references when the page hands it the view", () => {
    const html = renderToStaticMarkup(<DraftReferences drafts={[]} onChange={() => undefined} hold={on} onHoldChanged={() => undefined} />);
    expect(button(html, "seed-identity-hold-switch")).toMatch(/aria-checked="true"/);
    expect(renderToStaticMarkup(<DraftReferences drafts={[]} onChange={() => undefined} />)).not.toMatch(/identity-hold/);
  });
});

describe("the Preserve styling switches", () => {
  it("say just Preserve styling in the direction row, and which scene the scene switches are for", () => {
    expect(DIRECTION_HOLD_LABEL).toBe("Preserve styling");
    expect(new Set([DIRECTION_HOLD_LABEL, SCENE_HOLD_LABEL, NEW_SCENE_HOLD_LABEL]).size).toBe(3);
  });
});
