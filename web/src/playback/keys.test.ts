// The space bar rule (post-S13 D7).

import { describe, expect, it } from "vitest";
import { spaceTogglesPause } from "./keys";

function el(tagName: string, role: string | null = null, extra: { editable?: boolean; modal?: boolean } = {}) {
  return {
    tagName,
    isContentEditable: extra.editable ?? false,
    getAttribute: (name: string) => (name === "role" ? role : null),
    closest: (selector: string) => (selector.includes("aria-modal") && extra.modal ? {} : null),
  } as unknown as EventTarget;
}

describe("the space bar pauses and resumes", () => {
  it("anywhere on the page", () => {
    expect(spaceTogglesPause(" ", null)).toBe(true);
    expect(spaceTogglesPause(" ", el("BODY"))).toBe(true);
    expect(spaceTogglesPause(" ", el("DIV"))).toBe(true);
  });

  it("but not while typing, on a control that uses the space itself, or in a dialog", () => {
    for (const tag of ["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A", "SUMMARY"]) {
      expect(spaceTogglesPause(" ", el(tag))).toBe(false);
    }
    expect(spaceTogglesPause(" ", el("DIV", null, { editable: true }))).toBe(false);
    expect(spaceTogglesPause(" ", el("SPAN", "switch"))).toBe(false);
    expect(spaceTogglesPause(" ", el("DIV", null, { modal: true }))).toBe(false);
  });

  it("only the space, once per press", () => {
    expect(spaceTogglesPause("Enter", el("BODY"))).toBe(false);
    expect(spaceTogglesPause("k", el("BODY"))).toBe(false);
    expect(spaceTogglesPause(" ", el("BODY"), true)).toBe(false);
  });
});
