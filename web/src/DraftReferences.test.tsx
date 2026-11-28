import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { DraftReference } from "./api";
import { DraftReferences } from "./References";

// The Owner: "I can specify Subject for reference images, but not Face & Hair." and "On the initial scene, it wasn't
// clear that there was a card." The new scene's references, rendered to static markup in memory: a subject draft has
// the Face & hair switch beside its role (on when set), a background has none, and the help speaks only of this screen.

function draft(name: string, over: Partial<DraftReference> = {}): DraftReference {
  return { file: new File([new Uint8Array([1, 2, 3])], name, { type: "image/png" }), label: "", role: "subject", ...over };
}

function render(drafts: DraftReference[]): string {
  return renderToStaticMarkup(<DraftReferences drafts={drafts} onChange={() => undefined} />);
}

function switches(html: string): string[] {
  return [...html.matchAll(/<button[^>]*data-testid="draft-face-only"[^>]*>/g)].map((m) => m[0]);
}

describe("the new scene's references", () => {
  it("gives each subject the Face & hair switch beside its role, and a background none", () => {
    const html = render([draft("wren.png", { label: "Wren", face_only: true }), draft("ann.png"), draft("hall.png", { role: "background" })]);
    const found = switches(html);
    expect(found).toHaveLength(2);
    expect(found[0]).toMatch(/aria-checked="true"/);
    expect(found[1]).toMatch(/aria-checked="false"/);
    expect(found.every((b) => /role="switch"/.test(b))).toBe(true);
    expect(html).toContain('<span class="switch-label">Face &amp; hair</span>');
    expect(html).not.toMatch(/Face only/);
  });

  it("describes only what is on this screen (no card promised)", () => {
    const html = render([]);
    expect(html).not.toMatch(/card/);
    expect(html).not.toMatch(/Once the scene has started/);
    expect(html).toContain("Face &amp; hair on a person keeps just their face and");
  });
});
