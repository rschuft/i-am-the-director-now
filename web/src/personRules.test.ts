import { describe, expect, it } from "vitest";
import type { ReferencePersonView } from "./apiState";
import { canPick, FACE_ONLY_HELP, faceLabel, personText, pickerOpen, pickerTitle } from "./personRules";

const FACE = { x: 10, y: 10, w: 40, h: 50 };

function person(over: Partial<ReferencePersonView> = {}): ReferencePersonView {
  return { faces: [FACE], face: 0, origin: "proposed", box: { x: 0, y: 0, w: 120, h: 200 }, head: FACE, detected: true,
    hint: null, face_only: false, uses: "person", ...over };
}

describe("the person a reference picture is for", () => {
  it("asks for a pick while several people wait, and opens the picker by itself", () => {
    const waiting = person({ faces: [FACE, FACE], face: null, origin: null, box: null, head: null, uses: "picture",
      hint: "Several people: pick the one this is for" });
    expect(personText(waiting)).toBe("Several people: pick the one this is for");
    expect(pickerOpen(waiting)).toBe(true);
    expect(pickerOpen(person())).toBe(false);
    expect(pickerTitle(waiting)).toBe("Pick the person");
    expect(pickerTitle({ ...waiting, box: FACE })).toBe("Change the person");
    expect(pickerTitle(person())).toBe("The person's box");
    expect(pickerTitle(person({ faces: [], box: null }))).toBe("Draw the person's box");
  });

  it("says whom the picture is used for once picked", () => {
    expect(personText(person())).toBe("One person found: only they are used");
    expect(personText(person({ face: 1, origin: "user" }))).toBe("Uses person 2 (the box shown)");
    expect(personText(person({ face: null, origin: "user", head: null }))).toBe("Uses the box you drew");
    expect(personText(person({ face_only: true, uses: "face" }))).toBe("Face only: the face and hair are used");
    expect(personText(person({ uses: "picture", box: null, face: null, faces: [] }))).toBeNull();
    expect(personText(null)).toBeNull();
  });

  it("an actor's picture says only Face only (its box is chosen in the Cast)", () => {
    const actor = person({ origin: "cast", box: null, uses: "picture" });
    expect(personText(actor, true)).toBeNull();
    expect(personText({ ...actor, face_only: true, uses: "face" }, true)).toBe("Face only: the face and hair are used");
  });

  it("offers the picker on a subject's own picture only", () => {
    expect(canPick({ role: "subject", url: "/media/x" })).toBe(true);
    expect(canPick({ role: "background", url: "/media/x" })).toBe(false);
    expect(canPick({ role: "subject", actor_id: "actor_1", url: "/media/x" })).toBe(false);
    expect(canPick({ role: "subject", url: null })).toBe(false);
  });

  it("names the face markers and explains Face only plainly", () => {
    expect(faceLabel(0, null)).toBe("Person 1: pick this person");
    expect(faceLabel(1, 1)).toBe("Person 2 (picked)");
    expect(FACE_ONLY_HELP).toMatch(/face, hair, age and build/);
    expect(FACE_ONLY_HELP).toMatch(/clothes come from the scene or from your words/);
  });
});
