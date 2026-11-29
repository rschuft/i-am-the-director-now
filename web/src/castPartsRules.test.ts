import { describe, expect, it } from "vitest";
import {
  actorChoices,
  actorLoraText,
  addActorReason,
  addPhotoReason,
  anglesText,
  fullReason,
  isCastSlot,
  limitsText,
  movedInPart,
  parts,
  PEOPLE_FULL,
  persons,
  photoLora,
  type ReferenceRole,
} from "./referenceRules";

const subject = (label: string, actor_id: string | null = null, lora: { id: string; trigger: string | null; status: string } | null = null) => ({
  label,
  role: "subject" as ReferenceRole,
  actor_id,
  lora,
});
const background = (label: string) => ({ label, role: "background" as ReferenceRole, actor_id: null, lora: null });
const unnamed = () => subject("");
const wren = { actor_id: "actor_00000000000000a1", name: "Wren" };
const otto = { actor_id: "actor_00000000000000a2", name: "Otto" };

describe("the cast and the reference images (R1, the Owner's decision of 2026-11-25)", () => {
  it("splits one set into the cast part and the photos part, keeping each slot's overall index", () => {
    const set = [subject("Person 1"), subject("Wren", "a1"), background("Room"), subject("Otto", "a2")];
    const { cast, photos } = parts(set);
    expect(cast.map((c) => [c.slot.label, c.index])).toEqual([
      ["Wren", 1],
      ["Otto", 3],
    ]);
    expect(photos.map((p) => [p.slot.label, p.index])).toEqual([
      ["Person 1", 0],
      ["Room", 2],
    ]);
    expect(isCastSlot({ actor_id: null })).toBe(false);
    expect(isCastSlot({})).toBe(false);
  });

  it("moves a slot past its neighbour in its own part (the other part keeps its order)", () => {
    const set = [subject("A"), subject("Wren", "a1"), subject("B"), subject("Otto", "a2")];
    const labels = (xs: { label: string }[]) => xs.map((x) => x.label);
    expect(labels(movedInPart(set, 2, -1))).toEqual(["B", "A", "Wren", "Otto"]);
    expect(labels(movedInPart(set, 0, 1))).toEqual(["Wren", "B", "A", "Otto"]);
    expect(labels(movedInPart(set, 1, 1))).toEqual(["A", "B", "Otto", "Wren"]);
    expect(labels(movedInPart(set, 3, -1))).toEqual(["A", "Otto", "Wren", "B"]);
    expect(labels(movedInPart(set, 1, -1))).toEqual(labels(set)); // first of the cast part
    expect(labels(movedInPart(set, 2, 1))).toEqual(labels(set)); // last of the photos part
    expect(labels(movedInPart(set, 9, 1))).toEqual(labels(set));
  });

  it("the Owner's case: four unnamed photos are four people, so an actor cannot join, and says why", () => {
    const four = [unnamed(), unnamed(), unnamed(), unnamed()];
    expect(persons(four)).toBe(4);
    const reason =
      "This scene already has 4 people. Unnamed photos each count as a person; photos with the same name are one person. Remove or rename one to add an actor.";
    expect(addActorReason(four, "Wren")).toBe(reason);
    expect(actorChoices(four, [wren])).toEqual({ addable: [], blocked: [{ actor: wren, reason }] });
    // Removing one photo lets the actor join; so does naming two photos alike (one person).
    expect(addActorReason(four.slice(1), "Wren")).toBeNull();
    expect(addActorReason([subject("Ann"), subject("ann"), unnamed(), unnamed()], "Wren")).toBeNull();
    expect(actorChoices(four.slice(1), [wren, otto]).addable).toEqual([wren, otto]);
  });

  it("an actor named like a photo of the scene is that person, so it still fits with four people", () => {
    const set = [subject("Wren"), unnamed(), unnamed(), unnamed()];
    expect(actorChoices(set, [wren, otto])).toEqual({
      addable: [wren],
      blocked: [{ actor: otto, reason: `${PEOPLE_FULL} Remove or rename one to add an actor.` }],
    });
  });

  it("five references (cast and photos together) block both pickers, with the reason", () => {
    const five = [subject("A"), subject("Wren", "a1"), subject("B"), background("Room"), subject("A")];
    expect(fullReason("an actor")).toBe("This scene already has 5 references (cast and photos together). Remove one to add an actor.");
    expect(addActorReason(five, "Otto")).toBe(fullReason("an actor"));
    expect(addPhotoReason(five, "subject", "A")).toBe("This scene already has 5 references (cast and photos together). Remove one to add a photo.");
  });

  it("says why a photo cannot be added: four people, or a second background", () => {
    const set = [unnamed(), unnamed(), subject("Wren", "a1"), background("Room")];
    expect(addPhotoReason(set, "subject", "")).toBeNull(); // 3 people
    const people = [unnamed(), unnamed(), unnamed(), subject("Wren", "a1")];
    expect(addPhotoReason(people, "subject", "")).toBe(`${PEOPLE_FULL} Name this photo like one of them, or remove or rename one.`);
    expect(addPhotoReason(people, "subject", "wren")).toBeNull(); // one more photo of Wren
    expect(addPhotoReason(people, "background", "")).toBeNull();
    expect(addPhotoReason(set, "background", "")).toBe("This scene already has a background (one at most). Remove it to add another.");
  });

  it("one shared counter for references and people", () => {
    expect(limitsText([])).toBe("0 of 5 references · 0 of 4 people (cast and photos together)");
    const set = [subject("Ann"), subject("ann"), subject("Wren", "a1"), background("Room")];
    expect(limitsText(set)).toBe("4 of 5 references · 2 of 4 people (cast and photos together)");
  });

  it("an actor's LoRA and angles are shown read-only", () => {
    expect(actorLoraText(subject("Wren", "a1"))).toBe("No LoRA");
    expect(actorLoraText(subject("Wren", "a1", { id: "wren-v1", trigger: "wrnq person", status: "bound" }))).toBe(
      "LoRA wren-v1 · trigger “wrnq person”",
    );
    expect(actorLoraText(subject("Wren", "a1", { id: "wren-v1", trigger: null, status: "bound" }))).toBe("LoRA wren-v1 · no trigger");
    expect(actorLoraText(subject("Wren", "a1", { id: "wren-v1", trigger: null, status: "unavailable" }))).toBe(
      "LoRA wren-v1 · not loaded in this launch",
    );
    // W37: an earlier build's reference card ("sheet") is not used: only the primary crop.
    expect([undefined, [], ["face"], ["face", "profile", "full"], ["sheet"]].map(anglesText)).toEqual([
      "1 angle",
      "1 angle",
      "1 angle",
      "3 angles",
      "1 angle",
    ]);
  });

  it("a loose photo never picks a LoRA: an earlier binding is removable, an actor's photo carries the actor's", () => {
    const lora = { id: "wren-v1", trigger: "wrnq person", status: "bound" };
    const set = [subject("Ann"), subject("Ann", null, { id: "old-v1", trigger: null, status: "bound" }), subject("Wren", "a1", lora), subject("wren", null, lora)];
    expect(photoLora(set, 0)).toBeNull();
    expect(photoLora(set, 1)).toEqual({ text: "LoRA old-v1", removable: true });
    expect(photoLora(set, 2)).toBeNull(); // the actor's own slot shows it in the cast part
    expect(photoLora(set, 3)).toEqual({ text: "LoRA wren-v1 · from the cast (Wren)", removable: false });
  });
});
