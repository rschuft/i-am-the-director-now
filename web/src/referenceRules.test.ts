import { describe, expect, it } from "vitest";
import {
  USE_NOTE,
  FROM_START_NOTE,
  historyReferencesText,
  canAdd,
  draftKey,
  filledLabels,
  identityHoldNote,
  LABEL_HELP,
  personChip,
  photoCounts,
  triggerHint,
  choosableMechanisms,
  labelProblem,
  moved,
  normalizedLabel,
  roleChangeReason,
  roleChoices,
  setProblem,
  statusLine,
  statusText,
  summaryText,
} from "./referenceRules";

describe("reference set rules", () => {
  it("normalizes and checks labels", () => {
    expect(normalizedLabel("  Anna   Maria ")).toBe("Anna Maria");
    expect(labelProblem("Anna", "subject", [])).toBeNull();
    expect(labelProblem("x".repeat(41), "subject", [])).toMatch(/40/);
    expect(labelProblem("<b>", "subject", [])).toMatch(/cannot/);
    // Blank is fine (named automatically) and the same name is the same person.
    expect(labelProblem("   ", "subject", [])).toBeNull();
    expect(labelProblem("anna", "subject", [{ label: "Anna", role: "subject" }])).toBeNull();
    // ... but the background's name is never a person's.
    expect(labelProblem("anna", "background", [{ label: "Anna", role: "subject" }])).toMatch(/person's name/);
    expect(labelProblem("Room", "subject", [{ label: "room", role: "background" }])).toMatch(/person's name/);
  });

  it("limits a set to five: four subjects and one background", () => {
    const subjects = ["A", "B", "C", "D"].map((label) => ({ label, role: "subject" as const }));
    expect(setProblem(subjects)).toBeNull();
    expect(canAdd(subjects, "subject")).toBe(false);
    expect(canAdd(subjects, "background")).toBe(true);
    const full = [...subjects, { label: "Room", role: "background" as const }];
    expect(setProblem(full)).toBeNull();
    expect(canAdd(full, "background")).toBe(false);
    expect(setProblem([...full, { label: "F", role: "subject" }])).toMatch(/at most 5/);
    expect(setProblem([...subjects, { label: "E", role: "subject" }])).toMatch(/4 people/);
    expect(setProblem([{ label: "R", role: "background" }, { label: "S", role: "background" }])).toMatch(/one reference/);
    expect(setProblem([{ label: "", role: "subject" }])).toBeNull(); // a blank name is filled
  });

  it("moves an item and summarizes the set", () => {
    expect(moved(["a", "b", "c"], 0, 1)).toEqual(["b", "a", "c"]);
    expect(moved(["a", "b", "c"], 2, -2)).toEqual(["c", "a", "b"]);
    expect(moved(["a", "b"], 0, -1)).toEqual(["a", "b"]);
    expect(summaryText([], "Starting image")).toBe("None: the starting image is reference 1");
    expect(summaryText([{ label: "Anna", status: "ok" }, { label: "Ben", status: "missing" }], "Starting image")).toBe(
      "Anna · Ben (missing)",
    );
    // A Face & hair subject without a face found says so even with the panel closed.
    const none = { faces: [], face: null, origin: null, box: null, head: null, detected: true, hint: null, face_only: true, uses: "picture" as const };
    expect(summaryText([{ label: "Wren", status: "ok", role: "subject", person: none }, { label: "Hall", status: "ok", role: "background", person: none }], "Starting image")).toBe(
      "Wren (Face & hair: no face found) · Hall",
    );
    expect(summaryText([{ label: "Wren", status: "ok", role: "subject", person: { ...none, face_only: false } }], "Starting image")).toBe("Wren");
    expect(statusText("ok")).toBeNull();
    expect(statusText("altered")).toMatch(/changed/);
  });

  it("words the status line and the identity-hold note", () => {
    expect(statusLine("Identity hold is on: they condition renders.")).toBe(
      "Identity hold is on: they condition renders. Changes apply from the next segment.",
    );
    expect(statusLine(null)).toBe(`${USE_NOTE}. Changes apply from the next segment.`);
    expect(identityHoldNote(null)).toBe("Unavailable: No reference adapter is installed.");
    expect(
      identityHoldNote({ enabled: false, available: false, note: "Identity hold is unavailable: the adapter is broken." }),
    ).toBe("Unavailable: the adapter is broken.");
    expect(identityHoldNote({ enabled: true, available: true })).toMatch(/^On: from the next segment/);
    expect(identityHoldNote({ enabled: false, available: true })).toMatch(/^Off:/);
  });

  it("names the mechanism and offers a choice only between loaded ones", () => {
    expect(identityHoldNote({ enabled: true, available: true, mechanism: "ingredients" })).toMatch(
      /a reference sheet of the scene's reference images/,
    );
    expect(identityHoldNote({ enabled: true, available: true, mechanism: "msr" })).toMatch(/through the reference adapter/);
    expect(
      identityHoldNote({ enabled: true, available: false, note: "Identity hold (Ingredients) is unavailable: not measured." }),
    ).toBe("Unavailable: not measured.");
    const both = [
      { id: "ingredients", available: true },
      { id: "msr", available: true },
    ];
    expect(choosableMechanisms(both).map((m) => m.id)).toEqual(["ingredients", "msr"]);
    expect(choosableMechanisms([{ id: "ingredients", available: false }, { id: "msr", available: true }])).toEqual([]);
    expect(choosableMechanisms(null)).toEqual([]);
  });
});

describe("draft reference keys", () => {
  it("keeps one key per file object across edits, moves and removals", () => {
    const a = new File(["a"], "a.png");
    const b = new File(["a"], "a.png"); // the same name and bytes, chosen again: another draft
    const drafts = [{ file: a, label: "" }, { file: b, label: "" }];
    const keys = drafts.map((d) => draftKey(d.file));
    expect(new Set(keys).size).toBe(2);
    const typed = drafts.map((d, i) => (i === 0 ? { ...d, label: "B" } : d)); // a label keystroke: a new list
    expect(typed.map((d) => draftKey(d.file))).toEqual(keys);
    expect(moved(typed, 1, -1).map((d) => draftKey(d.file))).toEqual([keys[1], keys[0]]);
    expect(typed.filter((d) => d.file !== a).map((d) => draftKey(d.file))).toEqual([keys[1]]);
  });
});

describe("optional names, the same name is the same person", () => {
  const subject = (label: string) => ({ label, role: "subject" as const });
  const background = (label: string) => ({ label, role: "background" as const });

  it("fills a blank name the way the server does, never with a typed one", () => {
    expect(filledLabels([subject(""), subject("Anna"), subject(""), background("")])).toEqual([
      "Person 1",
      "Anna",
      "Person 3",
      "Background",
    ]);
    expect(filledLabels([subject("Anna"), subject("anna"), subject("")])).toEqual(["Anna", "anna", "Person 2"]);
    expect(filledLabels([subject(""), subject("Person 1")])).toEqual(["Person 2", "Person 1"]);
    expect(filledLabels([subject("background"), background("")])).toEqual(["background", "Background 2"]);
  });

  it("groups the photos of one person and counts people against the subject cap", () => {
    const set = [subject("Anna"), subject("Ben"), subject(" ANNA "), background("Kitchen")];
    expect(photoCounts(set)).toEqual([2, 1, 2, 1]);
    expect(personChip(set, 0)).toBe("2 photos of Anna");
    expect(personChip(set, 1)).toBeNull();
    const fourPeople = [subject("Anna"), subject("Ben"), subject("Carla"), subject("Dora")];
    expect(setProblem([...fourPeople, subject("anna")])).toBeNull(); // five photos, four people
    expect(setProblem([...fourPeople, subject("Emil")])).toMatch(/4 people/);
    expect(setProblem([...fourPeople, subject("")])).toMatch(/4 people/); // a blank name is a new person
    expect(canAdd(fourPeople, "subject")).toBe(false);
    expect(canAdd(fourPeople, "subject", "dora")).toBe(true);
    expect(canAdd([...fourPeople, subject("Dora")], "subject", "dora")).toBe(false); // five images
    expect(summaryText([...set.map((s) => ({ ...s, status: "ok" }))], "Starting image")).toBe(
      "Anna (2 photos) · Ben · Kitchen",
    );
  });

  it("says what the name is for, and a person's trigger once", () => {
    expect(LABEL_HELP).toBe(
      "Names are optional: use the one you'll type in your directions, and the same name for more photos of one person.",
    );
    const lora = { id: "anna-v1", trigger: "ohwx woman", status: "bound" };
    const slots = [
      { label: "Anna", role: "subject", status: "ok", lora },
      { label: "Anna", role: "subject", status: "ok", lora },
    ];
    expect(triggerHint(slots)).toMatch(/type the triggers yourself: Anna: “ohwx woman”\. /);
  });
});

describe("a photo's Role choices say why one cannot be chosen (R1b)", () => {
  const subject = (label: string) => ({ label, role: "subject" as const });
  const background = (label: string) => ({ label, role: "background" as const });
  const shown = (choices: ReturnType<typeof roleChoices>) => choices.map((c) => [c.role, c.disabled, c.text]);

  it("leaves both roles open when the set has room", () => {
    expect(shown(roleChoices([subject("Anna")], "subject", "Ben"))).toEqual([
      ["subject", false, "Subject"],
      ["background", false, "Background"],
    ]);
  });

  it("names the background that is already there", () => {
    const choices = roleChoices([background("Kitchen")], "subject", "Anna");
    expect(shown(choices)[1]).toEqual(["background", true, "Background (not now: this scene already has a background)"]);
    expect(choices[1].reason).toBe(roleChangeReason([background("Kitchen")], "background", "Anna"));
    expect(choices[0]).toMatchObject({ disabled: false, reason: null }); // its own role is always open
  });

  it("names the people limit, and a name of one of them opens it", () => {
    const four = [subject("Anna"), subject("Ben"), subject("Carla"), subject("Dora")];
    expect(shown(roleChoices(four, "background", "Kitchen"))[0]).toEqual([
      "subject",
      true,
      "Subject (not now: this scene already has 4 people; name this photo like one of them)",
    ]);
    expect(roleChoices(four, "background", "dora")[0]).toMatchObject({ disabled: false, text: "Subject" });
  });

  it("never disables a choice without a reason in its text", () => {
    const sets = [[], [background("Room")], [subject("A"), subject("B"), subject("C"), subject("D")],
      [subject("A"), subject("B"), subject("C"), background("Room")]];
    for (const others of sets) {
      for (const current of ["subject", "background"] as const) {
        for (const c of roleChoices(others, current, "")) {
          expect(c.disabled).toBe(c.reason !== null);
          if (c.disabled) expect(c.text).toContain(c.reason!);
        }
      }
    }
  });
});

describe("W27: the faces taken from the starting image", () => {
  it("the History says when a revision's references are the starting image's faces", () => {
    const faces = [
      { label: "Person 1", from_start: true },
      { label: "Person 2", from_start: true },
    ];
    expect(historyReferencesText(faces, false)).toBe("References: Person 1 · Person 2 (the faces from the starting image)");
    expect(historyReferencesText([faces[0]], true)).toBe("References changed: Person 1 (the face from the starting image)");
    expect(historyReferencesText([faces[0], { label: "Anna" }], true)).toBe(
      "References changed: Person 1 (from the starting image) · Anna",
    );
  });

  it("a set without them reads as before", () => {
    expect(historyReferencesText([{ label: "Anna" }, { label: "Ben", from_start: false }], false)).toBe("References: Anna · Ben");
    expect(FROM_START_NOTE).toBe("From the starting image");
  });
});
