import { describe, expect, it } from "vitest";
import {
  USE_NOTE,
  canAdd,
  draftKey,
  identityHoldNote,
  choosableMechanisms,
  labelProblem,
  moved,
  normalizedLabel,
  setProblem,
  statusLine,
  statusText,
  summaryText,
} from "./referenceRules";

describe("reference set rules", () => {
  it("normalizes and checks labels", () => {
    expect(normalizedLabel("  Anna   Maria ")).toBe("Anna Maria");
    expect(labelProblem("Anna", [])).toBeNull();
    expect(labelProblem("   ", [])).toMatch(/label/);
    expect(labelProblem("x".repeat(41), [])).toMatch(/40/);
    expect(labelProblem("<b>", [])).toMatch(/cannot/);
    expect(labelProblem("anna", ["Anna"])).toMatch(/Two references/);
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
    expect(setProblem([...subjects, { label: "E", role: "subject" }])).toMatch(/4 references are subjects/);
    expect(setProblem([{ label: "R", role: "background" }, { label: "S", role: "background" }])).toMatch(/one reference/);
    expect(setProblem([{ label: "", role: "subject" }])).toMatch(/label/);
  });

  it("moves an item and summarizes the set", () => {
    expect(moved(["a", "b", "c"], 0, 1)).toEqual(["b", "a", "c"]);
    expect(moved(["a", "b", "c"], 2, -2)).toEqual(["c", "a", "b"]);
    expect(moved(["a", "b"], 0, -1)).toEqual(["a", "b"]);
    expect(summaryText([], "Starting image")).toBe("None: the starting image is reference 1");
    expect(summaryText([{ label: "Anna", status: "ok" }, { label: "Ben", status: "missing" }], "Starting image")).toBe(
      "Anna · Ben (missing)",
    );
    expect(statusText("ok")).toBeNull();
    expect(statusText("altered")).toMatch(/changed/);
  });

  it("words the status line and the identity-hold note (post-S13 I5)", () => {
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

  it("names the mechanism and offers a choice only between loaded ones (post-S13 I7)", () => {
    expect(identityHoldNote({ enabled: true, available: true, mechanism: "ingredients" })).toMatch(
      /composed into a reference sheet/,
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

describe("draft reference keys (post-S13 U2)", () => {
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
