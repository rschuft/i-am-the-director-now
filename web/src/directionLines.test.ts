import { describe, expect, it } from "vitest";
import { addLine, CAMERA_MOVES, castChange, castLine, EMPTY_DRAFT, sent, withLine, withoutLine } from "./directionLines";

describe("the direction box's quick lines", () => {
  it("adds a line at the end on its own line, keeping the text exactly", () => {
    expect(withLine("", "The camera slowly pushes in.")).toBe("The camera slowly pushes in.");
    expect(withLine("she sits down", "The camera slowly pushes in.")).toBe("she sits down\nThe camera slowly pushes in.");
    expect(withLine("she sits down\n", "A.")).toBe("she sits down\nA.");
    expect(withLine("  she sits  ", "A.")).toBe("  she sits  \nA.");
  });

  it("two picks give two lines in the order picked", () => {
    const one = addLine({ ...EMPTY_DRAFT, text: "she waves" }, CAMERA_MOVES[0].line);
    const two = addLine(one, CAMERA_MOVES[2].line);
    expect(two.text).toBe(`she waves\n${CAMERA_MOVES[0].line}\n${CAMERA_MOVES[2].line}`);
    expect(two.added).toBe(2);
  });

  it("takes out only a line that is still exactly as added (the last one)", () => {
    expect(withoutLine("a\nWren walks into the scene.", "Wren walks into the scene.")).toBe("a");
    expect(withoutLine("Wren walks into the scene.", "Wren walks into the scene.")).toBe("");
    expect(withoutLine("a\nWren walks slowly into the scene.", "Wren walks into the scene.")).toBeNull();
    expect(withoutLine("X.\nb\nX.", "X.")).toBe("X.\nb");
  });

  it("the camera menu is plain sentences with no codes", () => {
    expect(CAMERA_MOVES.length).toBeGreaterThanOrEqual(8);
    for (const move of CAMERA_MOVES) {
      expect(move.line).toMatch(/^The camera [a-z ,]+\.$/);
      expect(new Set(CAMERA_MOVES.map((m) => m.id)).size).toBe(CAMERA_MOVES.length);
    }
  });

  it("a tick then an untick before sending takes the tick's line back out", () => {
    const ticked = castChange({ ...EMPTY_DRAFT, text: "she waves" }, "a1", castLine("Wren", true));
    expect(ticked.text).toBe("she waves\nWren walks into the scene.");
    const unticked = castChange(ticked, "a1", castLine("Wren", false));
    expect(unticked.text).toBe("she waves");
    expect(unticked.inserted).toEqual({});
    // and the other way round
    const out = castChange(EMPTY_DRAFT, "a1", castLine("Wren", false));
    expect(out.text).toBe("Wren leaves the scene.");
    expect(castChange(out, "a1", castLine("Wren", true)).text).toBe("");
  });

  it("an edited line stays: the untick adds its own line", () => {
    const ticked = castChange(EMPTY_DRAFT, "a1", castLine("Wren", true));
    const edited = { ...ticked, text: "Wren walks into the scene from the left." };
    const unticked = castChange(edited, "a1", castLine("Wren", false));
    expect(unticked.text).toBe("Wren walks into the scene from the left.\nWren leaves the scene.");
    expect(unticked.inserted).toEqual({ a1: "Wren leaves the scene." });
  });

  it("each cast member's lines are their own", () => {
    const a = castChange(EMPTY_DRAFT, "a1", castLine("Wren", true));
    const b = castChange(a, "a2", castLine("Ash", true));
    const c = castChange(b, "a1", castLine("Wren", false));
    expect(c.text).toBe("Ash walks into the scene.");
  });
});

describe("after a send", () => {
  it("the box is empty and no earlier line can be taken back", () => {
    const ticked = castChange(EMPTY_DRAFT, "a1", castLine("Wren", true));
    const after = sent(ticked);
    expect(after).toEqual({ text: "", inserted: {}, added: ticked.added });
    expect(castChange(after, "a1", castLine("Wren", false)).text).toBe("Wren leaves the scene.");
  });
});
