import { describe, expect, it } from "vitest";

import type { BeatState, BeatView, StoryboardView } from "./apiStoryboard";
import { beatActions, beatCount, keyframeLine, renderAllBlocked, renderAllLabel, storyboardRefreshKey } from "./storyboardRules";
import { shownTips, TIPS, tipText } from "./tipTexts";

function beat(index: number, state: BeatState, extra: Partial<BeatView> = {}): BeatView {
  return {
    id: `b_${String(index).padStart(10, "0")}`,
    index,
    text: `beat ${index}`,
    keyframe: null,
    keyframe_missing: false,
    keyframe_other_size: false,
    state,
    state_label: state,
    note: null,
    revision: null,
    job_id: null,
    segment: null,
    opening: false,
    direct: null,
    edit_sources: [],
    edit_default: null,
    preview_from: { from_keyframe: null, approximate: false, label: "" },
    ...extra,
  };
}

function board(beats: BeatView[], extra: Partial<StoryboardView> = {}): StoryboardView {
  return {
    scope: "scene",
    key: "scene:1",
    epoch: 1,
    size: { width: 768, height: 448 },
    start: null,
    beats,
    max_beats: 8,
    render_all: beats.filter((b) => b.state === "draft" || b.state === "failed").map((b) => b.id),
    can_render: true,
    sent: beats.some((b) => b.state === "queued" || b.state === "rendering"),
    redo_note: "",
    suggest: true,
    ...extra,
  };
}

describe("a beat card's actions", () => {
  it("lets a waiting beat be edited or removed until it starts, never a beat being made", () => {
    const beats = [beat(1, "done"), beat(2, "rendering"), beat(3, "queued"), beat(4, "draft"), beat(5, "draft")];
    expect(beatActions(beats, 1, "scene", false)).toMatchObject({ edit: false, remove: false, renderFromHere: false });
    expect(beatActions(beats, 2, "scene", false)).toMatchObject({ edit: true, remove: true, earlier: false, later: false });
    expect(beatActions(beats, 0, "scene", false)).toMatchObject({ edit: false, remove: true, renderFromHere: true });
  });

  it("moves drafts past drafts only", () => {
    const beats = [beat(1, "done"), beat(2, "draft"), beat(3, "failed"), beat(4, "queued")];
    expect(beatActions(beats, 1, "scene", false)).toMatchObject({ earlier: false, later: true });
    expect(beatActions(beats, 2, "scene", false)).toMatchObject({ earlier: true, later: false });
  });

  it("keeps the opening on its way and offers Render from here only for the current scene", () => {
    const beats = [beat(1, "queued", { opening: true }), beat(2, "draft")];
    expect(beatActions(beats, 0, "scene", false)).toMatchObject({ edit: false, remove: false });
    expect(beatActions(beats, 1, "new", true)).toMatchObject({ renderFromHere: false, duplicate: false });
  });
});

describe("Render all", () => {
  it("counts the beats it sends", () => {
    expect(renderAllLabel(board([beat(1, "done"), beat(2, "draft"), beat(3, "failed")]))).toBe("Render all (2 beats)");
    expect(renderAllLabel(board([beat(1, "draft")], { scope: "new" }))).toBe("Render all (1 beat)");
    expect(renderAllLabel(board([]))).toBe("Render all");
  });

  it("says why it cannot run", () => {
    expect(renderAllBlocked(board([]))).toBe("Add a beat first.");
    expect(renderAllBlocked(board([beat(1, "draft")], { scope: "new" }))).toBe("Choose the starting picture first.");
    expect(renderAllBlocked(board([beat(1, "draft", { text: " " })]))).toBe("Beat 1 has no words yet.");
    expect(renderAllBlocked(board([beat(1, "done")]))).toBe("Every beat is waiting, being made or done.");
    expect(renderAllBlocked(board([beat(1, "draft", { keyframe_other_size: true })]))).toContain("another size");
    expect(renderAllBlocked(board([beat(1, "draft")], { can_render: false }))).toContain("opening failed");
    expect(renderAllBlocked(board([beat(1, "draft"), beat(2, "queued")]))).toBeNull();
  });

  it("says a beat without a keyframe renders freely", () => {
    expect(keyframeLine(beat(1, "draft"))).toBe("No keyframe: it renders freely.");
    expect(keyframeLine(beat(1, "draft", { keyframe_missing: true }))).toContain("gone");
    expect(beatCount(board([beat(1, "draft")]))).toBe("1/8 beats");
  });
});

describe("the panel reads again", () => {
  it("when a revision's status or the queue changes, not on every progress tick", () => {
    const snap = { epoch: 2, revisions: [{ revision: 5, status: "queued" }], queue: { waiting: [{ revision: 5 }] } };
    const same = storyboardRefreshKey({ ...snap });
    expect(storyboardRefreshKey(snap)).toBe(same);
    expect(storyboardRefreshKey({ ...snap, revisions: [{ revision: 5, status: "rendering" }] })).not.toBe(same);
    expect(storyboardRefreshKey(null)).toBe("");
  });
});

describe("tips", () => {
  it("are short plain lines, every one placed, and hidden when tips are off", () => {
    for (const [id, tip] of Object.entries(TIPS)) {
      expect(tip.text.length, id).toBeLessThan(200);
      expect(tip.where.length, id).toBeGreaterThan(0);
      expect(/LoRA [A-Za-z]*[0-9]/.test(tip.text), id).toBe(false); // no specific LoRA is named
    }
    expect(shownTips(["models-lora-off", "length-continuation"], true)).toEqual([
      tipText("models-lora-off"),
      tipText("length-continuation"),
    ]);
    expect(shownTips(["models-lora-off"], false)).toEqual([]);
    expect(tipText("keyframe-movement")).toContain("how the people move");
    expect(tipText("length-continuation")).toContain("19 s");
  });
});
