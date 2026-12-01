import { describe, expect, it } from "vitest";
import type { HistoryRevision, SlotView, StateSnapshot } from "./api";
import { activeSlotOf, bodyNote, redoBlocked, redoKind, switchNote, takeLabel, takeLocked, takeOf } from "./takeRules";

function rev(revision: number, extra: Partial<HistoryRevision> = {}): HistoryRevision {
  return {
    revision, epoch: 1, kind: "continuation", status: "published", instruction: "x", resolved_prompt: null,
    direction_mode: null, director_failure: null, error: null, media: null, slot: revision, ...extra,
  };
}

const slots: SlotView[] = [
  { slot: 3, position: 1, latest: false, active: 9, takes: [
    { revision: 3, take: 1, bundle_id: "b3", instruction: "a", redo: null, active: false, same_end: true, switchable: true },
    { revision: 9, take: 2, bundle_id: "b9", instruction: "b", redo: "body", active: true, same_end: true, switchable: false },
  ] },
  { slot: 5, position: 2, latest: true, active: 5, takes: [
    { revision: 5, take: 1, bundle_id: "b5", instruction: "c", redo: null, active: true, same_end: true, switchable: false },
  ] },
];

function snap(extra: Partial<StateSnapshot["rendering"]> = {}, status: StateSnapshot["epoch_status"] = "ready") {
  return {
    epoch_status: status, renders_paused: null,
    rendering: { active: null, pending_revision: null, director_busy: false, ...extra },
  } as unknown as StateSnapshot;
}

describe("takes of a segment", () => {
  it("puts the Redo control on each slot's active take only", () => {
    expect(activeSlotOf(rev(9, { slot: 3 }), slots)?.slot).toBe(3);
    expect(activeSlotOf(rev(3), slots)).toBeNull(); // an inactive take
    expect(activeSlotOf(rev(5), slots)?.latest).toBe(true);
    expect(activeSlotOf(rev(5, { status: "failed" }), slots)).toBeNull();
    expect(activeSlotOf(rev(1, { kind: "literal_anchor" }), slots)).toBeNull();
    expect(takeOf(rev(3), slots)?.take).toBe(1);
  });

  it("explains when a redo has to wait, as the server rules it", () => {
    expect(redoBlocked(snap(), slots[1])).toBeNull();
    expect(redoBlocked(snap({ pending_revision: 7 }), slots[1])).toBeNull(); // a latest redo supersedes it
    expect(redoBlocked(snap({ active: { revision: 7, stage: "render", kind: "continuation" } }), slots[1])).toMatch(/latest/);
    expect(redoBlocked(snap({ pending_revision: 7 }), slots[0])).toMatch(/earlier segment/);
    expect(redoBlocked(snap({}, "initializing"), slots[0])).toBe("The scene's opening is being made: redo a segment after it is published.");
    expect(redoBlocked(snap({}, "failed"), slots[0])).toBe("The scene's opening failed: start it again first.");
    expect(redoBlocked(null, slots[0])).toBe("The scene is still loading: redo a segment once it shows.");
  });

  it("lets a take be chosen during a pause, which makes a redo wait", () => {
    const paused = { ...snap(), renders_paused: "The starting image is made." };
    expect(redoBlocked(paused, slots[0])).toBe("The starting image is made. Wait for it to finish first.");
    expect(slots.map((slot) => takeLocked(paused, slot))).toEqual([false, false]);
    expect(slots.map((slot) => takeLocked({ ...paused, ...snap({ pending_revision: 7 }) }, slot))).toEqual([true, false]);
  });

  it("labels redos, takes and the pinned note", () => {
    expect(redoKind(rev(9, { redo: { mode: "body", slot: 3, position: 1, replaces: 3, replaces_bundle_id: "b3" } })))
      .toBe("Redo of segment 1 (start and end kept)");
    expect(redoKind(rev(5))).toBeNull();
    expect(takeLabel(slots[0].takes[1])).toBe("Take 2 (end kept)");
    expect(bodyNote({ body_experimental: true, body_note: "Ends stay.", tail_frames: 25 })).toBe("Experimental. Ends stay.");
    expect(bodyNote({ body_experimental: false, body_note: "Ends stay.", tail_frames: 25 })).toBe("Ends stay.");
    const other = { ...slots[0].takes[0], same_end: false, switchable: false };
    expect(switchNote(other, slots[0])).toMatch(/another frame/);
    expect(switchNote(slots[0].takes[0], slots[0])).toBeNull();
  });
});
