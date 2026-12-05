import { describe, expect, it } from "vitest";
import type { QueueEntry, QueueView, RevisionView } from "./api";
import { interruptedNote } from "./crashRules";
import {
  clearedCurrent,
  clearedReason,
  clearedText,
  countText,
  entryPart,
  entryState,
  entryText,
  freshCleared,
  fullText,
  heldText,
  queuedNote,
  queueHasWork,
  sceneMark,
  stopHasWork,
  submittedNote,
} from "./queueRules";
import { queueNote } from "./Scenes";

function entry(place: number, patch: Partial<QueueEntry> = {}): QueueEntry {
  return { revision: 10 + place, place, instruction: `direction ${place}`, status: "queued", direct: false, part: null, redo: null, ...patch };
}

function view(patch: Partial<QueueView> = {}): QueueView {
  return { max: 8, count: 0, full: false, waiting: [], held: null, cleared: null, ...patch };
}

describe("the direction queue", () => {
  it("words each waiting direction with its place and state", () => {
    expect(entryState(entry(1))).toBe("next");
    expect(entryState(entry(1, { status: "directing" }))).toBe("directing");
    expect(entryState(entry(2))).toBe("waiting");
    expect(entryState(entry(2, { status: "directed", direct: true }))).toBe("waiting");
    expect(entryText(entry(1))).toBe("“direction 1”");
    expect(entryText(entry(1, { redo: { mode: "latest", slot: 4, position: 3 } }))).toBe("Redo of segment 3: “direction 1”");
    expect(entryPart(entry(2, { part: { direction: 11, index: 2, count: 3 } }))).toBe("part 2 of 3");
    expect(entryPart(entry(2))).toBeNull();
    expect(countText(view({ count: 3 }))).toBe("3 of 8 waiting");
  });

  it("is shown while something waits or a failed direction holds it", () => {
    expect(queueHasWork(null)).toBe(false);
    expect(queueHasWork(view())).toBe(false);
    expect(queueHasWork(view({ waiting: [entry(1)], count: 1 }))).toBe(true);
    expect(queueHasWork(view({ held: { revision: 9, instruction: "x", interrupted: false } }))).toBe(true);
  });

  it("offers Stop and sends it also when a restored queue waits only for a cut-off direction's re-run", () => {
    const wait = { text: "The direction waits for the director.", action: null, question: null };
    expect(stopHasWork(view(), null)).toBe(false);
    expect(stopHasWork(null, undefined)).toBe(false);
    expect(stopHasWork(view(), wait)).toBe(true); // nothing in line: the re-run is not in it
    expect(stopHasWork(view({ waiting: [entry(1)], count: 1 }), null)).toBe(true);
  });

  it("explains a full queue and keeps the words", () => {
    expect(fullText(view({ count: 7 }))).toBeNull();
    expect(fullText(view({ count: 8, full: true }))).toMatch(/^The queue is full \(8 waiting\)\. Your words stay in the box/);
  });

  it("says what the held direction does to the queue", () => {
    const held = { revision: 9, instruction: "pour the wine", interrupted: false };
    expect(heldText(view({ held, waiting: [entry(1), entry(2)], count: 2 }))).toBe(
      "“pour the wine” failed: 2 directions wait behind it. Retry it or remove it to go on.",
    );
    expect(heldText(view({ held: { ...held, interrupted: true }, waiting: [entry(1)], count: 1 }))).toBe(
      "“pour the wine” was interrupted again: 1 direction waits behind it. Retry it or remove it to go on.",
    );
    expect(heldText(view({ held, waiting: [], count: 0 }), true)).toBe(
      "“pour the wine” failed: nothing waits behind it. Remove it, or retry it later.",
    );
    expect(heldText(view())).toBeNull();
  });

  it("says how many waiting directions a clear took, once", () => {
    const cleared = { count: 3, reason: "stop", label: "Stop", revisions: [4, 5, 6], seq: 40 };
    expect(clearedText(cleared)).toBe("Cleared 3 waiting directions (Stop).");
    expect(clearedText({ ...cleared, count: 1 })).toBe("Cleared 1 waiting direction (Stop).");
    expect(clearedText({ ...cleared, reason: "delete" })).toBe("Cleared 3 waiting directions (the scene was deleted).");
    expect(clearedText({ ...cleared, reason: "new_scene" })).toBe("Cleared 3 waiting directions (a new scene started).");
    expect(clearedText({ ...cleared, reason: "other_scene" })).toBe(
      "Cleared 3 waiting directions (you went on with another scene).",
    ); // W83
    expect(clearedText({ ...cleared, reason: "opening_failed", count: 2 })).toBe("The opening failed: 2 waiting directions could not be made.");
    expect(clearedText({ ...cleared, count: 0 })).toBeNull();
    expect(freshCleared(view({ cleared }), 39)).toEqual(cleared);
    expect(freshCleared(view({ cleared }), 40)).toBeNull(); // shown or dismissed already
    expect(freshCleared(view({ cleared }), null)).toBeNull(); // before the page's first snapshot
  });

  it("drops the clear's notice once something waits again or the scene moves on (W53)", () => {
    const cleared = { count: 2, reason: "stop", label: "Stop", revisions: [3, 4], seq: 57 };
    const at = sceneMark(1, 2); // beat 1's segment was being made when Stop cleared the two waiting ones
    expect(at).toBe("1|2");
    expect(sceneMark(null, null)).toBe("|");
    expect(clearedCurrent(cleared, view({ cleared }), null, at)).toBe(true); // just cleared: shown at once
    expect(clearedCurrent(cleared, view({ cleared }), { seq: 57, scene: at }, at)).toBe(true); // nothing new yet
    // The segment being made is published: the scene moved on, the notice goes.
    expect(clearedCurrent(cleared, view({ cleared }), { seq: 57, scene: at }, sceneMark(1, 5))).toBe(false);
    // Another scene.
    expect(clearedCurrent(cleared, view({ cleared }), { seq: 57, scene: at }, sceneMark(2, null))).toBe(false);
    // Directions wait again: "Cleared" is no longer true.
    expect(clearedCurrent(cleared, view({ cleared, waiting: [entry(1)], count: 1 }), { seq: 57, scene: at }, at)).toBe(false);
    // A newer clear is shown, whatever the scene did before it.
    expect(clearedCurrent({ ...cleared, seq: 80 }, view(), { seq: 57, scene: at }, sceneMark(1, 9))).toBe(true);
    expect(clearedCurrent(null, view(), null, at)).toBe(false);
  });

  it("acknowledges a direction with its place in line", () => {
    expect(submittedNote(1, false, false)).toBe("Directing: it joins the scene as soon as it is ready.");
    expect(submittedNote(1, true, false)).toBe("Queued: it starts as soon as the opening is ready.");
    expect(submittedNote(2, false, false)).toBe("Queued #2: it is made after the direction before it.");
    expect(submittedNote(4, false, false)).toBe("Queued #4: it is made after the 3 directions before it.");
    expect(submittedNote(2, false, true)).toBe("Queued #2: it waits until the failed direction is retried or removed.");
    expect(submittedNote(null, false, false)).toBe("Directing: it joins the scene as soon as it is ready.");
  });

  it("says of a direction sent while a restored queue waits that it waits too, also when it is alone in line", () => {
    expect(submittedNote(1, false, false, true)).toBe("Queued #1: it waits with the queue, which says what for.");
    expect(submittedNote(3, false, true, true)).toBe("Queued #3: it waits until the failed direction is retried or removed.");
    expect(queuedNote(1, false, true)).toBe(true);
    expect(queuedNote(1, false, false)).toBe(false);
  });
});

// #148: every reason the server clears the queue for (``domain/coordinator_records.py`` CLEAR_REASONS; the page's map
// is checked against it in ``tests/unit/test_page_rules.py``).
const SERVER_REASONS = ["stop", "new_scene", "delete", "opening_failed", "other_scene"];

describe("why the queue let directions go", () => {
  const revision = (queue: RevisionView["queue"]): RevisionView => ({
    revision: 7, epoch: 1, kind: "continuation", status: "superseded", instruction: "direction 7", resolved_prompt: null,
    direction_mode: null, director_failure: null, error: null, media: null, queue,
  });

  it("words every reason the server sends, the same in the notice, the History and a cut-off direction's note", () => {
    const words = SERVER_REASONS.map(clearedReason);
    words.forEach((said, i) => expect(said, SERVER_REASONS[i]).not.toBe(SERVER_REASONS[i])); // never the raw reason
    expect(new Set(words).size).toBe(SERVER_REASONS.length);
    for (const reason of SERVER_REASONS) {
      const why = clearedReason(reason);
      expect(queueNote(revision({ cleared: reason }))).toBe(`Cleared from the queue (${why}) before it was made.`);
      expect(interruptedNote(revision({ cleared: reason, interrupted: "restart" }))).toContain(`cleared from the queue (${why})`);
      if (reason !== "opening_failed") {
        expect(clearedText({ count: 2, reason, label: "the server's label", revisions: [4, 5], seq: 1 })).toBe(`Cleared 2 waiting directions (${why}).`);
      }
    }
  });
});