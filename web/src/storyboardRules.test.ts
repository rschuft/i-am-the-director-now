import { describe, expect, it } from "vitest";

import type { RevisionView, StateSnapshot } from "./api";
import type { BeatState, BeatView, StoryboardView } from "./apiStoryboard";
import {
  CARD_TOO_SMALL,
  SLOW_NOTE,
  beatActions,
  beatCount,
  beatLine,
  beatSlot,
  boardStatus,
  clearBlocked,
  composerBlocked,
  deleteBlocked,
  durationText,
  endNote,
  historyPlace,
  makeVideoBlocked,
  makeVideoConfirm,
  makeVideoLabel,
  undoneToSend,
  makeVideoReady,
  staleText,
  storyboardRefreshKey,
} from "./storyboardRules";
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
    end: null,
    pictures: [],
    picture: null,
    starts_from: { label: null, url: null, beat: null },
    stale: null,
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
    suggest: true,
    next_starts_from: { label: null, url: null, beat: null },
    deleted: null,
    pictures_available: null,
    describes: true,
    video_estimate: null,
    ...extra,
  };
}

const kf = (id: string) => ({ id, source: "edit" as const, source_label: "edited", sha256: "x", width: 768, height: 448, url: `/k/${id}`, made: {} });
const making = { state: "making" as const, after: null, loading: false, error: null };
const view0 = board([], { video_estimate: { seconds_per_10s: 40 } });

describe("a beat card's actions", () => {
  it("lets a waiting beat be edited or removed until it starts, never a beat being made", () => {
    const beats = [beat(1, "done"), beat(2, "rendering"), beat(3, "queued"), beat(4, "draft"), beat(5, "draft")];
    expect(beatActions(beats, 1, "scene", false)).toMatchObject({ edit: false, remove: false, renderFromHere: false, picture: false });
    expect(beatActions(beats, 2, "scene", false)).toMatchObject({ edit: true, remove: true, earlier: false, later: false, picture: false });
    expect(beatActions(beats, 0, "scene", false)).toMatchObject({ edit: false, remove: true, renderFromHere: true, picture: false });
    expect(beatActions(beats, 3, "scene", false)).toMatchObject({ picture: true });
  });

  it("moves drafts past drafts only", () => {
    const beats = [beat(1, "done"), beat(2, "draft"), beat(3, "failed"), beat(4, "queued")];
    expect(beatActions(beats, 1, "scene", false)).toMatchObject({ earlier: false, later: true });
    expect(beatActions(beats, 2, "scene", false)).toMatchObject({ earlier: true, later: false });
  });

  it("keeps the opening on its way and offers Make the video from here only for the current scene", () => {
    const beats = [beat(1, "queued", { opening: true }), beat(2, "draft")];
    expect(beatActions(beats, 0, "scene", false)).toMatchObject({ edit: false, remove: false });
    expect(beatActions(beats, 1, "new", true)).toMatchObject({ renderFromHere: false, duplicate: false });
  });
});

describe("Make the video", () => {
  it("counts the beats it sends and says the video model", () => {
    expect(makeVideoLabel(board([beat(1, "done"), beat(2, "draft"), beat(3, "failed")]))).toBe("Make the video (2 beats)");
    expect(makeVideoLabel(board([beat(1, "draft")], { scope: "new" }))).toBe("Make the video (1 beat)");
    expect(makeVideoLabel(board([]))).toBe("Make the video");
  });

  it("says why it cannot run: the specific fact and what to do", () => {
    expect(makeVideoBlocked(board([]))).toBe("Write the first beat first.");
    expect(makeVideoBlocked(board([beat(1, "draft")], { scope: "new" }))).toBe("Choose the starting picture first.");
    expect(makeVideoBlocked(board([beat(1, "draft", { text: " " })]))).toBe("Beat 1 has no words yet: write what happens.");
    expect(makeVideoBlocked(board([beat(1, "done")]))).toBe("Every beat's video is made: write a new beat to continue.");
    expect(makeVideoBlocked(board([beat(1, "done"), beat(2, "queued")]))).toBe(
      "Beat 2 is already on its way to the video model: wait for it, or Stop the queue to change the beats that wait.",
    );
    expect(makeVideoBlocked(board([beat(1, "done"), beat(2, "rendering"), beat(3, "queued")]))).toBe(
      "Beat 2 is already on its way to the video model: wait for it, or Stop the queue to change the beats that wait.",
    );
    expect(makeVideoBlocked(board([beat(1, "done"), beat(2, "rendering")]))).toBe("Beat 2's video is being made: wait for it.");
    expect(makeVideoBlocked(board([beat(1, "draft", { picture: making })]))).toBe("Beat 1's end picture is being made: wait for it.");
    // W86 (ruling C1) changed this on purpose: an undone end picture (another size, gone, ...) no longer holds Make
    // the video back: the confirmation names it.
    expect(makeVideoBlocked(board([beat(1, "draft", { keyframe_other_size: true, undone: "file" })]))).toBeNull();
    expect(makeVideoBlocked(board([beat(1, "draft")], { can_render: false }))).toContain("opening failed");
    expect(makeVideoBlocked(board([beat(1, "draft"), beat(2, "queued")]))).toBeNull();
  });

  it("is the primary action once every beat it sends has its end picture", () => {
    expect(makeVideoReady(board([beat(1, "draft", { keyframe: kf("k_1") }), beat(2, "draft")]))).toBe(false);
    expect(makeVideoReady(board([beat(1, "draft", { keyframe: kf("k_1") }), beat(2, "draft", { keyframe: kf("k_2") })]))).toBe(true);
  });

  it("confirms what starts and about how long it takes", () => {
    const view = board([beat(1, "draft", { keyframe: kf("k_1") }), beat(2, "draft", { keyframe: kf("k_2") }), beat(3, "draft")], {
      video_estimate: { seconds_per_10s: 25 },
    });
    expect(makeVideoConfirm(view)).toBe(
      "Make the video of beats 1–3, in order? The video model takes about 25 s per 10 s of video on this PC. Beat 3 has no end picture: the video ends wherever the video model takes it.",
    );
    expect(makeVideoConfirm(board([beat(1, "done"), beat(2, "draft", { keyframe: kf("k") })]), 2)).toBe("Make the video of beat 2, in order?");
  });

  it("names the beats whose end picture is undone, for every reason, and lets the user go on without it (W86, C1)", () => {
    const go = "go back to remake";
    for (const undone of ["unfinished", "file", "source"] as const) {
      const view = board([beat(1, "draft", { keyframe: kf("k_1") }), beat(2, "draft", { keyframe: null, undone })]);
      expect(makeVideoBlocked(view)).toBeNull();
      expect(undoneToSend(view)).toEqual([2]);
      expect(makeVideoConfirm(view)).toBe(
        `Make the video of beats 1–2, in order? Beat 2's end picture is not done: ${go} it, or make the video without it.`,
      );
    }
    const two = board([beat(1, "draft", { undone: "source", keyframe: kf("k_1") }), beat(2, "draft", { keyframe: null }), beat(3, "draft", { undone: "file" })]);
    expect(makeVideoConfirm(two)).toBe(
      `Make the video of beats 1–3, in order? Beat 2 has no end picture: the video ends wherever the video model takes it. The end pictures of beats 1 and 3 are not done: ${go} them, or make the video without them.`,
    );
    expect(undoneToSend(two, 3)).toEqual([3]);
    expect(undoneToSend(board([beat(1, "draft", { keyframe: kf("k_1") })]))).toEqual([]);
    expect(durationText(150)).toBe("2.5 min");
    expect(durationText(40)).toBe("40 s");
  });
});

describe("a beat card's status line", () => {
  it("says what is happening to the beat now, specifically", () => {
    expect(beatLine(beat(2, "draft", { picture: { ...making, state: "waiting", after: 1 } }), view0)?.text).toBe("Waits for beat 1's end picture.");
    expect(beatLine(beat(1, "draft", { picture: { ...making, state: "describing" } }), view0)?.text).toBe("The director is writing how this beat ends…");
    expect(beatLine(beat(1, "draft", { picture: { ...making, loading: true } }), view0)?.text).toBe("Loading the image model: the first end picture takes longer than the next ones.");
    expect(beatLine(beat(1, "draft", { picture: making }), view0)?.text).toBe("Making the end picture…");
    // W51: a small card loads the image model offloaded: the line says it takes longer (not the loading estimate)
    expect(beatLine(beat(1, "draft", { picture: { ...making, slow: true } }), view0)?.text).toBe(SLOW_NOTE);
    expect(beatLine(beat(1, "draft", { picture: { ...making, slow: true, swapped: true, unloading: true } }), view0)?.text).toBe(
      "Unloading the video model for this picture; it loads again for the next segment…",
    );
    expect(beatLine(beat(1, "draft", { picture: { ...making, loading: true, swapped: true } }), view0)?.text).toBe(
      "Loading the image model: the first end picture takes longer than the next ones. The video model is unloaded for it and loads again for the next segment.",
    );
    expect(beatLine(beat(1, "draft", { picture: { ...making, slow: true, loading: true } }), view0)?.text).toBe(
      "Making the end picture (this card is small, so it takes longer)…",
    );
    expect(beatLine(beat(1, "queued"), view0)?.text).toBe("In the video queue.");
    expect(beatLine(beat(1, "rendering", { revision: 4 }), view0, { revision: 4, fill: 0.5 })?.text).toBe("Video being made: about 20 s left.");
    expect(beatLine(beat(1, "rendering", { revision: 4 }), view0, { revision: 4, fill: 0.1, loading: true })?.text).toContain("loading");
    expect(beatLine(beat(1, "done"), view0)?.text).toBe("Video made.");
  });

  it("offers the control that fixes what it reports, and says nothing when nothing needs saying", () => {
    expect(beatLine(beat(1, "draft", { picture: { ...making, state: "failed", error: "out of memory" } }), view0)).toMatchObject({ action: "retry", tone: "error" });
    // W48b2: a card too small for the image model: the fact and the upload, never a Try again that cannot work
    const small = "this graphics card has 8.0 GB of memory, and changing a picture with the image model needs about 12 GB; upload a picture instead";
    expect(beatLine(beat(1, "draft", { keyframe: kf("k"), picture: { ...making, state: "failed", error: small, error_code: CARD_TOO_SMALL } }), view0)).toEqual({
      text: "This graphics card has 8.0 GB of memory, and changing a picture with the image model needs about 12 GB; upload a picture instead.",
      tone: "error",
      action: "upload",
    });
    expect(beatLine(beat(2, "draft", { keyframe: kf("k"), stale: { beat: 1, source: "beat", from_beat: 1, from_start: false } }), view0)).toMatchObject({
      text: "Made from beat 1's earlier end picture: remake it, or keep it.",
      action: "remake",
    });
    const stale = (s: Partial<NonNullable<BeatView["stale"]>>) => ({ beat: 2, source: "beat" as const, from_beat: null, from_start: false, ...s });
    expect(staleText(stale({ from_beat: 1 }))).toBe("Made from beat 1's end picture, but it follows beat 2 now"); // a beat inserted
    expect(staleText(stale({ from_start: true }))).toBe("Made from the starting picture, but it follows beat 2 now");
    expect(staleText(stale({ beat: null, source: "start", from_beat: 1 }))).toBe("Made from beat 1's end picture, but it follows the starting picture now");
    expect(staleText(stale({ beat: null, source: "start" }))).toBe("Made from an earlier starting picture");
    expect(staleText(stale({ beat: null, source: "gone" }))).toBe("Made from a picture that is no longer in the storyboard");
    expect(beatLine(beat(1, "draft"), view0)).toMatchObject({ action: "make" });
    expect(beatLine(beat(1, "draft", { keyframe: kf("k") }), view0)).toBeNull();
    expect(beatLine(beat(1, "draft", { text: "" }), view0)?.text).toContain("No words yet");
  });

  it("says who wrote Ends on when it is not the director or the user", () => {
    const end = { text: "x", origin: "words" as const, failure: null, current: true };
    expect(endNote(beat(1, "draft", { end }))).toBe("Director off: your words describe the end picture.");
    expect(endNote(beat(1, "draft", { end: { ...end, failure: "timeout" } }))).toContain("(timeout)");
    expect(endNote(beat(1, "draft", { end: { ...end, origin: "director" } }))).toBeNull();
    expect(endNote(beat(1, "draft", { end: { ...end, origin: "director", current: false } }))).toContain("earlier words");
  });

  it("places the picture history", () => {
    const pictures = [{ ...kf("a"), current: false }, { ...kf("b"), current: true }, { ...kf("c"), current: false }];
    expect(historyPlace(beat(1, "draft", { pictures }))).toEqual({ at: 2, of: 3 });
    expect(historyPlace(beat(1, "draft", { pictures: pictures.slice(0, 1) }))).toBeNull();
  });
});

describe("the panel's status line", () => {
  it("states the one fact that matters now, or nothing", () => {
    expect(boardStatus(board([beat(1, "draft", { picture: making }), beat(2, "draft", { picture: { ...making, state: "waiting", after: 1 } })]))).toBe(
      "Beat 1's end picture is being made; beat 2's waits.",
    );
    expect(boardStatus(board([beat(1, "done"), beat(2, "rendering"), beat(3, "queued")]))).toBe("Beat 2's video is being made; beat 3 waits.");
    expect(boardStatus(board([beat(1, "queued"), beat(2, "queued")]))).toBe("Beats 1–2 wait in the video queue.");
    expect(boardStatus(board([beat(1, "done"), beat(2, "done")]))).toBe("Every beat's video is made: write a new beat to continue the story.");
    expect(boardStatus(board([beat(1, "draft", { keyframe: kf("k") })]))).toBeNull();
    expect(beatCount(board([beat(1, "draft")]))).toBe("1/8 beats");
    expect(composerBlocked(board([beat(1, "draft")], { scope: "new" }))).toContain("Choose a starting image");
    expect(composerBlocked(board([1, 2, 3, 4, 5, 6, 7, 8].map((n) => beat(n, "draft"))))).toContain("at most 8");
  });

  it("never lists every state", () => {
    const lines: (string | null)[] = [];
    for (const state of ["draft", "queued", "rendering", "done", "failed"] as BeatState[]) {
      const view = board([beat(1, state), beat(2, "draft")]);
      lines.push(boardStatus(view), makeVideoBlocked(view), beatLine(view.beats[0], view0)?.text ?? null);
    }
    for (const line of lines) expect(line ?? "", String(line)).not.toMatch(/waiting, being made or done|draft, queued|queued, rendering/i);
  });
});

describe("a beat whose video failed", () => {
  // What the page knows of the scene: its failed directions, what waits, and which one holds the queue.
  const failed = (revision: number, extra: Partial<RevisionView> = {}) =>
    ({ revision, epoch: 1, kind: "continuation", status: "failed", instruction: `direction ${revision}`, queue: null, ...extra }) as RevisionView;
  const scene = (revisions: RevisionView[], queue: { count?: number; held?: number } = {}) =>
    ({
      epoch: 1,
      epoch_status: "ready",
      revisions,
      queue: {
        max: 8,
        count: queue.count ?? 0,
        full: queue.count === 8,
        waiting: Array.from({ length: queue.count ?? 0 }, (_, i) => ({ revision: 100 + i })),
        held: queue.held === undefined ? null : { revision: queue.held, instruction: "x", interrupted: false },
        cleared: null,
      },
    }) as unknown as StateSnapshot;
  const IN_QUEUE = "Retry it in the queue. To change it instead, press Stop there, then change the beat and make the video again.";
  const IN_HISTORY = "Retry it in History, or change the beat and make the video again.";
  const AGAIN = "Make the video again (you can change the beat first).";
  const NO_ROOM = "The queue has too little room now: remove directions there, then make the video again.";
  const START_AGAIN = "Press Start again: it makes the opening again, as a new scene.";
  /** The card's line and the status line for ``view``'s failed beat (the first one). */
  const says = (view: StoryboardView, snapshot: StateSnapshot | null) => {
    const beat_ = view.beats.find((b) => b.state === "failed")!;
    return [beatLine(beat_, view, null, snapshot)?.text, boardStatus(view, snapshot)];
  };
  const both = (step: string, n = 1) => [`The video failed: boom. ${step}`, `Beat ${n}'s video failed. ${step}`];
  const one = (extra: Partial<BeatView> = {}) => board([beat(1, "failed", { revision: 5, note: "boom", ...extra })]);

  it("names the queue's Retry while it holds the queue, also in the status line while later beats wait", () => {
    const held = board([beat(1, "done"), beat(2, "failed", { revision: 5, note: "boom" }), beat(3, "queued", { revision: 6 })]);
    expect(says(held, scene([failed(5)], { count: 1, held: 5 }))).toEqual(both(IN_QUEUE, 2));
    expect(says(one(), scene([failed(5)], { count: 2, held: 5 }))).toEqual(both(IN_QUEUE)); // typed directions wait
  });

  it("names History's Retry when nothing waits", () => {
    expect(says(one(), scene([failed(5)]))).toEqual(both(IN_HISTORY));
    expect(says(one(), scene([failed(4), failed(5)]))).toEqual(both(IN_HISTORY));
  });

  it("names no Retry where none is offered: other directions wait, another one holds the queue, or it is not known", () => {
    expect(says(one(), scene([failed(5)], { count: 1 }))).toEqual(both(AGAIN));
    expect(says(one(), scene([failed(5), failed(7)], { count: 1, held: 7 }))).toEqual(both(AGAIN));
    expect(says(one(), scene([]))).toEqual(both(AGAIN)); // no longer among the page's newest records
    expect(says(one(), null)).toEqual(both(AGAIN));
    expect(says(one(), scene([failed(5, { queue: { retried_by: 8 } } as Partial<RevisionView>)]))).toEqual(both(AGAIN));
  });

  it("says to make room first when the queue has too little for the beats Make the video sends", () => {
    expect(says(one(), scene([failed(5)], { count: 8 }))).toEqual(both(NO_ROOM));
    expect(says(one(), scene([failed(5)], { count: 7 }))).toEqual(both(AGAIN)); // just enough
    const two = board([beat(1, "failed", { revision: 5, note: "boom" }), beat(2, "draft")]);
    expect(says(two, scene([failed(5)], { count: 7 }))).toEqual(both(NO_ROOM));
    expect(says(two, scene([failed(5)], { count: 6 }))).toEqual(both(AGAIN));
  });

  it("does not name Make the video while something else keeps it greyed out: it says what that is, or only the Retry", () => {
    const empty = board([beat(1, "failed", { revision: 5, note: "boom" }), beat(2, "draft", { text: " " })]);
    expect(makeVideoBlocked(empty)).toBe("Beat 2 has no words yet: write what happens.");
    expect(says(empty, scene([failed(5)], { count: 1 }))).toEqual(both("Beat 2 has no words yet: write what happens. Then make the video again."));
    expect(says(empty, scene([failed(5)]))).toEqual(both("Retry it in History."));
    expect(says(empty, scene([failed(5)], { count: 1, held: 5 }))).toEqual(both("Retry it in the queue."));
    // W86 (ruling C1) changed this on purpose: an undone end picture keeps nothing greyed out.
    const gone = one({ keyframe_missing: true, undone: "file" });
    expect(says(gone, null)).toEqual(both("Make the video again (you can change the beat first)."));
  });

  it("names Start again for a failed opening and the beats behind it, whatever the page knows by then", () => {
    const opening = board(
      [beat(1, "failed", { revision: 5, note: "boom", opening: true }), beat(2, "failed", { revision: 6, note: "boom" })],
      { can_render: false },
    );
    for (const snapshot of [null, scene([failed(5, { kind: "seeded_opening" }), failed(6)]), scene([failed(6)], { count: 1, held: 6 })]) {
      expect(says(opening, snapshot)).toEqual(both(START_AGAIN));
      expect(beatLine(opening.beats[1], opening, null, snapshot)?.text).toBe(both(START_AGAIN)[0]);
    }
  });

  it("names exactly the beats Start again makes, as the server says", () => {
    const at = (start_again: number[]) =>
      says(board([beat(1, "failed", { revision: 5, note: "boom", opening: true })], { can_render: false, start_again }), null);
    expect(at([1, 2, 3])).toEqual(both("Press Start again: it makes beats 1–3 again, as a new scene."));
    expect(at([1])).toEqual(both("Press Start again: it makes beat 1 again, as a new scene."));
    expect(at([])).toEqual(both(START_AGAIN));
  });

  describe("while a training or a starting image holds the GPU", () => {
    const TRAINING = "Rendering is paused while Mira's LoRA trains (about 30 min); new segments start after it.";
    const WAIT = `${TRAINING} Wait for it to finish first.`;
    const hold = (snapshot: StateSnapshot, paused: string | null = TRAINING) => ({ ...snapshot, renders_paused: paused });
    const FORBIDDEN = /Retry|retry|Make the|make the|\bmake it|Start again|Remake it|try again/;

    it("says only what failed, and names no Retry, Make the video or Start again (the pause line says to wait)", () => {
      const opening = board([beat(1, "failed", { revision: 5, note: "boom", opening: true })], { can_render: false });
      const empty = board([beat(1, "failed", { revision: 5, note: "boom" }), beat(2, "draft", { text: " " })]);
      const cases: [StoryboardView, StateSnapshot][] = [
        [one(), scene([failed(5)], { count: 1, held: 5 })],
        [one(), scene([failed(5)])],
        [one(), scene([failed(5)], { count: 1 })],
        [one(), scene([failed(5)], { count: 8 })],
        [empty, scene([failed(5)], { count: 1 })],
        [opening, scene([failed(5, { kind: "seeded_opening" })])],
      ];
      for (const [view, snapshot] of cases) {
        expect(says(view, hold(snapshot))).toEqual(["The video failed: boom.", "Beat 1's video failed."]);
        expect(says(view, hold(snapshot, null))).toEqual(says(view, snapshot)); // and the usual steps once it is done
        expect(says(view, snapshot).join()).not.toContain("paused");
      }
    });

    it("does so for the end pictures too, and keeps what can still be done", () => {
      const snapshot = hold(scene([]));
      const stale = { beat: null, source: "start", from_beat: null, from_start: true } as unknown as NonNullable<BeatView["stale"]>;
      const note = "Not sent to the video model: its end picture is gone.";
      const picture = { state: "failed", error: "the disk is full", after: null } as unknown as BeatView["picture"];
      const line = (extra: Partial<BeatView>) => {
        const view = board([beat(1, "draft", extra)]);
        return [beatLine(view.beats[0], view, null, snapshot)?.text ?? "", boardStatus(view, snapshot) ?? ""];
      };
      expect(line({ picture })).toEqual(["The end picture failed: the disk is full.", "Beat 1's end picture failed."]);
      const again = { state: "failed", error: "it could not be made; try again, and restart the app if it fails again", after: null };
      expect(line({ picture: again as unknown as BeatView["picture"] })[0]).toBe("The end picture failed: it could not be made.");
      expect(line({ keyframe: null })[0]).toBe("No end picture.");
      // W86 changed this on purpose: one undone line for every reason (W66's gone / another size lines are gone).
      expect(line({ keyframe: null, undone: "file" })[0]).toBe("Its end picture's file is missing or changed.");
      expect(line({ undone: "source" })[0]).toBe("Its end picture was made from a picture that is gone.");
      expect(line({ keyframe: null, undone: "unfinished" })[0]).toBe("Its end picture was not finished.");
      expect(line({ note, keyframe_missing: true })[0]).toBe(note);
      const before = "Not sent to the video model: beat 1 comes before it.";
      expect(line({ note: before })[0]).toBe(before);
      const [card, status] = line({ stale });
      expect(card).toBe("Made from an earlier starting picture: keep it, or remake it later."); // Keep it works
      expect(status).toContain("keep it on its card, or remake it later.");
      const none = { state: "failed", error: null, after: null } as unknown as BeatView["picture"];
      for (const extra of [{ picture }, { picture: none }, { keyframe: null }, { undone: "file" as const }, { note, keyframe_missing: true }, { stale }]) {
        expect(line(extra).join()).not.toContain("paused");
        expect(line(extra).join(" ").replaceAll("Not sent to the video model", "")).not.toMatch(FORBIDDEN);
      }
    });

    it("keeps Make the video greyed out with that reason, except while there is no beat to send", () => {
      const ready = board([beat(1, "draft")]);
      expect(makeVideoBlocked(ready)).toBeNull();
      expect([makeVideoBlocked(ready, TRAINING), makeVideoReady(ready, TRAINING)]).toEqual([WAIT, false]);
      expect(makeVideoBlocked(board([]), TRAINING)).toBe("Write the first beat first.");
    });
  });

  it("offers Remake for an undone end picture, and says why a beat was not sent", () => {
    // W86 changed this on purpose: W66 held back a beat whose end picture was gone; now one rule for every undone
    // reason: its card offers Remake (a new seed, with the image model chosen now), and the video can go without it.
    const gone = board([beat(1, "draft", { keyframe: null, keyframe_missing: true, undone: "file" })]);
    expect(beatLine(gone.beats[0], gone)).toEqual({
      text: "Its end picture's file is missing or changed: remake it, or the video ends wherever the video model takes it.",
      tone: "error",
      action: "undone",
    });
    const stale = { beat: null, source: "start", from_beat: null, from_start: true } as unknown as NonNullable<BeatView["stale"]>;
    const both = board([beat(1, "draft", { undone: "source", stale })]);
    expect(beatLine(both.beats[0], both)?.action).toBe("undone"); // undone wins over the W44 mark
    const other = board([beat(1, "draft", { note: "Not sent to the video model: beat 1 comes before it." })]);
    expect(beatLine(other.beats[0], other)?.text).toBe(
      "Not sent to the video model: beat 1 comes before it. Make the video again when the story is ready.",
    );
  });

  it("is the same for a render that ran out of memory, after what may help", () => {
    const OOM = { note: "The GPU ran out of memory.", out_of_memory: true };
    const help = "The GPU ran out of memory. Close other programs that use the GPU.";
    const texts = [scene([failed(5)], { count: 1, held: 5 }), scene([failed(5)]), scene([failed(5)], { count: 1 })].map((s) => says(one(OOM), s));
    expect(texts.map(([card]) => card?.startsWith(`The video failed. ${help} A lower Longest segment`))).toEqual([true, true, true]);
    expect(texts.map(([card, status], i) => [card?.endsWith(` ${[IN_QUEUE, IN_HISTORY, AGAIN][i]}`), status])).toEqual(
      [IN_QUEUE, IN_HISTORY, AGAIN].map((step) => [true, `Beat 1's video failed. ${step}`]),
    );
    const [card] = says(board([beat(1, "failed", { revision: 5, opening: true, ...OOM })], { can_render: false }), null);
    expect(card?.startsWith(`The video failed. ${help} In Settings > General,`)).toBe(true);
    expect(card?.endsWith(` ${START_AGAIN}`)).toBe(true);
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
    expect(shownTips(["models-lora-off", "length-continuation"], true)).toEqual([tipText("models-lora-off"), tipText("length-continuation")]);
    expect(shownTips(["models-lora-off"], false)).toEqual([]);
    expect(tipText("keyframe-movement")).toContain("how the people move");
    expect(tipText("length-continuation")).toContain("19 s");
    expect(tipText("size-speed")).toContain("need more GPU memory");
    expect(tipText("length-cost")).toContain("may need more GPU memory");
  });

  it("find a made beat's segment for its card's Redo (W47s)", () => {
    const take = (revision: number, active: boolean) => ({ revision, take: 1, bundle_id: `b${revision}`, instruction: `t${revision}`, redo: null, active, same_end: true, switchable: false });
    const slots = [
      { slot: 1, position: 1, latest: false, active: 1, takes: [take(1, true)] },
      { slot: 2, position: 2, latest: true, active: 5, takes: [take(2, false), take(5, true)] }, // redone once
    ];
    expect(beatSlot(beat(2, "done", { revision: 2 }), slots)?.position).toBe(2);
    expect(beatSlot(beat(1, "done", { revision: 1 }), slots)?.position).toBe(1);
    expect(beatSlot(beat(3, "done", { revision: 9 }), slots)).toBeNull(); // not listed (an image-only opening)
    expect(beatSlot(beat(2, "queued", { revision: 2 }), slots)).toBeNull(); // only a made beat is redone
    expect(beatSlot(beat(2, "done", { revision: 2 }), undefined)).toBeNull();
  });

  it("say why Delete and Clear the storyboard are greyed out, and what to do (W47s)", () => {
    expect(deleteBlocked(beat(2, "rendering"))).toBe("Its video is being made: delete the beat when its video is made.");
    expect(deleteBlocked(beat(1, "queued", { opening: true }))).toBe("It opens the scene and is on its way to the video model: delete it when its video is made.");
    expect(deleteBlocked(beat(2, "queued"))).toBeNull(); // it can be deleted (it leaves the queue)
    expect(deleteBlocked(beat(2, "done"))).toBeNull();
    expect(clearBlocked(board([beat(1, "done"), beat(2, "rendering"), beat(3, "queued")]))).toBe(
      "Beat 2 is on its way to the video model: clear the storyboard when its video is made.",
    );
    expect(clearBlocked(board([beat(1, "done"), beat(2, "draft")]))).toBeNull();
  });

  it("use one term for the end picture and name actions by what they start (W44)", () => {
    for (const id of ["keyframe-movement", "keyframe-last-moment", "keyframe-preview", "storyboard-keyframes-first", "storyboard-one-movement"] as const) {
      expect(tipText(id), id).not.toMatch(/keyframe|Render all/);
    }
  });
});
