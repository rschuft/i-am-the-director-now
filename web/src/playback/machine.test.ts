// Pure playback decisions (post-S13 E): which segment plays next, in each repeat mode.

import { describe, expect, it } from "vitest";
import {
  heldMedia,
  initialPlayback,
  mediaKey,
  nextSegment,
  position,
  reducePlayback,
  showing,
  type PlaybackInput,
  type PlaybackSegment,
  type PlaybackState,
  type RepeatMode,
} from "./machine";

function seg(id: string, epoch = 1): PlaybackSegment {
  return { bundleId: id, epoch, revision: null, url: `/media/${id}/action.fmp4`, duration: 12 };
}

function apply(state: PlaybackState, ...inputs: PlaybackInput[]): PlaybackState {
  return inputs.reduce(reducePlayback, state);
}

function scene(ids: string[], mode: RepeatMode = "scene"): PlaybackState {
  const base: PlaybackState = { ...initialPlayback, mode };
  return apply(base, { type: "epoch", epoch: 1, previewUrl: "/media/up/image.png" }, ...ids.map((id) => ({ type: "published", segment: seg(id) }) as const));
}

function play(state: PlaybackState, bundleId: string): PlaybackState {
  return reducePlayback(state, { type: "started", bundleId });
}

describe("what plays next", () => {
  it("starts with the first segment and keeps the still up until it is on screen", () => {
    const s = scene(["a", "b"]);
    expect(showing(s)).toBe("preview");
    expect(nextSegment(s)?.bundleId).toBe("a");
    const playing = play(s, "a");
    expect(showing(playing)).toBe("playing");
    expect(playing.preview).toBeNull();
    expect(position(playing)).toEqual({ index: 1, total: 2 });
  });

  it("Repeat scene plays through every segment and wraps to the first", () => {
    let s = play(scene(["a", "b", "c"]), "a");
    expect(nextSegment(s)?.bundleId).toBe("b");
    s = play(s, "b");
    expect(nextSegment(s)?.bundleId).toBe("c");
    s = play(s, "c");
    expect(nextSegment(s)?.bundleId).toBe("a"); // the wrap back to the start of the scene
    s = play(s, "a");
    expect(nextSegment(s)?.bundleId).toBe("b");
  });

  it("Repeat scene plays a segment published during the last pass when the pass reaches it", () => {
    let s = play(scene(["a", "b"]), "b");
    expect(nextSegment(s)?.bundleId).toBe("a"); // nothing newer: wrap
    s = reducePlayback(s, { type: "published", segment: seg("c") });
    expect(nextSegment(s)?.bundleId).toBe("c"); // the new one continues the pass instead
    s = play(s, "c");
    expect(nextSegment(s)?.bundleId).toBe("a");
  });

  it("Repeat scene does not jump ahead when a segment is published mid-scene", () => {
    let s = play(scene(["a", "b", "c"]), "a");
    s = reducePlayback(s, { type: "published", segment: seg("d") });
    expect(nextSegment(s)?.bundleId).toBe("b");
  });

  it("Repeat segment loops the segment on screen", () => {
    const s = play(scene(["a", "b", "c"], "segment"), "b");
    expect(nextSegment(s)?.bundleId).toBe("b");
    expect(nextSegment(play(s, "b"))?.bundleId).toBe("b");
  });

  it("Repeat segment finishes the pass, then advances to a new segment, which becomes the loop", () => {
    let s = play(scene(["a", "b"], "segment"), "b");
    s = reducePlayback(s, { type: "published", segment: seg("c") });
    expect(s.unplayed).toEqual(["c"]);
    expect(nextSegment(s)?.bundleId).toBe("c"); // after the current pass
    s = play(s, "c");
    expect(s.unplayed).toEqual([]);
    expect(nextSegment(s)?.bundleId).toBe("c"); // the new segment loops
  });

  it("Repeat segment plays several new segments in order, then loops the last", () => {
    let s = play(scene(["a"], "segment"), "a");
    s = apply(s, { type: "published", segment: seg("b") }, { type: "published", segment: seg("c") });
    expect(nextSegment(s)?.bundleId).toBe("b");
    s = play(s, "b");
    expect(nextSegment(s)?.bundleId).toBe("c");
    s = play(s, "c");
    expect(nextSegment(s)?.bundleId).toBe("c");
  });

  it("switching to Repeat segment loops what is on screen, whatever else exists", () => {
    let s = play(scene(["a", "b", "c"]), "a");
    s = reducePlayback(s, { type: "mode", mode: "segment" });
    expect(nextSegment(s)?.bundleId).toBe("a");
    s = reducePlayback(s, { type: "mode", mode: "scene" });
    expect(nextSegment(s)?.bundleId).toBe("b");
  });

  it("a mode switch forgets the segments that were waiting for the loop to end", () => {
    let s = play(scene(["a"], "segment"), "a");
    s = reducePlayback(s, { type: "published", segment: seg("b") });
    s = reducePlayback(s, { type: "mode", mode: "scene" });
    expect(s.unplayed).toEqual([]);
    expect(nextSegment(s)?.bundleId).toBe("b"); // Repeat scene still reaches it in order
  });

  it("a segment that cannot be played is skipped in both modes", () => {
    let s = play(scene(["a", "b", "c"]), "a");
    s = reducePlayback(s, { type: "failed", bundleId: "b" });
    expect(nextSegment(s)?.bundleId).toBe("c");
    s = play(s, "c");
    expect(nextSegment(s)?.bundleId).toBe("a");
    let looped = play(scene(["a"], "segment"), "a");
    looped = apply(looped, { type: "published", segment: seg("b") }, { type: "failed", bundleId: "b" });
    expect(looped.unplayed).toEqual([]);
    expect(nextSegment(looped)?.bundleId).toBe("a");
  });

  it("nothing plays until a segment exists", () => {
    const s = apply(initialPlayback, { type: "epoch", epoch: 1, previewUrl: "/media/up/image.png" });
    expect(nextSegment(s)).toBeNull();
    expect(showing(s)).toBe("preview");
    expect(showing(initialPlayback)).toBe("empty");
  });
});

describe("scene changes", () => {
  it("a new scene forgets the old one, keeps the mode and restarts the timeline", () => {
    const s = play(scene(["a", "b"], "segment"), "a");
    const next = reducePlayback(s, { type: "epoch", epoch: 2, previewUrl: "/media/up2/image.png" });
    expect(next.segments).toEqual([]);
    expect(next.current).toBeNull();
    expect(next.preview).toBe("/media/up2/image.png");
    expect(next.mode).toBe("segment");
    expect(next.generation).toBe(s.generation + 1);
  });

  it("a publication of an older scene is ignored; one of a newer scene starts it", () => {
    const s = play(scene(["a"]), "a");
    expect(reducePlayback(s, { type: "published", segment: seg("z", 0) })).toBe(s);
    const newer = reducePlayback(s, { type: "published", segment: seg("n", 2) });
    expect(newer.epoch).toBe(2);
    expect(newer.segments.map((x) => x.bundleId)).toEqual(["n"]);
    expect(newer.generation).toBe(s.generation + 1);
  });

  it("a duplicate publication changes nothing", () => {
    const s = scene(["a"]);
    expect(reducePlayback(s, { type: "published", segment: seg("a") })).toBe(s);
  });

  it("a page load adopts the whole scene and starts from its first segment", () => {
    const s = reducePlayback(initialPlayback, {
      type: "sync",
      epoch: 3,
      previewUrl: "/media/up/image.png",
      segments: [seg("a", 3), seg("b", 3), seg("c", 3)],
    });
    expect(s.epoch).toBe(3);
    expect(s.segments.map((x) => x.bundleId)).toEqual(["a", "b", "c"]);
    expect(nextSegment(s)?.bundleId).toBe("a");
    expect(showing(s)).toBe("preview");
  });

  it("a resync keeps playing and adds what it missed", () => {
    let s = play(scene(["a", "b"]), "b");
    s = reducePlayback(s, { type: "sync", epoch: 1, previewUrl: null, segments: [seg("a"), seg("b"), seg("c")] });
    expect(s.current).toBe("b");
    expect(s.segments.map((x) => x.bundleId)).toEqual(["a", "b", "c"]);
    expect(nextSegment(s)?.bundleId).toBe("c");
    expect(s.generation).toBe(0 + scene([]).generation);
  });

  it("a resync during Repeat segment treats a missed publication as new", () => {
    let s = play(scene(["a"], "segment"), "a");
    s = reducePlayback(s, { type: "sync", epoch: 1, previewUrl: null, segments: [seg("a"), seg("b")] });
    expect(nextSegment(s)?.bundleId).toBe("b");
  });

  it("a stale snapshot of an older scene is ignored", () => {
    const s = play(scene(["a"]), "a");
    expect(reducePlayback(s, { type: "sync", epoch: 0, previewUrl: null, segments: [] })).toBe(s);
  });

  it("a server restart forgets everything but the mode", () => {
    const s = play(scene(["a"], "segment"), "a");
    const reset = reducePlayback(s, { type: "reset" });
    expect(reset.segments).toEqual([]);
    expect(reset.current).toBeNull();
    expect(reset.mode).toBe("segment");
    expect(reset.generation).toBe(s.generation + 1);
  });
});

describe("leases", () => {
  it("hold the segment on screen and the one after it, or the preview before anything plays", () => {
    const waiting = scene(["a", "b"]);
    expect(heldMedia(waiting)).toEqual(["up/image.png", "a/action.mp4"]);
    const s = play(scene(["a", "b", "c"]), "a");
    expect(heldMedia(s)).toEqual(["a/action.mp4", "b/action.mp4"]);
    expect(mediaKey("/media/x/action.fmp4")).toBe("x/action.fmp4");
    expect(mediaKey("https://elsewhere/x")).toBeNull();
  });

  it("name a file by its id whether or not its URL carries the content tag (post-S13 MC1)", () => {
    expect(mediaKey("/media/upload_0123456789abcdef/0123456789abcdef/image.png")).toBe("upload_0123456789abcdef/image.png");
    expect(mediaKey("/media/e0001-r000001-opening/fedcba9876543210/action.fmp4")).toBe("e0001-r000001-opening/action.fmp4");
    expect(mediaKey("/media/x/NOT-A-TAG/action.fmp4")).toBeNull();
    const tagged = apply(initialPlayback, { type: "epoch", epoch: 1, previewUrl: "/media/up/0123456789abcdef/image.png" });
    expect(heldMedia(tagged)).toEqual(["up/image.png"]);
  });
});

describe("pause and play from here (post-S13 D7)", () => {
  it("pauses and resumes without changing what plays next", () => {
    const s = play(scene(["a", "b"]), "a");
    const paused = reducePlayback(s, { type: "pause", paused: true });
    expect(paused.paused).toBe(true);
    expect(nextSegment(paused)?.bundleId).toBe("b");
    expect(reducePlayback(paused, { type: "pause", paused: true })).toBe(paused); // idempotent
    const resumed = reducePlayback(paused, { type: "pause", paused: false });
    expect(resumed.paused).toBe(false);
    expect(resumed.generation).toBe(s.generation); // the same media timeline
  });

  it("plays from a chosen segment on a fresh timeline, then carries on in order", () => {
    let s = play(scene(["a", "b", "c", "d"]), "a");
    s = reducePlayback(s, { type: "pause", paused: true });
    const seek = reducePlayback(s, { type: "seek", bundleId: "c" });
    expect(seek.generation).toBe(s.generation + 1);
    expect(seek.current).toBeNull();
    expect(seek.paused).toBe(false); // playing from here plays
    expect(showing(seek)).toBe("playing"); // the picture stays up while the timeline restarts
    expect(position(seek)).toEqual({ index: 3, total: 4 });
    expect(nextSegment(seek)?.bundleId).toBe("c");
    s = play(seek, "c");
    expect(s.start).toBeNull();
    expect(nextSegment(s)?.bundleId).toBe("d");
    s = play(s, "d");
    expect(nextSegment(s)?.bundleId).toBe("a"); // Repeat scene wraps as before
  });

  it("Replay starts from the first playable segment; an unknown or failed segment is refused", () => {
    let s = play(scene(["a", "b", "c"]), "b");
    s = reducePlayback(s, { type: "failed", bundleId: "a" });
    const replay = reducePlayback(s, { type: "seek", bundleId: null });
    expect(nextSegment(replay)?.bundleId).toBe("b");
    expect(reducePlayback(s, { type: "seek", bundleId: "zzz" })).toBe(s);
    expect(reducePlayback(s, { type: "seek", bundleId: "a" })).toBe(s);
    expect(reducePlayback(initialPlayback, { type: "seek", bundleId: null })).toBe(initialPlayback);
  });

  it("Repeat segment loops the segment played from", () => {
    let s = scene(["a", "b", "c"], "segment");
    s = play(s, "a");
    s = reducePlayback(s, { type: "seek", bundleId: "b" });
    s = play(s, "b");
    expect(nextSegment(s)?.bundleId).toBe("b");
  });

  it("holds the segment played from and the one after it", () => {
    const s = reducePlayback(play(scene(["a", "b", "c"]), "a"), { type: "seek", bundleId: "b" });
    expect(heldMedia(s)).toEqual(["b/action.mp4"]);
    expect(heldMedia(play(s, "b"))).toEqual(["b/action.mp4", "c/action.mp4"]);
  });

  it("a new scene clears a pause and a pending play-from", () => {
    let s = reducePlayback(play(scene(["a", "b"]), "a"), { type: "pause", paused: true });
    s = reducePlayback(s, { type: "seek", bundleId: "b" });
    s = reducePlayback(s, { type: "pause", paused: true });
    const next = reducePlayback(s, { type: "epoch", epoch: 2, previewUrl: null });
    expect(next.paused).toBe(false);
    expect(next.start).toBeNull();
  });
});

describe("a segment's take replaced in place (post-S13 R1)", () => {
  it("keeps the timeline's order and plays the new take where the old one was", () => {
    const s = play(scene(["a", "b", "c"]), "a");
    const next = reducePlayback(s, { type: "replaced", old: "b", segment: seg("b2") });
    expect(next.segments.map((x) => x.bundleId)).toEqual(["a", "b2", "c"]);
    expect(nextSegment(next)?.bundleId).toBe("b2");
  });

  it("lets the segment on screen finish and carries on after its new take", () => {
    const s = play(scene(["a", "b", "c"]), "b");
    const next = reducePlayback(s, { type: "replaced", old: "b", segment: seg("b2") });
    expect(next.current).toBe("b2");
    expect(nextSegment(next)?.bundleId).toBe("c");
  });

  it("ignores another scene's take and a take it already has", () => {
    const s = play(scene(["a", "b"]), "a");
    expect(reducePlayback(s, { type: "replaced", old: "b", segment: seg("x", 2) })).toBe(s);
    expect(reducePlayback(s, { type: "replaced", old: "zz", segment: seg("x") })).toBe(s);
    expect(reducePlayback(s, { type: "replaced", old: "b", segment: seg("a") })).toBe(s);
  });
});
