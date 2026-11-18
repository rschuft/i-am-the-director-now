import { describe, expect, it } from "vitest";
import {
  heldMedia,
  initialPlayback,
  looping,
  mediaKey,
  reducePlayback,
  showing,
  type PlaybackBundle,
  type PlaybackInput,
  type PlaybackState,
} from "./machine";

const PREVIEW = "/media/upload_0123456789abcdef/image.png";

function bundle(id: string, epoch = 1, withAction = true): PlaybackBundle {
  return {
    bundleId: id,
    epoch,
    revision: null,
    actionUrl: withAction ? `/media/${id}/action.mp4` : null,
    idleUrl: `/media/${id}/idle.mp4`,
  };
}

function run(...inputs: PlaybackInput[]): PlaybackState {
  return inputs.reduce(reducePlayback, initialPlayback);
}

describe("starting image and A0", () => {
  it("shows the upload as a still until the A0 idle is published, then loops the idle", () => {
    let s = run({ type: "epoch", epoch: 1, previewUrl: PREVIEW });
    expect(showing(s)).toBe("preview");
    expect(s.preview).toBe(PREVIEW);
    expect(heldMedia(s)).toEqual(["upload_0123456789abcdef/image.png"]);

    s = reducePlayback(s, { type: "published", bundle: bundle("a0", 1, false) });
    expect(showing(s)).toBe("idle");
    expect(s.preview).toBeNull();
    expect(s.current?.url).toBe("/media/a0/idle.mp4");
    expect(looping(s)).toBe(true);
    expect(heldMedia(s)).toEqual(["a0/idle.mp4"]);
  });

  it("plays a seeded opening's action first, then its idle", () => {
    let s = run({ type: "epoch", epoch: 1, previewUrl: PREVIEW }, { type: "published", bundle: bundle("open") });
    expect(showing(s)).toBe("action");
    expect(looping(s)).toBe(false);
    s = reducePlayback(s, { type: "ended", url: "/media/open/action.mp4" });
    expect(showing(s)).toBe("idle");
    expect(s.current?.url).toBe("/media/open/idle.mp4");
    expect(looping(s)).toBe(true);
  });
});

describe("actions are never cut", () => {
  const ready = run({ type: "epoch", epoch: 1, previewUrl: PREVIEW }, { type: "published", bundle: bundle("a0", 1, false) });

  it("an action published while the idle loops starts at the idle's seam", () => {
    let s = reducePlayback(ready, { type: "published", bundle: bundle("b1") });
    expect(showing(s)).toBe("idle"); // not switched mid-loop
    expect(looping(s)).toBe(false); // the element stops looping so the seam ends the cycle
    s = reducePlayback(s, { type: "ended", url: "/media/a0/idle.mp4" });
    expect(s.current?.role).toBe("action");
    expect(s.current?.bundle.bundleId).toBe("b1");
  });

  it("a bundle published during an action waits for the action and one idle cycle", () => {
    let s = reducePlayback(ready, { type: "published", bundle: bundle("b1") });
    s = reducePlayback(s, { type: "ended", url: "/media/a0/idle.mp4" });
    s = reducePlayback(s, { type: "published", bundle: bundle("b2") });
    expect(s.current?.url).toBe("/media/b1/action.mp4");
    expect(s.queue.map((b) => b.bundleId)).toEqual(["b2"]);
    expect(heldMedia(s)).toEqual(["b1/action.mp4", "b1/idle.mp4", "b2/action.mp4", "b2/idle.mp4"]);

    s = reducePlayback(s, { type: "ended", url: "/media/b1/action.mp4" });
    expect(s.current?.url).toBe("/media/b1/idle.mp4");
    expect(looping(s)).toBe(false);
    s = reducePlayback(s, { type: "ended", url: "/media/b1/idle.mp4" });
    expect(s.current?.url).toBe("/media/b2/action.mp4");
    s = reducePlayback(s, { type: "ended", url: "/media/b2/action.mp4" });
    expect(s.current?.url).toBe("/media/b2/idle.mp4");
    expect(looping(s)).toBe(true);
    expect(heldMedia(s)).toEqual(["b2/action.mp4", "b2/idle.mp4"]);
  });

  it("ignores an ended event of a segment no longer shown", () => {
    const s = reducePlayback(ready, { type: "ended", url: "/media/old/action.mp4" });
    expect(s).toBe(ready);
  });

  it("an idle ending with nothing queued restarts itself", () => {
    const s = reducePlayback(ready, { type: "ended", url: "/media/a0/idle.mp4" });
    expect(s.current).toBe(ready.current);
    expect(s.cycle).toBe(ready.cycle + 1);
  });

  it("does not queue a bundle twice", () => {
    const once = reducePlayback(ready, { type: "published", bundle: bundle("b1") });
    expect(reducePlayback(once, { type: "published", bundle: bundle("b1") })).toBe(once);
    expect(reducePlayback(ready, { type: "published", bundle: bundle("a0", 1, false) })).toBe(ready);
  });

  it("an unplayable action is skipped to its idle", () => {
    let s = reducePlayback(ready, { type: "published", bundle: bundle("b1") });
    s = reducePlayback(s, { type: "ended", url: "/media/a0/idle.mp4" });
    s = reducePlayback(s, { type: "failed", url: "/media/b1/action.mp4" });
    expect(s.current?.url).toBe("/media/b1/idle.mp4");
  });
});

describe("epochs, sync and reset", () => {
  it("a new starting image drops the old scene and queue", () => {
    let s = run(
      { type: "epoch", epoch: 1, previewUrl: PREVIEW },
      { type: "published", bundle: bundle("a0", 1, false) },
      { type: "published", bundle: bundle("b1") },
    );
    s = reducePlayback(s, { type: "epoch", epoch: 2, previewUrl: "/media/upload_ffffffffffffffff/image.png" });
    expect(showing(s)).toBe("preview");
    expect(s.queue).toEqual([]);
    // A late event of the old epoch changes nothing.
    expect(reducePlayback(s, { type: "published", bundle: bundle("late", 1) })).toBe(s);
  });

  it("a page load adopts the head idle loop without replaying its action", () => {
    const s = run({ type: "sync", epoch: 3, previewUrl: PREVIEW, head: bundle("h", 3) });
    expect(s.current?.url).toBe("/media/h/idle.mp4");
    expect(looping(s)).toBe(true);
  });

  it("a page load while initializing shows the starting image", () => {
    const s = run({ type: "sync", epoch: 3, previewUrl: PREVIEW, head: null });
    expect(showing(s)).toBe("preview");
  });

  it("a resync with an unseen head plays it like a publication; a seen head changes nothing", () => {
    const ready = run({ type: "sync", epoch: 3, previewUrl: null, head: bundle("h", 3) });
    expect(reducePlayback(ready, { type: "sync", epoch: 3, previewUrl: null, head: bundle("h", 3) })).toBe(ready);
    const s = reducePlayback(ready, { type: "sync", epoch: 3, previewUrl: null, head: bundle("missed", 3) });
    expect(s.current?.bundle.bundleId).toBe("h");
    expect(s.queue.map((b) => b.bundleId)).toEqual(["missed"]);
  });

  it("a server restart resets playback so lower epochs of the new launch are accepted", () => {
    let s = run({ type: "sync", epoch: 5, previewUrl: null, head: bundle("old", 5) });
    s = reducePlayback(s, { type: "reset" });
    expect(showing(s)).toBe("empty");
    s = reducePlayback(s, { type: "sync", epoch: 1, previewUrl: PREVIEW, head: null });
    expect(showing(s)).toBe("preview");
  });
});

describe("mediaKey", () => {
  it("maps media URLs to lease keys and rejects anything else", () => {
    expect(mediaKey("/media/abc_1/idle.mp4")).toBe("abc_1/idle.mp4");
    expect(mediaKey("/media/../x")).toBeNull();
    expect(mediaKey("https://example.com/media/a/b.mp4")).toBeNull();
    expect(mediaKey(null)).toBeNull();
  });
});
