import { describe, expect, it } from "vitest";
import {
  heldMedia,
  initialPlayback,
  looping,
  mediaKey,
  reducePlayback,
  showing,
  standby,
  switchReady,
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

function from(state: PlaybackState, ...inputs: PlaybackInput[]): PlaybackState {
  return inputs.reduce(reducePlayback, state);
}

/** The standby element reports ``url`` ready, then the active element ends ``ending``. */
function play(state: PlaybackState, url: string, ending: string): PlaybackState {
  expect(standby(state)?.url).toBe(url);
  const ready = reducePlayback(state, { type: "ready", url });
  const next = reducePlayback(ready, { type: "ended", url: ending });
  expect(next.current?.url).toBe(url);
  return next;
}

describe("starting image and A0", () => {
  it("shows the upload as a still until the A0 idle is published, then loops the idle", () => {
    let s = run({ type: "epoch", epoch: 1, previewUrl: PREVIEW });
    expect(showing(s)).toBe("preview");
    expect(s.preview).toBe(PREVIEW);
    expect(heldMedia(s)).toEqual(["upload_0123456789abcdef/image.png"]);

    s = reducePlayback(s, { type: "published", bundle: bundle("a0", 1, false) });
    expect(showing(s)).toBe("preview"); // the still stays while the idle preloads
    expect(standby(s)?.url).toBe("/media/a0/idle.mp4");
    expect(heldMedia(s)).toEqual(["upload_0123456789abcdef/image.png", "a0/idle.mp4"]);
    expect(reducePlayback(s, { type: "ended", url: "/media/a0/idle.mp4" })).toBe(s);
    s = reducePlayback(s, { type: "ready", url: "/media/a0/idle.mp4" });
    expect(showing(s)).toBe("idle");
    expect(s.preview).toBeNull();
    expect(s.current?.url).toBe("/media/a0/idle.mp4");
    expect(looping(s)).toBe(true);
    expect(heldMedia(s)).toEqual(["a0/idle.mp4"]);
  });

  it("plays a seeded opening's action first, then its idle", () => {
    let s = run({ type: "epoch", epoch: 1, previewUrl: PREVIEW }, { type: "published", bundle: bundle("open") });
    expect(showing(s)).toBe("preview");
    s = reducePlayback(s, { type: "ready", url: "/media/open/action.mp4" });
    expect(showing(s)).toBe("action");
    expect(looping(s)).toBe(false);
    expect(standby(s)?.url).toBe("/media/open/idle.mp4");
    s = play(s, "/media/open/idle.mp4", "/media/open/action.mp4");
    expect(showing(s)).toBe("idle");
    expect(s.current?.url).toBe("/media/open/idle.mp4");
    expect(looping(s)).toBe(true);
  });
});

describe("actions are never cut", () => {
  const ready = run(
    { type: "epoch", epoch: 1, previewUrl: PREVIEW },
    { type: "published", bundle: bundle("a0", 1, false) },
    { type: "ready", url: "/media/a0/idle.mp4" },
  );

  it("an action published while the idle loops starts at the idle's seam", () => {
    let s = reducePlayback(ready, { type: "published", bundle: bundle("b1") });
    expect(showing(s)).toBe("idle"); // not switched mid-loop
    expect(standby(s)?.url).toBe("/media/b1/action.mp4"); // preloading on the standby element
    expect(looping(s)).toBe(true); // keeps looping until the successor is ready
    s = reducePlayback(s, { type: "ready", url: "/media/b1/action.mp4" });
    expect(looping(s)).toBe(false); // the element stops looping so the seam ends the cycle
    expect(showing(s)).toBe("idle");
    s = reducePlayback(s, { type: "ended", url: "/media/a0/idle.mp4" });
    expect(s.current?.role).toBe("action");
    expect(s.current?.bundle.bundleId).toBe("b1");
  });

  it("a bundle published during an action waits for the action and one idle cycle", () => {
    let s = reducePlayback(ready, { type: "published", bundle: bundle("b1") });
    s = play(s, "/media/b1/action.mp4", "/media/a0/idle.mp4");
    s = reducePlayback(s, { type: "published", bundle: bundle("b2") });
    expect(s.current?.url).toBe("/media/b1/action.mp4");
    expect(standby(s)?.url).toBe("/media/b1/idle.mp4"); // the action's own idle first
    expect(s.queue.map((b) => b.bundleId)).toEqual(["b2"]);
    expect(heldMedia(s)).toEqual(["b1/action.mp4", "b1/idle.mp4", "b2/action.mp4", "b2/idle.mp4"]);

    s = play(s, "/media/b1/idle.mp4", "/media/b1/action.mp4");
    expect(s.current?.url).toBe("/media/b1/idle.mp4");
    expect(standby(s)?.url).toBe("/media/b2/action.mp4");
    s = reducePlayback(s, { type: "ready", url: "/media/b2/action.mp4" });
    expect(looping(s)).toBe(false);
    s = reducePlayback(s, { type: "ended", url: "/media/b1/idle.mp4" });
    expect(s.current?.url).toBe("/media/b2/action.mp4");
    s = play(s, "/media/b2/idle.mp4", "/media/b2/action.mp4");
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
    s = play(s, "/media/b1/action.mp4", "/media/a0/idle.mp4");
    s = reducePlayback(s, { type: "failed", url: "/media/b1/action.mp4" });
    expect(s.held).toBe(true); // its idle is not ready yet: nothing to switch to
    s = reducePlayback(s, { type: "ready", url: "/media/b1/idle.mp4" });
    expect(s.current?.url).toBe("/media/b1/idle.mp4");
  });
});

describe("two elements: preload, then switch only at an end and only when ready (S09)", () => {
  const ready = run(
    { type: "epoch", epoch: 1, previewUrl: PREVIEW },
    { type: "published", bundle: bundle("a0", 1, false) },
    { type: "ready", url: "/media/a0/idle.mp4" },
  );

  it("preloads in play order: the successor action during the idle, the action's own idle during the action", () => {
    expect(standby(ready)).toBeNull(); // nothing queued: the standby element stays empty
    let s = from(ready, { type: "published", bundle: bundle("b1") }, { type: "published", bundle: bundle("b2") });
    expect(standby(s)?.url).toBe("/media/b1/action.mp4");
    s = play(s, "/media/b1/action.mp4", "/media/a0/idle.mp4");
    expect(standby(s)?.url).toBe("/media/b1/idle.mp4"); // not b2's action: the idle follows its action
    s = play(s, "/media/b1/idle.mp4", "/media/b1/action.mp4");
    expect(standby(s)?.url).toBe("/media/b2/action.mp4");
    expect(s.ready).toBeNull(); // readiness never carries over to another segment
  });

  it("an idle reaching its seam before the successor is ready repeats instead of switching", () => {
    let s = reducePlayback(ready, { type: "published", bundle: bundle("b1") });
    for (let i = 1; i <= 3; i++) {
      s = reducePlayback(s, { type: "ended", url: "/media/a0/idle.mp4" });
      expect(s.current?.url).toBe("/media/a0/idle.mp4");
      expect(s.cycle).toBe(ready.cycle + i);
      expect(looping(s)).toBe(true);
      expect(switchReady(s)).toBe(false);
    }
    // The successor arrives late: the next seam is the cut, never the middle of a loop.
    s = reducePlayback(s, { type: "ready", url: "/media/b1/action.mp4" });
    expect(s.current?.url).toBe("/media/a0/idle.mp4");
    expect(switchReady(s)).toBe(true);
    expect(looping(s)).toBe(false);
    s = reducePlayback(s, { type: "ended", url: "/media/a0/idle.mp4" });
    expect(s.current?.url).toBe("/media/b1/action.mp4");
  });

  it("ignores readiness of anything but the upcoming segment", () => {
    const s = from(ready, { type: "published", bundle: bundle("b1") }, { type: "published", bundle: bundle("b2") });
    expect(reducePlayback(s, { type: "ready", url: "/media/b2/action.mp4" })).toBe(s);
    expect(reducePlayback(s, { type: "ready", url: "/media/b1/idle.mp4" })).toBe(s);
    expect(reducePlayback(ready, { type: "ready", url: "/media/a0/idle.mp4" })).toBe(ready); // the current one
    const once = reducePlayback(s, { type: "ready", url: "/media/b1/action.mp4" });
    expect(reducePlayback(once, { type: "ready", url: "/media/b1/action.mp4" })).toBe(once);
  });

  it("a ready successor superseded by a new starting image is dropped before its switch", () => {
    let s = from(ready, { type: "published", bundle: bundle("b1") }, { type: "ready", url: "/media/b1/action.mp4" });
    expect(switchReady(s)).toBe(true);
    s = reducePlayback(s, { type: "epoch", epoch: 2, previewUrl: "/media/upload_ffffffffffffffff/image.png" });
    expect(showing(s)).toBe("preview");
    expect(standby(s)).toBeNull();
    expect(s.ready).toBeNull();
    // Late element events of the old scene change nothing.
    expect(reducePlayback(s, { type: "ended", url: "/media/a0/idle.mp4" })).toBe(s);
    expect(reducePlayback(s, { type: "ready", url: "/media/b1/action.mp4" })).toBe(s);
    // The same holds after a server restart.
    const r = reducePlayback(from(ready, { type: "published", bundle: bundle("b1") }), { type: "reset" });
    expect(standby(r)).toBeNull();
    expect(reducePlayback(r, { type: "ready", url: "/media/b1/action.mp4" })).toBe(r);
  });

  it("an action that ends before its idle is ready holds its last frame until the idle is ready", () => {
    let s = reducePlayback(ready, { type: "published", bundle: bundle("b1") });
    s = play(s, "/media/b1/action.mp4", "/media/a0/idle.mp4");
    s = reducePlayback(s, { type: "ended", url: "/media/b1/action.mp4" });
    expect(s.held).toBe(true);
    expect(showing(s)).toBe("action"); // its last frame, the anchor the idle starts from
    expect(s.current?.url).toBe("/media/b1/action.mp4");
    expect(looping(s)).toBe(false);
    expect(reducePlayback(s, { type: "ended", url: "/media/b1/action.mp4" })).toBe(s);
    // A publication during the hold queues behind the idle; it never skips it.
    s = reducePlayback(s, { type: "published", bundle: bundle("b2") });
    expect(standby(s)?.url).toBe("/media/b1/idle.mp4");
    expect(reducePlayback(s, { type: "ready", url: "/media/b2/action.mp4" })).toBe(s);
    s = reducePlayback(s, { type: "ready", url: "/media/b1/idle.mp4" });
    expect(s.held).toBe(false);
    expect(s.current?.url).toBe("/media/b1/idle.mp4"); // switched as soon as the idle was ready
    expect(standby(s)?.url).toBe("/media/b2/action.mp4");
  });

  it("an unplayable successor action is skipped to its idle; the standby reloads", () => {
    let s = from(ready, { type: "published", bundle: bundle("b1") }, { type: "ready", url: "/media/b1/action.mp4" });
    s = reducePlayback(s, { type: "failed", url: "/media/b1/action.mp4" });
    expect(s.ready).toBeNull();
    expect(standby(s)?.url).toBe("/media/b1/idle.mp4");
    expect(looping(s)).toBe(true);
    s = play(s, "/media/b1/idle.mp4", "/media/a0/idle.mp4");
    expect(s.queue).toEqual([]);
    expect(standby(s)).toBeNull();
  });

  it("an action whose idle cannot be played keeps its last frame until a successor is ready", () => {
    let s = reducePlayback(ready, { type: "published", bundle: bundle("b1") });
    s = play(s, "/media/b1/action.mp4", "/media/a0/idle.mp4");
    s = reducePlayback(s, { type: "failed", url: "/media/b1/idle.mp4" });
    expect(standby(s)).toBeNull();
    s = reducePlayback(s, { type: "ended", url: "/media/b1/action.mp4" });
    expect(s.held).toBe(true);
    s = reducePlayback(s, { type: "published", bundle: bundle("b2") });
    expect(standby(s)?.url).toBe("/media/b2/action.mp4");
    s = reducePlayback(s, { type: "ready", url: "/media/b2/action.mp4" });
    expect(s.current?.url).toBe("/media/b2/action.mp4");
  });

  it("the scene's first bundle starts only once ready; a new starting image before that drops it", () => {
    let s = run({ type: "epoch", epoch: 1, previewUrl: PREVIEW }, { type: "published", bundle: bundle("open") });
    expect(showing(s)).toBe("preview");
    expect(standby(s)?.url).toBe("/media/open/action.mp4");
    s = reducePlayback(s, { type: "epoch", epoch: 2, previewUrl: "/media/upload_ffffffffffffffff/image.png" });
    expect(standby(s)).toBeNull();
    expect(reducePlayback(s, { type: "ready", url: "/media/open/action.mp4" })).toBe(s);
    expect(showing(s)).toBe("preview");
  });

  it("an unplayable first segment is skipped while the still stays up", () => {
    let s = run({ type: "epoch", epoch: 1, previewUrl: PREVIEW }, { type: "published", bundle: bundle("open") });
    s = reducePlayback(s, { type: "failed", url: "/media/open/action.mp4" });
    expect(showing(s)).toBe("preview");
    expect(standby(s)?.url).toBe("/media/open/idle.mp4");
    s = reducePlayback(s, { type: "ready", url: "/media/open/idle.mp4" });
    expect(s.current?.url).toBe("/media/open/idle.mp4");
  });

  it("an unrelated failure report changes nothing", () => {
    expect(reducePlayback(ready, { type: "failed", url: "/media/other/action.mp4" })).toBe(ready);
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
    let s = run({ type: "sync", epoch: 3, previewUrl: PREVIEW, head: bundle("h", 3) });
    expect(showing(s)).toBe("loading"); // a black stage for the moment the idle preloads
    expect(standby(s)?.url).toBe("/media/h/idle.mp4");
    expect(heldMedia(s)).toEqual(["h/idle.mp4"]);
    s = reducePlayback(s, { type: "ready", url: "/media/h/idle.mp4" });
    expect(s.current?.url).toBe("/media/h/idle.mp4");
    expect(looping(s)).toBe(true);
  });

  it("a page load while initializing shows the starting image", () => {
    const s = run({ type: "sync", epoch: 3, previewUrl: PREVIEW, head: null });
    expect(showing(s)).toBe("preview");
  });

  it("a resync with an unseen head plays it like a publication; a seen head changes nothing", () => {
    const ready = run({ type: "sync", epoch: 3, previewUrl: null, head: bundle("h", 3) }, { type: "ready", url: "/media/h/idle.mp4" });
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
