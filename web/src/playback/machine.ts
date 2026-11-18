// Pure playback state for the single widescreen player (S08).
//
// The browser never cuts an action midway: a published bundle is queued while an action plays,
// the action runs to its end, its idle loop follows, and the queued successor starts only when
// the idle reaches its loop seam. While nothing is queued the idle repeats indefinitely (no GPU
// work). Before the first bundle of a scene epoch is published, the normalized upload is shown
// as a labelled still ("Starting image"), never as a playing scene.
//
// S09 replaces the element handling (two preloaded elements, seam-only switching after
// readiness); this module's inputs and derived views are the interface it keeps.

export type SegmentRole = "action" | "idle";

/** One published bundle as the player needs it: its action (if any) and its idle loop. */
export interface PlaybackBundle {
  bundleId: string;
  epoch: number;
  revision: number | null;
  actionUrl: string | null;
  idleUrl: string;
}

export interface Segment {
  bundle: PlaybackBundle;
  role: SegmentRole;
  url: string;
}

export interface PlaybackState {
  epoch: number; // -1 before any scene
  preview: string | null; // the starting image, shown only while nothing plays yet
  current: Segment | null;
  queue: PlaybackBundle[];
  seen: string[]; // bundle ids accepted in this epoch (bounded)
  cycle: number; // bumped when the current segment must restart from its first frame
}

export type PlaybackInput =
  /** A new scene epoch began (a new starting image); its normalized upload is the preview. */
  | { type: "epoch"; epoch: number; previewUrl: string | null }
  /** A bundle was published (SSE ``bundle.published``). */
  | { type: "published"; bundle: PlaybackBundle }
  /** A full state snapshot (page load, reconnect, ``resync``): adopt it without replaying. */
  | { type: "sync"; epoch: number; previewUrl: string | null; head: PlaybackBundle | null }
  /** The element played ``url`` to its end. */
  | { type: "ended"; url: string }
  /** The element could not play ``url``. */
  | { type: "failed"; url: string }
  /** The server restarted (a new launch): forget everything, a ``sync`` follows. */
  | { type: "reset" };

export const MAX_SEEN = 64;

export const initialPlayback: PlaybackState = {
  epoch: -1,
  preview: null,
  current: null,
  queue: [],
  seen: [],
  cycle: 0,
};

function firstSegment(bundle: PlaybackBundle): Segment {
  return bundle.actionUrl
    ? { bundle, role: "action", url: bundle.actionUrl }
    : { bundle, role: "idle", url: bundle.idleUrl };
}

function idleSegment(bundle: PlaybackBundle): Segment {
  return { bundle, role: "idle", url: bundle.idleUrl };
}

function remember(seen: string[], id: string): string[] {
  const next = [...seen, id];
  return next.length > MAX_SEEN ? next.slice(next.length - MAX_SEEN) : next;
}

function freshEpoch(epoch: number, preview: string | null, cycle: number): PlaybackState {
  return { epoch, preview, current: null, queue: [], seen: [], cycle };
}

function accept(state: PlaybackState, bundle: PlaybackBundle): PlaybackState {
  let base = state;
  if (bundle.epoch < base.epoch || base.seen.includes(bundle.bundleId)) return state;
  if (bundle.epoch > base.epoch) base = freshEpoch(bundle.epoch, null, base.cycle);
  const seen = remember(base.seen, bundle.bundleId);
  if (base.current === null) {
    return { ...base, seen, preview: null, current: firstSegment(bundle), queue: [] };
  }
  return { ...base, seen, queue: [...base.queue, bundle] };
}

function advance(state: PlaybackState): PlaybackState {
  const current = state.current;
  if (current === null) return state;
  if (current.role === "action") {
    return { ...state, current: idleSegment(current.bundle) };
  }
  const [next, ...rest] = state.queue;
  if (next === undefined) {
    return { ...state, cycle: state.cycle + 1 }; // nothing queued: the idle repeats
  }
  return { ...state, current: firstSegment(next), queue: rest };
}

export function reducePlayback(state: PlaybackState, input: PlaybackInput): PlaybackState {
  switch (input.type) {
    case "epoch": {
      if (input.epoch > state.epoch) return freshEpoch(input.epoch, input.previewUrl, state.cycle);
      if (input.epoch === state.epoch && state.current === null && input.previewUrl && !state.preview) {
        return { ...state, preview: input.previewUrl };
      }
      return state;
    }
    case "published":
      return accept(state, input.bundle);
    case "sync": {
      if (input.epoch < state.epoch) return state;
      if (input.epoch > state.epoch) {
        // A scene this page has not played yet: start in its steady state, the head idle loop.
        const base = freshEpoch(input.epoch, input.head ? null : input.previewUrl, state.cycle);
        if (input.head === null) return base;
        return { ...base, current: idleSegment(input.head), seen: [input.head.bundleId] };
      }
      if (input.head !== null && !state.seen.includes(input.head.bundleId)) {
        return accept(state, input.head); // missed while disconnected: play it like a publication
      }
      if (input.head === null && state.current === null && input.previewUrl && !state.preview) {
        return { ...state, preview: input.previewUrl };
      }
      return state;
    }
    case "ended":
      if (state.current?.url !== input.url) return state; // a stale element event
      return advance(state);
    case "reset":
      return { ...initialPlayback, cycle: state.cycle + 1 };
    case "failed": {
      if (state.current?.url !== input.url) return state;
      // An unplayable action is skipped to its idle; an unplayable idle is left for a queued
      // successor (or stays on screen with the error shown by the player).
      if (state.current.role === "action" || state.queue.length > 0) return advance(state);
      return state;
    }
  }
}

// --- derived views ------------------------------------------------------------------------

export type Showing = "empty" | "preview" | "action" | "idle";

export function showing(state: PlaybackState): Showing {
  if (state.current) return state.current.role;
  return state.preview ? "preview" : "empty";
}

/** The current segment loops on the element only while it is an idle with nothing queued. */
export function looping(state: PlaybackState): boolean {
  return state.current?.role === "idle" && state.queue.length === 0;
}

/** ``/media/<id>/<file>`` -> ``<id>/<file>`` (the playback lease key), else null. */
export function mediaKey(url: string | null): string | null {
  if (!url) return null;
  const match = /^\/media\/([A-Za-z0-9_-]+)\/([A-Za-z0-9][A-Za-z0-9._-]*)$/.exec(url);
  return match ? `${match[1]}/${match[2]}` : null;
}

/** Media the page holds now: the preview, the current bundle and queued bundles. */
export function heldMedia(state: PlaybackState): string[] {
  const urls: (string | null)[] = [state.current ? null : state.preview];
  const bundles = state.current ? [state.current.bundle, ...state.queue] : state.queue;
  for (const b of bundles) urls.push(b.actionUrl, b.idleUrl);
  const keys = urls.map(mediaKey).filter((k): k is string => k !== null);
  return [...new Set(keys)];
}
