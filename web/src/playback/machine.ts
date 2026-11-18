// Pure playback state for the two-element widescreen player (S08, S09).
//
// This module decides; Player.tsx only executes. The screen shows the CURRENT segment on the
// active <video> element while the standby element preloads the UPCOMING one (``standby()``):
// the current action's idle while the action plays, the next queued bundle's action while an
// idle loops. Switching happens only at a segment's natural end, and only into an upcoming
// segment the standby element has reported ready (HAVE_ENOUGH_DATA, ``ready``):
//
// - An action always plays to its end. If its idle is not ready yet, its last frame (the exact
//   anchor the idle starts from) stays on screen (``held``) until the idle is ready; the screen
//   never shows an empty element.
// - An idle loops on its element (native ``loop``) while nothing is queued or the queued
//   successor is still loading; once the successor is ready the element stops looping, so the
//   idle's next natural end, its canonical seam, is the cut. An idle never pauses mid-loop.
// - Playback never waits on the GPU: while the idle repeats the producer renders, or does
//   nothing at all.
//
// Nothing is shown before it can play: the first bundle of a scene (or the head idle adopted at
// page load) is preloaded on the standby element too, and starts when it is ready. Until then the
// normalized upload is shown as a labelled still ("Starting image"), never as a playing scene.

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
  queue: PlaybackBundle[]; // published bundles not started yet, in publication order
  seen: string[]; // bundle ids accepted in this epoch (bounded)
  cycle: number; // bumped when the current segment must restart from its first frame
  ready: string | null; // the upcoming segment's url once the standby element reported it ready
  held: boolean; // the current segment ended; its last frame stays until the upcoming one is ready
  failed: string[]; // media urls the browser could not play (bounded); skipped where possible
}

export type PlaybackInput =
  /** A new scene epoch began (a new starting image); its normalized upload is the preview. */
  | { type: "epoch"; epoch: number; previewUrl: string | null }
  /** A bundle was published (SSE ``bundle.published``). */
  | { type: "published"; bundle: PlaybackBundle }
  /** A full state snapshot (page load, reconnect, ``resync``): adopt it without replaying. */
  | { type: "sync"; epoch: number; previewUrl: string | null; head: PlaybackBundle | null }
  /** The standby element can play ``url`` through (readyState HAVE_ENOUGH_DATA). */
  | { type: "ready"; url: string }
  /** The active element played ``url`` to its end. */
  | { type: "ended"; url: string }
  /** An element could not play ``url`` (the active one or the standby one). */
  | { type: "failed"; url: string }
  /** The server restarted (a new launch): forget everything, a ``sync`` follows. */
  | { type: "reset" };

export const MAX_SEEN = 64;
export const MAX_FAILED = 64;

export const initialPlayback: PlaybackState = {
  epoch: -1,
  preview: null,
  current: null,
  queue: [],
  seen: [],
  cycle: 0,
  ready: null,
  held: false,
  failed: [],
};

function idleSegment(bundle: PlaybackBundle): Segment {
  return { bundle, role: "idle", url: bundle.idleUrl };
}

function bounded(list: string[], item: string, limit: number): string[] {
  const next = [...list, item];
  return next.length > limit ? next.slice(next.length - limit) : next;
}

function freshEpoch(epoch: number, preview: string | null, cycle: number): PlaybackState {
  return { ...initialPlayback, epoch, preview, cycle };
}

/** The segment that follows the current one, with the queue that remains once it starts. */
interface Upcoming {
  segment: Segment;
  rest: PlaybackBundle[];
}

/** Segments in play order after the current one: its idle (after an action), then the queue. */
function candidates(state: PlaybackState): Upcoming[] {
  const out: Upcoming[] = [];
  if (state.current?.role === "action") out.push({ segment: idleSegment(state.current.bundle), rest: state.queue });
  state.queue.forEach((bundle, i) => {
    const rest = state.queue.slice(i + 1);
    if (bundle.actionUrl) out.push({ segment: { bundle, role: "action", url: bundle.actionUrl }, rest });
    out.push({ segment: idleSegment(bundle), rest });
  });
  return out;
}

/** The next playable segment: unplayable media is skipped (an action to its idle). */
function upcoming(state: PlaybackState): Upcoming | null {
  return candidates(state).find((c) => !state.failed.includes(c.segment.url)) ?? null;
}

function start(state: PlaybackState, segment: Segment, rest: PlaybackBundle[]): PlaybackState {
  return { ...state, preview: null, current: segment, queue: rest, ready: null, held: false };
}

function accept(state: PlaybackState, bundle: PlaybackBundle): PlaybackState {
  let base = state;
  if (bundle.epoch < base.epoch || base.seen.includes(bundle.bundleId)) return state;
  if (bundle.epoch > base.epoch) base = freshEpoch(bundle.epoch, null, base.cycle);
  const seen = bounded(base.seen, bundle.bundleId, MAX_SEEN);
  // Queued; with nothing playing yet it starts as soon as the standby element has it ready.
  return { ...base, seen, queue: [...base.queue, bundle] };
}

/** The current segment reached its end (or failed): switch if the next one is ready. */
function finish(state: PlaybackState): PlaybackState {
  const current = state.current;
  if (current === null) return state;
  const next = upcoming(state);
  if (next !== null && state.ready === next.segment.url) return start(state, next.segment, next.rest);
  if (current.role === "idle" && !state.failed.includes(current.url)) {
    // The seam arrived before the successor was ready (or nothing is queued): repeat the idle.
    return { ...state, cycle: state.cycle + 1, held: false };
  }
  // An action (or an unplayable idle) ended: keep its last frame until the next segment is ready.
  return state.held ? state : { ...state, held: true };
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
        // A scene this page has not played yet: start in its steady state, the head idle loop
        // (its action is not replayed), as soon as it is ready.
        const base = freshEpoch(input.epoch, input.head ? null : input.previewUrl, state.cycle);
        if (input.head === null) return base;
        return { ...base, queue: [{ ...input.head, actionUrl: null }], seen: [input.head.bundleId] };
      }
      if (input.head !== null && !state.seen.includes(input.head.bundleId)) {
        return accept(state, input.head); // missed while disconnected: play it like a publication
      }
      if (input.head === null && state.current === null && input.previewUrl && !state.preview) {
        return { ...state, preview: input.previewUrl };
      }
      return state;
    }
    case "ready": {
      const next = upcoming(state);
      if (next === null || next.segment.url !== input.url) return state; // stale or superseded
      if (state.held || state.current === null) return start(state, next.segment, next.rest);
      return state.ready === input.url ? state : { ...state, ready: input.url };
    }
    case "ended":
      if (state.current?.url !== input.url) return state; // a stale element event
      return finish(state);
    case "failed": {
      if (state.failed.includes(input.url)) return state;
      const isCurrent = state.current?.url === input.url;
      const isUpcoming = upcoming(state)?.segment.url === input.url;
      if (!isCurrent && !isUpcoming) return state;
      const marked = { ...state, failed: bounded(state.failed, input.url, MAX_FAILED) };
      // A failed upcoming segment is skipped (an action to its idle); the standby reloads.
      if (!isCurrent) return { ...marked, ready: null };
      return finish(marked);
    }
    case "reset":
      return { ...initialPlayback, cycle: state.cycle + 1 };
  }
}

// --- derived views ------------------------------------------------------------------------

/** ``loading``: a first segment is preloading with no starting image to show (a page load). */
export type Showing = "empty" | "preview" | "loading" | "action" | "idle";

export function showing(state: PlaybackState): Showing {
  if (state.current) return state.current.role;
  if (state.preview) return "preview";
  return state.queue.length > 0 ? "loading" : "empty";
}

/** What the standby element preloads now: the segment that follows the current one (or the first). */
export function standby(state: PlaybackState): Segment | null {
  return upcoming(state)?.segment ?? null;
}

/** Whether the switch to the upcoming segment can happen at the current segment's end. */
export function switchReady(state: PlaybackState): boolean {
  const next = standby(state);
  return next !== null && state.ready === next.url;
}

/**
 * The idle loops on its element (native ``loop``, gapless) until a successor is ready; then
 * the element stops looping so the idle's next natural end is the seam where it is left.
 */
export function looping(state: PlaybackState): boolean {
  if (state.current?.role !== "idle" || state.failed.includes(state.current.url)) return false;
  const next = standby(state);
  return next === null || state.ready !== next.url;
}

/** ``/media/<id>/<file>`` -> ``<id>/<file>`` (the playback lease key), else null. */
export function mediaKey(url: string | null): string | null {
  if (!url) return null;
  const match = /^\/media\/([A-Za-z0-9_-]+)\/([A-Za-z0-9][A-Za-z0-9._-]*)$/.exec(url);
  return match ? `${match[1]}/${match[2]}` : null;
}

/** Media the page holds now: the preview, the current bundle and queued bundles (both elements). */
export function heldMedia(state: PlaybackState): string[] {
  const urls: (string | null)[] = [state.current ? null : state.preview];
  const bundles = state.current ? [state.current.bundle, ...state.queue] : state.queue;
  for (const b of bundles) urls.push(b.actionUrl, b.idleUrl);
  const keys = urls.map(mediaKey).filter((k): k is string => k !== null);
  return [...new Set(keys)];
}
