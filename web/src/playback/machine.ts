// Pure playback state for the gapless scene player (post-S13 E).
//
// A scene is the ordered list of its published segments. One media element plays them back to back
// on a single continuous timeline (Player.tsx, Media Source Extensions); this module only decides
// WHICH segment plays next. The element never waits on the GPU: while the next segment renders, the
// scene simply keeps repeating.
//
// - **Repeat scene** (the default): at the end of the last segment, playback returns to the first
//   segment and plays through them all. A segment published meanwhile plays when the pass reaches it.
// - **Repeat segment**: the segment that is playing loops. A segment published meanwhile plays once the
//   current pass reaches its end, and then becomes the looping one.
//
// Nothing is shown before it can play: until the first segment is playing, the normalized upload is
// shown as a labelled still ("Starting image"), never as a playing scene.

export type RepeatMode = "scene" | "segment";

/** One published segment as the player needs it. */
export interface PlaybackSegment {
  bundleId: string;
  epoch: number;
  revision: number | null;
  url: string; // the segment's fragmented MP4 (the element's gapless buffer takes this form)
  duration: number; // seconds of video, from the segment's frame count
}

export interface PlaybackState {
  epoch: number; // -1 before any scene
  preview: string | null; // the starting image, shown only while nothing plays yet
  segments: PlaybackSegment[]; // every playable segment of the scene, in order
  current: string | null; // the bundle id of the segment on screen
  mode: RepeatMode;
  unplayed: string[]; // published during Repeat segment and not played yet, oldest first
  failed: string[]; // segments the browser could not load (bounded); skipped
  generation: number; // bumped when the media timeline must start over (a new scene, a new launch)
}

export type PlaybackInput =
  /** A new scene epoch began (a new starting image); its normalized upload is the preview. */
  | { type: "epoch"; epoch: number; previewUrl: string | null }
  /** A segment was published (SSE ``bundle.published``). */
  | { type: "published"; segment: PlaybackSegment }
  /** A full state snapshot (page load, reconnect, ``resync``): adopt its segments without replaying. */
  | { type: "sync"; epoch: number; previewUrl: string | null; segments: PlaybackSegment[] }
  /** The element presented the first frame of this segment. */
  | { type: "started"; bundleId: string }
  /** The segment could not be loaded or appended. */
  | { type: "failed"; bundleId: string }
  /** The Repeat scene / Repeat segment switch. */
  | { type: "mode"; mode: RepeatMode }
  /** The server restarted (a new launch): forget everything, a ``sync`` follows. */
  | { type: "reset" };

export const MAX_FAILED = 64;

export const initialPlayback: PlaybackState = {
  epoch: -1,
  preview: null,
  segments: [],
  current: null,
  mode: "scene",
  unplayed: [],
  failed: [],
  generation: 0,
};

function bounded(list: string[], item: string, limit: number): string[] {
  const next = [...list, item];
  return next.length > limit ? next.slice(next.length - limit) : next;
}

function freshEpoch(state: PlaybackState, epoch: number, preview: string | null): PlaybackState {
  return { ...initialPlayback, epoch, preview, mode: state.mode, generation: state.generation + 1 };
}

function playable(state: PlaybackState, bundleId: string): boolean {
  return !state.failed.includes(bundleId);
}

function indexOf(state: PlaybackState, bundleId: string | null): number {
  return bundleId === null ? -1 : state.segments.findIndex((s) => s.bundleId === bundleId);
}

/** The segment that plays after the one on screen (the first one when nothing plays yet). */
export function nextSegment(state: PlaybackState): PlaybackSegment | null {
  const { segments } = state;
  const usable = segments.filter((s) => playable(state, s.bundleId));
  if (usable.length === 0) return null;
  const at = indexOf(state, state.current);
  if (at < 0) return usable[0];
  if (state.mode === "segment") {
    const waiting = state.unplayed.find((id) => playable(state, id) && indexOf(state, id) >= 0);
    if (waiting !== undefined) return segments[indexOf(state, waiting)];
    return playable(state, state.current as string) ? segments[at] : usable[usable.length - 1];
  }
  // Repeat scene: the next playable segment in order, wrapping to the first after the last.
  for (let step = 1; step <= segments.length; step += 1) {
    const candidate = segments[(at + step) % segments.length];
    if (playable(state, candidate.bundleId)) return candidate;
  }
  return null;
}

function accept(state: PlaybackState, segment: PlaybackSegment): PlaybackState {
  if (segment.epoch < state.epoch || state.segments.some((s) => s.bundleId === segment.bundleId)) return state;
  const base = segment.epoch > state.epoch ? freshEpoch(state, segment.epoch, null) : state;
  // Only what arrives while a segment is on screen waits for that pass to end.
  const unplayed = base.mode === "segment" && base.current !== null ? [...base.unplayed, segment.bundleId] : base.unplayed;
  return { ...base, segments: [...base.segments, segment], unplayed };
}

export function reducePlayback(state: PlaybackState, input: PlaybackInput): PlaybackState {
  switch (input.type) {
    case "epoch": {
      if (input.epoch > state.epoch) return freshEpoch(state, input.epoch, input.previewUrl);
      if (input.epoch === state.epoch && state.current === null && input.previewUrl && !state.preview) {
        return { ...state, preview: input.previewUrl };
      }
      return state;
    }
    case "published":
      return accept(state, input.segment);
    case "sync": {
      if (input.epoch < state.epoch) return state;
      const base = input.epoch > state.epoch ? freshEpoch(state, input.epoch, input.previewUrl) : state;
      const known = new Set(base.segments.map((s) => s.bundleId));
      const missed = input.segments.filter((s) => !known.has(s.bundleId));
      // A snapshot brings the whole scene in order; segments missed while disconnected join the list.
      const segments = missed.length > 0 ? input.segments : base.segments;
      const unplayed = base.mode === "segment" && base.current !== null ? [...base.unplayed, ...missed.map((s) => s.bundleId)] : base.unplayed;
      const preview = base.current === null && base.preview === null ? input.previewUrl : base.preview;
      return { ...base, segments, unplayed, preview };
    }
    case "started": {
      const unplayed = state.unplayed.filter((id) => id !== input.bundleId);
      if (state.current === input.bundleId && unplayed.length === state.unplayed.length) return state;
      return { ...state, current: input.bundleId, preview: null, unplayed };
    }
    case "failed": {
      if (state.failed.includes(input.bundleId)) return state;
      return {
        ...state,
        failed: bounded(state.failed, input.bundleId, MAX_FAILED),
        unplayed: state.unplayed.filter((id) => id !== input.bundleId),
      };
    }
    case "mode":
      if (input.mode === state.mode) return state;
      // Switching to Repeat segment loops what is on screen; nothing published earlier is pending.
      return { ...state, mode: input.mode, unplayed: [] };
    case "reset":
      return { ...initialPlayback, mode: state.mode, generation: state.generation + 1 };
  }
}

// --- derived views ------------------------------------------------------------------------

/** ``loading``: a first segment is on its way with no starting image to show (a page load). */
export type Showing = "empty" | "preview" | "loading" | "playing";

export function showing(state: PlaybackState): Showing {
  if (state.current !== null) return "playing";
  if (state.preview) return "preview";
  return state.segments.length > 0 ? "loading" : "empty";
}

export function currentSegment(state: PlaybackState): PlaybackSegment | null {
  return state.segments.find((s) => s.bundleId === state.current) ?? null;
}

/** 1-based position of the segment on screen, for the player bar. */
export function position(state: PlaybackState): { index: number; total: number } | null {
  const at = indexOf(state, state.current);
  return at < 0 ? null : { index: at + 1, total: state.segments.length };
}

/** ``/media/<id>/<file>`` -> ``<id>/<file>`` (the playback lease key), else null. */
export function mediaKey(url: string | null): string | null {
  if (!url) return null;
  const match = /^\/media\/([A-Za-z0-9_-]+)\/([A-Za-z0-9][A-Za-z0-9._-]*)$/.exec(url);
  return match ? `${match[1]}/${match[2]}` : null;
}

/** Media the page holds now: the preview, the segment on screen and the one after it. */
export function heldMedia(state: PlaybackState): string[] {
  const held: (string | null)[] = [state.current === null ? state.preview : null];
  for (const segment of [currentSegment(state), nextSegment(state)]) {
    if (segment) held.push(`/media/${segment.bundleId}/action.mp4`);
  }
  const keys = held.map(mediaKey).filter((k): k is string => k !== null);
  return [...new Set(keys)];
}
