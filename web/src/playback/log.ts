// Bounded, read-only diagnostics of what the player showed and when. Browser contract tests and
// the real-run evidence read them; nothing in the page depends on them.
//
// ``window.__iatdnPlayback``: playback events (shown segments, ends, switches, holds, stalls).
// ``window.__iatdnFrames``: one entry per video frame presented by either element
// (``requestVideoFrameCallback``), so a test can see mid-action stalls, the exact switch point
// (the last frame of one element before the first of the other) and idle repeats.

export interface PlaybackLogEntry {
  t: number; // performance.now() in ms
  kind:
    | "show" // the machine's current segment changed (or the preview/empty screen)
    | "published" // a bundle publication reached the player
    | "playing"
    | "ended" // the active element reached the end of ``url``
    | "switch" // the standby element became the active one
    | "hold" // an action ended before its idle was ready: its last frame stays
    | "hold-end"
    | "stall" // the active, playing action presented no new frame for > 2 frame intervals
    | "waiting" // the active element ran out of data
    | "error";
  showing?: string;
  bundleId?: string | null;
  url: string | null;
  from?: string | null; // switch: the url left
  position?: number; // media seconds at the event
  duration?: number;
  readyState?: number;
  buffered?: number; // seconds buffered from the start (switch: of the element switched to)
  gapMs?: number; // stall: wall time without a new frame; hold-end: how long the frame was held
  mediaMs?: number; // stall: media time advanced meanwhile (about one frame: the clock stopped)
  painted?: number; // switch: the animation frame that displayed it (performance.now() timeline)
  via?: "frame" | "event"; // ended: timed from the last frame, or the element's ended event
  firstFrame?: number; // switch: when the element switched to presented its first new frame
  firstMedia?: number; // switch: that frame's media time (its first frame was already up)
}

export interface FrameEntry {
  t: number; // performance.now() when the callback ran
  slot: number; // which element (0 or 1)
  active: boolean; // the element was the visible (active) one
  role: string; // "action" | "idle" for the active element, "standby" otherwise
  url: string | null;
  mediaTime: number; // seconds: presentation time of the frame
  presented: number; // the element's presentedFrames counter
  expected: number; // expectedDisplayTime (performance.now() timeline)
}

declare global {
  interface Window {
    __iatdnPlayback?: PlaybackLogEntry[];
    __iatdnFrames?: FrameEntry[];
  }
}

const LIMIT = 500;
const FRAME_LIMIT = 6000; // about four minutes at 24 fps

export function logPlayback(entry: Omit<PlaybackLogEntry, "t">): PlaybackLogEntry | null {
  if (typeof window === "undefined") return null;
  const log = (window.__iatdnPlayback ??= []);
  const full = { t: performance.now(), ...entry };
  log.push(full);
  if (log.length > LIMIT) log.splice(0, log.length - LIMIT);
  return full;
}

export function logFrame(entry: FrameEntry): void {
  if (typeof window === "undefined") return;
  const log = (window.__iatdnFrames ??= []);
  log.push(entry);
  if (log.length > FRAME_LIMIT) log.splice(0, log.length - FRAME_LIMIT);
}
