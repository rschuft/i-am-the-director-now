// Bounded, read-only diagnostics of what the player showed and when. Browser contract tests and
// the real-run evidence read them; nothing in the page depends on them.
//
// ``window.__iatdnPlayback``: playback events (shown segments, appends, stalls, errors).
// ``window.__iatdnFrames``: one entry per video frame the element presented
// (``requestVideoFrameCallback``), so a test can see the exact frame sequence across every join.

export interface PlaybackLogEntry {
  t: number; // performance.now() in ms
  kind:
    | "show" // what the machine puts on screen changed (the segment, the preview, the empty screen)
    | "published" // a segment publication reached the player
    | "appended" // a segment joined the media timeline
    | "replanned" // the segment planned next was replaced by a newer decision before it played
    | "segment" // a segment's first frame reached the screen
    | "paused" // the viewer paused playback (post-S13 D7)
    | "resumed" // the viewer resumed it
    | "stall" // no new frame for > 2 frame intervals
    | "waiting" // the element ran out of data
    | "error";
  showing?: string;
  bundleId?: string | null;
  url?: string | null;
  position?: number; // timeline seconds at the event
  duration?: number;
  readyState?: number;
  gapMs?: number; // stall: wall time without a new frame
  mediaMs?: number; // stall: media time advanced meanwhile
  detail?: string;
}

export interface FrameEntry {
  t: number; // performance.now() when the callback ran
  bundleId: string | null; // the segment this frame belongs to
  segmentStart: number | null; // where that segment starts on the timeline (seconds)
  mediaTime: number; // seconds on the timeline: presentation time of the frame
  presented: number; // the element's presentedFrames counter
  expected: number; // expectedDisplayTime (performance.now() timeline)
}

declare global {
  interface Window {
    __iatdnPlayback?: PlaybackLogEntry[];
    __iatdnFrames?: FrameEntry[];
  }
}

const LIMIT = 1000;
const FRAME_LIMIT = 12000; // more than eight minutes at 24 fps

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
