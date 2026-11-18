// A bounded, read-only diagnostic of what the player showed and when (``window.__iatdnPlayback``).
// Browser contract tests and the real-run evidence read it; nothing in the page depends on it.

export interface PlaybackLogEntry {
  t: number; // performance.now() in ms
  kind: "show" | "playing" | "ended" | "error";
  showing?: string;
  bundleId?: string | null;
  url: string | null;
  position?: number; // media seconds at the event
  duration?: number;
}

declare global {
  interface Window {
    __iatdnPlayback?: PlaybackLogEntry[];
  }
}

const LIMIT = 200;

export function logPlayback(entry: Omit<PlaybackLogEntry, "t">): void {
  if (typeof window === "undefined") return;
  const log = (window.__iatdnPlayback ??= []);
  log.push({ t: performance.now(), ...entry });
  if (log.length > LIMIT) log.splice(0, log.length - LIMIT);
}
