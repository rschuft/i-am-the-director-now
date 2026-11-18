// Playback leases (POST /api/playback): heartbeat the media this page holds, release what it
// dropped. Leases expire on their own, so a closed tab needs no cleanup (a release is sent on
// pagehide anyway, best-effort).

import { useEffect, useMemo, useRef } from "react";
import { postPlayback } from "../api";

export const LEASE_TTL_S = 30;
export const HEARTBEAT_MS = 10_000;

function newHolder(): string {
  return `page-${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
}

export function usePlaybackLeases(held: string[]): void {
  const holder = useMemo(newHolder, []);
  const key = held.join("\n");
  const previous = useRef<string[]>([]);
  const current = useRef<string[]>([]);

  useEffect(() => {
    const now = key ? key.split("\n") : [];
    const dropped = previous.current.filter((m) => !now.includes(m));
    previous.current = now;
    current.current = now;
    if (dropped.length > 0) postPlayback(holder, "release", dropped, LEASE_TTL_S).catch(() => undefined);
    if (now.length > 0) postPlayback(holder, "heartbeat", now, LEASE_TTL_S).catch(() => undefined);
  }, [holder, key]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (current.current.length > 0) {
        postPlayback(holder, "heartbeat", current.current, LEASE_TTL_S).catch(() => undefined);
      }
    }, HEARTBEAT_MS);
    const release = () => {
      postPlayback(holder, "release", [], LEASE_TTL_S).catch(() => undefined);
    };
    window.addEventListener("pagehide", release);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("pagehide", release);
    };
  }, [holder]);
}
