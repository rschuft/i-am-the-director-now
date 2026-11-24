// The cast as the scene pickers see it (post-S13 C2e): one shared copy for the starting image's Cast row and the
// References panel's "Actor from the cast". Before, each picker read /api/cast once when it mounted, so an actor
// created (or first cropped) in the Cast while a picker was on screen never appeared in it. Now the Cast screen
// publishes every view it reads (an actor added, deleted, cropped or trained, a sheet accepted), the app re-reads it
// when the Cast closes or the loaded LoRAs change, and every picker re-renders from this copy.
import { useEffect, useState } from "react";
import { fetchCast, type CastActor } from "./api";

let current: CastActor[] = [];
const listeners = new Set<(actors: CastActor[]) => void>();

/** Hand every picker the cast's actors (the Cast screen calls this with each view it reads). */
export function publishCastActors(actors: CastActor[]): void {
  current = actors;
  listeners.forEach((listener) => listener(actors));
}

/** Re-read the cast for the pickers (a failed read keeps what they show). */
export function refreshCastActors(): Promise<void> {
  return fetchCast()
    .then((view) => publishCastActors(view.actors ?? []))
    .catch(() => undefined);
}

/** Every actor of the cast (ready or not), kept current. */
export function useCastActors(): CastActor[] {
  const [actors, setActors] = useState<CastActor[]>(current);
  useEffect(() => {
    listeners.add(setActors);
    void refreshCastActors();
    return () => {
      listeners.delete(setActors);
    };
  }, []);
  return actors;
}
