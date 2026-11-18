// Playback module interface (S08, S09). The page feeds it inputs and renders <Player>: two
// preloaded elements, seam-only switching after readiness, decided by the pure machine.

import { useCallback, useEffect, useReducer, useRef } from "react";
import { logPlayback } from "./log";
import { initialPlayback, reducePlayback, showing, type PlaybackInput, type PlaybackState } from "./machine";

export { Player } from "./Player";
export { usePlaybackLeases } from "./leases";
export { heldMedia, looping, showing, standby } from "./machine";
export type { PlaybackBundle, PlaybackInput, PlaybackState, Showing } from "./machine";

export interface Playback {
  state: PlaybackState;
  send: (input: PlaybackInput) => void;
}

export function usePlayback(): Playback {
  const [state, dispatch] = useReducer(reducePlayback, initialPlayback);
  const send = useCallback((input: PlaybackInput) => {
    if (input.type === "published") {
      logPlayback({ kind: "published", bundleId: input.bundle.bundleId, url: input.bundle.actionUrl ?? input.bundle.idleUrl });
    }
    dispatch(input);
  }, []);
  const last = useRef<string>("");

  useEffect(() => {
    const what = showing(state);
    const url = state.current?.url ?? (what === "preview" ? state.preview : null);
    const key = `${what}|${url}`;
    if (key === last.current) return;
    last.current = key;
    logPlayback({ kind: "show", showing: what, bundleId: state.current?.bundle.bundleId ?? null, url });
  }, [state]);

  return { state, send };
}
