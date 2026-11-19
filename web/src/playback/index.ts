// Playback module interface (post-S13 E). The page feeds it inputs and renders <Player>: one
// gapless scene timeline, with the pure machine deciding what plays next.

import { useCallback, useEffect, useMemo, useReducer, useRef } from "react";
import { logPlayback } from "./log";
import {
  initialPlayback,
  reducePlayback,
  showing,
  type PlaybackInput,
  type PlaybackState,
  type RepeatMode,
} from "./machine";

export { Player } from "./Player";
export { usePlaybackLeases } from "./leases";
export { heldMedia, nextSegment, showing } from "./machine";
export type { PlaybackInput, PlaybackSegment, PlaybackState, RepeatMode, Showing } from "./machine";

export interface Playback {
  state: PlaybackState;
  send: (input: PlaybackInput) => void;
  setMode: (mode: RepeatMode) => void;
}

const REPEAT_KEY = "iatdn.repeat";

function readRepeatMode(): RepeatMode {
  try {
    return window.localStorage.getItem(REPEAT_KEY) === "segment" ? "segment" : "scene";
  } catch {
    return "scene"; // no storage (private window, blocked site data): the default, Repeat scene
  }
}

export function usePlayback(): Playback {
  const initial = useMemo<PlaybackState>(() => ({ ...initialPlayback, mode: readRepeatMode() }), []);
  const [state, dispatch] = useReducer(reducePlayback, initial);
  const send = useCallback((input: PlaybackInput) => {
    if (input.type === "published") {
      logPlayback({ kind: "published", bundleId: input.segment.bundleId, url: input.segment.url });
    }
    dispatch(input);
  }, []);
  const setMode = useCallback((mode: RepeatMode) => {
    try {
      window.localStorage.setItem(REPEAT_KEY, mode);
    } catch {
      // not remembered; the switch still applies to this page
    }
    dispatch({ type: "mode", mode });
  }, []);
  const last = useRef<string>("");

  useEffect(() => {
    const what = showing(state);
    const key = `${what}|${state.current}`;
    if (key === last.current) return;
    last.current = key;
    logPlayback({ kind: "show", showing: what, bundleId: state.current });
  }, [state]);

  return { state, send, setMode };
}
