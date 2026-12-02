// Server feed: GET /api/state at load and reconnect, SSE (/api/events) for every change.
// The browser's EventSource reconnects by itself and sends Last-Event-ID; a ``resync`` event
// (or a new server launch) makes the page re-read the snapshot and re-sync playback. W43: a new launch also
// issued a new request token, set with the app page: the page fetches it again before it goes on, so its
// clicks are accepted without a reload.

import { useEffect, useReducer, useRef, type Dispatch } from "react";
import { fetchState, type ServerEvent } from "./api";
import { refreshLaunchToken } from "./apiCore";
import { initialModel, playbackInputsForEvent, playbackSyncFor, reduceModel, type Model, type ModelAction } from "./model";
import type { PlaybackInput } from "./playback";

// Every kind the server emits (StateEvent kinds plus the stream's own resync/closed).
export const EVENT_KINDS = [
  "scene.epoch",
  "revision.phase",
  "revision.proposal_discarded",
  "job.discarded",
  "bundle.published",
  "director.prompt",
  "scene.references",
  "job.progress",
  "job.stage",
  "event.ignored",
  // A bundle switch requested / applied (the models selected again): the page re-reads the state, so Settings follows
  // at once.
  "gpu.bundle_requested",
  "gpu.bundle",
  // A segment's active take was switched (the player swaps it in place; the history re-reads).
  "take.selected",
  // A direction was split into parts (the page re-reads so the parts strip shows them at once).
  "direction.split",
  // The GPU lane's early work started or ended (loading the image model, restarting after a crash).
  "gpu.worker",
  // Scenes, segments or history entries were deleted (the player drops deleted segments; a deleted
  // current scene returns the page to its start state).
  "history.deleted",
  // The direction queue changed (a direction removed, the queue cleared, held behind a failed direction
  // or released): the page re-reads the state so the queue strip and the cleared notice follow at once.
  "queue.changed",
  // W17: the director started after its model was downloaded (the page re-reads the state: its director id).
  "director.adopted",
  // W83: another scene became the one being directed (every open page resets its player, then syncs that scene).
  "scene.resumed",
  // W86: a prepared picture's place changed (every open page reads its end pictures and its kept starting picture).
  "pictures.changed",
] as const;

const RETRY_MS = 2000;

export function useSceneFeed(sendPlayback: (input: PlaybackInput) => void): [Model, Dispatch<ModelAction>] {
  const [model, dispatch] = useReducer(reduceModel, initialModel);
  const refresh = useRef<(sync: boolean) => void>(() => undefined);

  useEffect(() => {
    let closed = false;
    let source: EventSource | null = null;
    let fetching = false;
    let again = false;
    let syncNext = true;
    let stream: string | null = null;
    let retry: number | undefined;
    let dropped = false;

    const load = async (sync: boolean): Promise<void> => {
      syncNext ||= sync;
      if (fetching) {
        again = true;
        return;
      }
      fetching = true;
      try {
        do {
          again = false;
          const snapshot = await fetchState();
          if (closed) return;
          if (stream !== null && snapshot.stream !== stream) {
            // A new server launch: its token first (on failure the load is retried, the stream still the old one).
            if (!(await refreshLaunchToken())) throw new Error("the new launch's page could not be read");
            if (closed) return;
            sendPlayback({ type: "reset" }); // nothing of the old launch plays on
            syncNext = true;
          }
          stream = snapshot.stream;
          dispatch({ type: "snapshot", snapshot });
          if (syncNext) {
            syncNext = false;
            sendPlayback(playbackSyncFor(snapshot));
          }
          if (source === null) open(snapshot.seq);
        } while (again && !closed);
      } catch {
        if (!closed) {
          dispatch({ type: "connection", connection: "reconnecting" });
          retry = window.setTimeout(() => void load(true), RETRY_MS);
        }
      } finally {
        fetching = false;
      }
    };

    const onEvent = (message: MessageEvent<string>) => {
      let event: ServerEvent;
      try {
        event = JSON.parse(message.data) as ServerEvent;
      } catch {
        return;
      }
      const launch = message.lastEventId.split(".")[0] || stream || "";
      dispatch({ type: "event", event, stream: launch });
      for (const input of playbackInputsForEvent(event)) sendPlayback(input);
      // W83: the player was reset (its epochs only grow: a sync of an older scene would be ignored); the whole
      // snapshot of the scene now being directed follows, with its segments.
      if (event.kind === "scene.resumed") void load(true);
    };

    const open = (after: number) => {
      source = new EventSource(`/api/events?after=${after}`);
      source.onopen = () => {
        dispatch({ type: "connection", connection: "live" });
        if (dropped) {
          dropped = false;
          void load(true);
        }
      };
      source.onerror = () => {
        dropped = true;
        dispatch({ type: "connection", connection: "reconnecting" });
      };
      for (const kind of EVENT_KINDS) source.addEventListener(kind, onEvent as EventListener);
      source.addEventListener("resync", () => {
        dispatch({ type: "resync" });
        void load(true);
      });
      source.addEventListener("closed", () => dispatch({ type: "connection", connection: "stopped" }));
    };

    refresh.current = (sync: boolean) => void load(sync);
    void load(true);
    return () => {
      closed = true;
      window.clearTimeout(retry);
      source?.close();
    };
  }, [sendPlayback]);

  // Events change only part of the snapshot; re-read the whole of it (coalesced).
  useEffect(() => {
    if (model.refetch > 0) refresh.current(false);
  }, [model.refetch]);

  return [model, dispatch];
}
