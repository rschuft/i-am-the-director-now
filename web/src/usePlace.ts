// W86 (ADR 0033): the pictures the server keeps for what the user prepares. The page holds none of them: it reads each
// place from the server (at its first showing, when the scene changes, after each change it makes) and asks the server
// for every change, so a restart, another tab or a closed panel shows the same.

import { useCallback, useEffect, useRef, useState } from "react";
import { type EndPicturePlace, fetchPlace, type KeyframeView, putPlace } from "./apiKeyframes";
import { fetchStoryboard, removeStoryboardStart } from "./apiStoryboard";
import { keptResult, type StartResultView } from "./startRules";

/** The end-picture place ``scope`` (``scene``: the current scene's next direction; ``new``: the next new scene's
 * opening), read again whenever ``key`` changes (the scene and the server's ``pictures_seq``, W86: another tab's change
 * too; null: there is none, nothing is read). ``use`` makes a
 * picture the one in use (or null: Remove) on the server; it rejects when the server refused (nothing changed). */
export function usePlace(scope: "scene" | "new", key: string | number | null): {
  place: EndPicturePlace | null;
  reload: () => Promise<void>;
  use: (next: KeyframeView | null) => Promise<void>;
} {
  const [place, setPlace] = useState<EndPicturePlace | null>(null);
  const turn = useRef(0); // a read that answers after a newer one, or after a change, is dropped
  const reload = useCallback(async () => {
    const mine = ++turn.current;
    if (key === null) {
      setPlace(null);
      return;
    }
    try {
      const next = await fetchPlace(scope);
      if (mine === turn.current) setPlace(next);
    } catch {
      if (mine === turn.current) setPlace(null); // no scene any more: nothing to show
    }
  }, [scope, key]);
  useEffect(() => {
    void reload();
  }, [reload]);
  const use = useCallback(
    async (next: KeyframeView | null) => {
      const mine = ++turn.current;
      const placed = await putPlace(scope, next?.id ?? null);
      if (mine === turn.current) setPlace(placed);
    },
    [scope],
  );
  return { place, reload, use };
}

/** W86 (ruling C4): the kept starting picture (the next new scene's storyboard ``start``, made by Fit or Generate), as
 * the starting-image panel shows a made picture; ``remove`` is the user's Remove. */
export function useKeptStart(seq = 0): { kept: StartResultView | null; reload: () => Promise<void>; remove: () => Promise<void> } {
  const [kept, setKept] = useState<StartResultView | null>(null);
  const turn = useRef(0);
  const reload = useCallback(async () => {
    const mine = ++turn.current;
    try {
      const board = await fetchStoryboard("new");
      if (mine === turn.current) setKept(keptResult(board.start));
    } catch {
      // the panel shows what it had; the next change reads it again
    }
  }, []);
  useEffect(() => {
    void reload();
  }, [reload, seq]); // read again when another tab (or the server) changed it
  const remove = useCallback(async () => {
    const mine = ++turn.current;
    const board = await removeStoryboardStart();
    if (mine === turn.current) setKept(keptResult(board.start));
  }, []);
  return { kept, reload, remove };
}
