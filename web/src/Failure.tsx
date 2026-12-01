// Why something the user started did not work, below the button that started it.
//
// The user's task: "I pressed this button, it failed, and I need to know why and what to do next." So the message comes
// directly below that button, where the line about the work was while it ran, and the page moves by just what hides any
// of it. When the user has scrolled away from the button, the page stays where it is. Nothing is covered, and the focus
// stays where it is. A message belongs to one attempt: the next one in the panel takes it away, and so does what makes it
// untrue (another scene, a finished download). A panel starts without one, and shows none of an attempt from before.

import { type RefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { TRY_AGAIN, withoutTryAgain } from "./errorWords";
import { DOWNLOAD_DONE_EVENT } from "./ModelsGate";
import { usePauseRefusal, visible } from "./PauseLine";
import { atButton, revealBy } from "./revealRules";

/** The ref of a message: whenever ``shown`` changes to something, all of the message is brought into the window, but only
 * while the user is at ``button``. */
export function useReveal<T extends HTMLElement>(shown: unknown, button: RefObject<HTMLElement | null>): RefObject<T | null> {
  const message = useRef<T>(null);
  useLayoutEffect(() => {
    if (!shown || !message.current || !button.current?.isConnected) return;
    const view = visible();
    if (!atButton(button.current.getBoundingClientRect(), view)) return;
    const by = revealBy(message.current.getBoundingClientRect(), view);
    if (by !== 0) window.scrollBy({ top: by, behavior: "instant" });
  }, [shown, button]);
  return message;
}

interface Failed {
  at: string;
  text: string;
  button: HTMLElement | null;
  downloading: boolean;
}

/** One press of a button: what to call when it did not work. ``downloading``: its model is downloaded first, so the
 * message goes when that is done. */
export interface Attempt {
  fail: (text: string | null, downloading?: boolean) => void;
}

export interface Failures {
  shown: Failed | null;
  /** The user pressed ``button``: the earlier message goes. ``at``: the place below it (see :func:`FailureLine`). */
  begin: (at: string, button: HTMLElement | null) => Attempt;
  clear: () => void; // the message is not true any more
  reset: () => void; // a panel opens: nor is any that is still to come of the attempts so far
}

/** The message of one panel: there is one at a time. ``paused``: why rendering is paused. */
export function useFailures(paused: string | null): Failures {
  const [shown, setShown] = useState<Failed | null>(null);
  const attempts = useRef(0);
  const latest = useRef(new Map<string, number>());
  const begin = useCallback((at: string, button: HTMLElement | null): Attempt => {
    const attempt = ++attempts.current;
    latest.current.set(at, attempt);
    setShown(null);
    return {
      fail: (text, downloading = false) => {
        if (latest.current.get(at) === attempt) setShown({ at, text: text?.trim() || `It did not work. ${TRY_AGAIN}`, button, downloading });
      },
    };
  }, []);
  const clear = useCallback(() => setShown(null), []);
  usePauseRefusal(shown?.text, paused, clear);
  const reset = useCallback(() => {
    latest.current.clear();
    setShown(null);
  }, []);
  useEffect(() => {
    const done = () => setShown((now) => (now?.downloading ? null : now));
    window.addEventListener(DOWNLOAD_DONE_EVENT, done);
    return () => window.removeEventListener(DOWNLOAD_DONE_EVENT, done);
  }, []);
  return { shown, begin, clear, reset };
}

/** Where the message of the buttons that use the place ``at`` comes: right below them. */
export function FailureLine({ failures, at, testId, paused }: { failures: Failures; at: string; testId: string; paused: string | null }) {
  const failed = failures.shown?.at === at ? failures.shown : null;
  const button = useRef<HTMLElement | null>(null);
  button.current = failed?.button ?? null;
  const line = useReveal<HTMLParagraphElement>(failed, button);
  if (!failed) return null;
  return (
    <p ref={line} className="field-error" role="alert" data-testid={testId} data-at={at}>
      {paused === null ? failed.text : withoutTryAgain(failed.text)}
    </p>
  );
}
