// W53: the keyboard focus after an action whose own control goes away or is greyed out while it runs (the storyboard's
// Try again and picture history, a take switch, a redo sent from the History). Without this the focus fell to the page
// (document.body): a keyboard user lost their place, and a screen reader said nothing.
//
// While the action runs the focus is held on its container (the beat's card, the segment's takes; tabIndex -1, no
// scroll). When the container shows one of the action's next controls, enabled, the focus moves there. When the user
// has moved the focus elsewhere in the meantime, nothing is moved.
//
// W54: the History's Delete dialog gives the focus back when it closes: to the entry's Delete button when nothing was
// deleted; after a delete (the entry is gone once the list is read again) to the nearest entry still listed, else the
// History's own heading. W59: the scene list's Delete dialog does the same for its scenes.
//
// #151: an action whose result may land outside the window (the storyboard's suggested words at the top of a long card,
// a copy, a moved beat) also brings it in (``reveal``) as the focus moves there.

import { type RefObject, useEffect, useRef } from "react";

/** Where the focus is now, seen from the container that holds an action's next control. */
export type FocusPlace = "lost" | "held" | "moved"; // on the page itself, on the container, anywhere else

/** A control the action may hand the focus to (a CSS selector inside the container) and whether it is there, enabled. */
export interface FocusCandidate {
  selector: string;
  ready: boolean;
}

/** What to do now: focus that control, wait (the action is still running, or ``waiting``: what it changes is not on
 * screen yet), or give up (the user moved on). */
export function nextFocus(place: FocusPlace, candidates: FocusCandidate[], waiting = false): string | "wait" | "drop" {
  if (place === "moved") return "drop";
  if (waiting) return "wait";
  return candidates.find((c) => c.ready)?.selector ?? "wait";
}

/** W54: the items of a list around the one at ``at``, nearest first: those after it, then those before it. */
export function around<T>(items: T[], at: number): T[] {
  return at < 0 ? [...items] : [...items.slice(at + 1), ...items.slice(0, at).reverse()];
}

/** The selector of a control by its ``data-testid``. */
export function testId(id: string): string {
  return `[data-testid="${id}"]`;
}

function placeOf(container: HTMLElement): FocusPlace {
  const at = document.activeElement;
  if (!at || at === document.body) return "lost";
  return at === container ? "held" : "moved";
}

/** Whether the focus fell to the page (its control went away), so a control that appears may take it. */
export function focusLost(): boolean {
  const at = document.activeElement;
  return !at || at === document.body;
}

/** What is scrolled into the window (as little as needed) when the focus moves on: the control that takes it, or the
 * whole container. Without it nothing scrolls. */
export type Reveal = "control" | "container";

/** The focus after an action: ``hold(selectors)`` when the action starts; the first of ``selectors`` that shows, enabled,
 * in the container gets the focus. ``now``: the controls are already on screen (an effect after a render), so the focus
 * moves at once. ``until`` (W54): the focus waits on the container until it says what the action changed is on screen.
 * ``reveal``: that result is brought into the window as the focus moves there. The container gets ``tabIndex={-1}`` and
 * the ref. */
export function useFocusAfter<T extends HTMLElement>(): {
  container: RefObject<T | null>;
  hold: (selectors: string[], now?: boolean, until?: () => boolean, reveal?: Reveal) => void;
} {
  const container = useRef<T | null>(null);
  const wanted = useRef<{ selectors: string[]; until?: () => boolean; reveal?: Reveal } | null>(null);
  const settle = () => {
    const box = container.current;
    if (!wanted.current || !box) return;
    const { selectors, until, reveal } = wanted.current;
    const found = selectors.map((s) => box.querySelector<HTMLButtonElement>(s));
    const next = nextFocus(
      placeOf(box),
      selectors.map((selector, i) => ({ selector, ready: found[i] !== null && !found[i]!.disabled })),
      until !== undefined && !until(),
    );
    if (next === "wait") return;
    wanted.current = null;
    if (next === "drop") return;
    const control = found[selectors.indexOf(next)];
    if (reveal) (reveal === "container" ? box : control)?.scrollIntoView({ block: "nearest" });
    control?.focus({ preventScroll: true });
  };
  const hold = (selectors: string[], now = false, until?: () => boolean, reveal?: Reveal) => {
    wanted.current = { selectors, until, reveal };
    container.current?.focus({ preventScroll: true });
    if (now) settle();
  };
  // After every render: the action's next control may have just come back.
  useEffect(settle);
  return { container, hold };
}

// A control that moves its own container elsewhere (a take switch: the segment's takes are shown under the take that
// plays) hands the focus over to the container's next mount, by a key the two share.
const handOffs = new Map<string, string[]>();

/** The next mount of the container ``key`` takes the focus (``selectors``, as ``hold``). */
export function handOff(key: string, selectors: string[]): void {
  handOffs.set(key, selectors);
}

/** A hand-off waiting for the container ``key`` (taken once), or null. */
export function takeHandOff(key: string): string[] | null {
  const selectors = handOffs.get(key) ?? null;
  handOffs.delete(key);
  return selectors;
}
