// The pause line: why rendering is paused and what to do, while a starting image or a training has the whole GPU.
//
// It is at the bottom of the window wherever the user has scrolled, so it is on screen with every control the pause
// greys out, and it is the only place that says it. It takes no room in the page, so nothing moves when a pause starts
// or ends. Only when it would cover something the user needs does the page scroll then, by just that: first the field or
// control they are in, and then the controls it explains, as far as none of them leaves the window for another.

import { type MouseEvent, useEffect, useLayoutEffect, useRef } from "react";
import { uncoverBy } from "./castRules";
import type { Span } from "./revealRules";
import { pausedNext } from "./storyboardRules";

const LINE = "pause-line";

/** The part of the window nothing covers. */
export function visible(): Span {
  const line = document.querySelector(`.${LINE}`);
  const height = document.documentElement.clientHeight;
  return { top: 0, bottom: line ? Math.min(height, line.getBoundingClientRect().top) : height };
}

/** How far the page scrolls so that the line covers neither ``own``, the field or control the user is in, nor any of
 * ``controls``: never so far that one of them leaves at the top, but ``own`` comes first. Positions in the window, in
 * px. */
export function makeRoom(line: Span, controls: Span[], own: Span | null): number {
  const inWindow = (c: Span) => c.top >= -1 && c.bottom <= line.bottom + 1; // (all of it; positions have fractions)
  const need = (c: Span) => Math.ceil(uncoverBy(c, line, 0));
  const seen = [...controls, ...(own ? [own] : [])].filter(inWindow);
  const by = Math.min(Math.max(0, ...seen.map(need)), ...seen.map((c) => Math.max(0, Math.floor(c.top))));
  return Math.max(by, own && inWindow(own) ? need(own) : 0);
}

export function PauseLine({ paused }: { paused: string | null }) {
  const line = useRef<HTMLParagraphElement>(null);
  const text = paused === null ? null : pausedNext(paused);
  useLayoutEffect(() => {
    if (!text || !line.current) return;
    const at = document.activeElement;
    const own = at instanceof HTMLElement && at.closest("main") ? at.getBoundingClientRect() : null;
    const explained = [...document.querySelectorAll<HTMLButtonElement>("main button")]
      .filter((b) => b.title === text && b.checkVisibility())
      .map((b) => b.getBoundingClientRect());
    const by = makeRoom(line.current.getBoundingClientRect(), explained, own);
    if (by > 0) window.scrollBy({ top: by, behavior: "instant" });
  }, [text]);
  if (!text) return null;
  return (
    <p ref={line} className={LINE} role="status" data-testid="renders-paused">
      {text}
    </p>
  );
}

/** What greys out a button the app would refuse while rendering is paused. It is not ``disabled``, as the browser would
 * take the keyboard's focus away from it: the focus stays there through the pause, and its title says why. The page
 * ignores it (:func:`ignoreGreyedOut`). */
export function greyedOut(paused: string | null): { "aria-disabled"?: true; title?: string } {
  return paused === null ? {} : { "aria-disabled": true, title: pausedNext(paused) };
}

/** The page's own click handler, before any other: a greyed-out button does nothing (Enter and Space click it too, and
 * so does Enter in a field of its form). */
export function ignoreGreyedOut(event: MouseEvent): void {
  if (!(event.target instanceof Element) || !event.target.closest('button[aria-disabled="true"]')) return;
  event.preventDefault();
  event.stopPropagation();
}

/** An error that only says rendering is paused (the app refused something before this page knew): it goes when the page
 * knows, as its pause line says it, and when the pause is over. ``clear`` takes it away. */
export function usePauseRefusal(error: string | null | undefined, paused: string | null, clear: () => void): void {
  const reason = useRef<string | null>(null);
  if (paused !== null) reason.current = paused;
  useEffect(() => {
    if (error && reason.current !== null && error.includes(reason.current)) clear();
  }, [error, paused]); // eslint-disable-line react-hooks/exhaustive-deps
}
