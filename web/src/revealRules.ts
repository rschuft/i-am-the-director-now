// How far the page moves to show a message that just appeared below the button the user pressed (pure). Positions are in
// the window, in px.

export interface Span {
  top: number;
  bottom: number;
}

// While the work runs, what is above the button can change by a line (the status bar says which model loads, and takes
// another line for it in a narrow window), which pushes a button at the window's edge out of it.
const NEAR = 48;

/** Whether the user still has the button in front of them: it is in ``view``, the visible part of the window, or at its
 * edge. */
export function atButton(button: Span, view: Span): boolean {
  return button.bottom > view.top - NEAR && button.top < view.bottom + NEAR;
}

/** How far the page scrolls (down: more than 0) so that all of ``line`` is in ``view``: just as far as it is cut off, and
 * never so far that its first line leaves at the top. */
export function revealBy(line: Span, view: Span): number {
  if (line.bottom > view.bottom) return Math.min(Math.ceil(line.bottom - view.bottom), Math.floor(line.top - view.top));
  return line.top < view.top ? Math.floor(line.top - view.top) : 0;
}
