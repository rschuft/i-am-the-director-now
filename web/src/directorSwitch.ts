// The director switch's one state for the whole page (W59): the direction bar, the starting image's panel, the
// storyboards and a redo all read it, so they agree.
//
// The user's choice wins: the stored one (this browser's localStorage), or one made on this page when storage is not
// available. Without a choice the server's default applies (``director`` of GET /api/page-rules: off on a PC too small
// for the director beside the video model, ADR 0030). The page keeps no threshold and no default of its own: until the
// server answered, the switch is unknown (null), and the page shows no switch and sends nothing. The default is never
// stored; only a click is.

import { useSyncExternalStore } from "react";

export const DIRECTOR_KEY = "iatdn.director";

/** ``director`` of GET /api/page-rules. */
export interface DirectorRules {
  default_on: boolean;
  off_note: string | null; // the line while it is off because nobody chose (a small PC)
  on_note: string | null; // the line while it is on (a small PC)
}

/** A stored value as a choice: "on" or "off"; anything else (or nothing) is no choice. */
export function storedChoice(raw: string | null): boolean | null {
  return raw === "on" ? true : raw === "off" ? false : null;
}

/** Whether the director is on: the user's choice, else the server's default, else null (not known yet). */
export function resolveDirector(choice: boolean | null, rules: DirectorRules | null): boolean | null {
  return choice ?? (rules === null ? null : rules.default_on);
}

/** The line beside the main switch: on a small PC, why it is off by default, or what on takes; else none. */
export function directorNote(choice: boolean | null, rules: DirectorRules | null): string | null {
  if (rules === null) return null;
  const on = resolveDirector(choice, rules);
  if (on) return rules.on_note;
  return choice === null ? rules.off_note : null; // the user turned it off: nothing to explain
}

/** ``director`` of the rules answer; an answer without a well-formed one is the app's usual default, on. */
export function parsedDirectorRules(body: unknown): DirectorRules {
  const d = (body as { director?: Record<string, unknown> } | null)?.director;
  const text = (v: unknown) => (typeof v === "string" && v ? v : null);
  if (!d || typeof d.default_on !== "boolean") return { default_on: true, off_note: null, on_note: null };
  return { default_on: d.default_on, off_note: text(d.off_note), on_note: text(d.on_note) };
}

function readChoice(): boolean | null {
  try {
    return storedChoice(window.localStorage.getItem(DIRECTOR_KEY));
  } catch {
    return null; // no storage (a private window, blocked site data): no stored choice
  }
}

let choice: boolean | null = readChoice();
let rules: DirectorRules | null = null;
const listeners = new Set<() => void>();

function changed(): void {
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Whether the director is on now (null: not known yet). */
export function directorNow(): boolean | null {
  return resolveDirector(choice, rules);
}

/** The user's click: remembered in this browser (when it can be), and for this page either way. */
export function chooseDirector(on: boolean): void {
  choice = on;
  try {
    window.localStorage.setItem(DIRECTOR_KEY, on ? "on" : "off");
  } catch {
    // not remembered; the choice still applies to this page
  }
  changed();
}

/** Takes the director's part of the server's rules answer (any answer: then the switch is known). */
export function applyDirectorRules(body: unknown): void {
  rules = parsedDirectorRules(body);
  changed();
}

export function useDirectorOn(): boolean | null {
  return useSyncExternalStore(subscribe, directorNow, directorNow);
}

const noteNow = () => directorNote(choice, rules);

export function useDirectorNote(): string | null {
  return useSyncExternalStore(subscribe, noteNow, noteNow);
}
