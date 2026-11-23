// Keyboard rule of the player (post-S13 D7): the space bar pauses and resumes playback, except where the
// space already means something - typing in a field, or pressing a focused button, switch or link (a
// focused Pause button handles the space itself) - and except inside a modal dialog (Settings, Cast).

/** The part of an event target this rule reads (an element, or anything else). */
interface TargetLike {
  tagName?: unknown;
  isContentEditable?: unknown;
  getAttribute?: unknown;
  closest?: unknown;
}

const OWN_SPACE_TAGS = new Set(["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A", "SUMMARY", "OPTION"]);
const OWN_SPACE_ROLES = new Set(["button", "switch", "radio", "checkbox", "textbox", "slider", "menuitem", "tab", "link"]);

export function spaceTogglesPause(key: string, target: EventTarget | null, repeatOrComposing = false): boolean {
  if (key !== " " || repeatOrComposing) return false;
  const el = target as TargetLike | null;
  if (el && typeof el.tagName === "string") {
    if (OWN_SPACE_TAGS.has(el.tagName.toUpperCase())) return false;
    if (el.isContentEditable === true) return false;
    const role = typeof el.getAttribute === "function" ? (el.getAttribute as (n: string) => string | null).call(el, "role") : null;
    if (role && OWN_SPACE_ROLES.has(role)) return false;
    if (typeof el.closest === "function" && (el.closest as (s: string) => unknown).call(el, "[aria-modal='true']")) {
      return false;
    }
  }
  return true;
}
