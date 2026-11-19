// Scene reference images (post-S13 I4): the set's rules as the page checks them before sending (pure).
// The server checks the same rules again (domain/references.py); these only spare a round trip.

export type ReferenceRole = "subject" | "background";

export const MAX_REFERENCES = 5;
export const MAX_SUBJECTS = 4;
export const MAX_LABEL_CHARS = 40;
export const USE_NOTE = "Used for the scene description; identity hold needs the reference adapter";

/** The panel's status line (the server's identity-hold status), ending in exactly one full stop. */
export function statusLine(status: string | null | undefined): string {
  const text = (status || USE_NOTE).trim().replace(/[.\s]+$/, "");
  return `${text}. Changes apply from the next segment.`;
}

/** What the Settings switch says about identity hold (post-S13 I5). */
export function identityHoldNote(hold: { enabled: boolean; available: boolean; note?: string } | null | undefined): string {
  if (!hold || !hold.available) {
    const reason = (hold?.note || "No reference adapter is installed.").replace(/^Identity hold is unavailable:\s*/, "");
    return `Unavailable: ${reason}`;
  }
  return hold.enabled
    ? "On: from the next segment, the scene's reference images (or, with none, the starting image) condition every render through the reference adapter."
    : "Off: reference images only describe the scene. Turn it on to condition renders on them from the next segment.";
}

/** The measured limitation shown under the switch while the adapter is available (I5 measurement). */
export const IDENTITY_HOLD_CAVEAT =
  "Experimental: in the I5 test it kept the opening face closer but did not stop the drift, and a new segment often started with a broken frame and a jump. Off by default.";

export interface LabelledRole {
  label: string;
  role: ReferenceRole;
}

/** The label as the server stores it: whitespace collapsed and trimmed. */
export function normalizedLabel(label: string): string {
  return label.split(/\s+/).filter(Boolean).join(" ");
}

/** Why one label is not acceptable among ``others`` (the other labels of the set), or null. */
export function labelProblem(label: string, others: string[]): string | null {
  const text = normalizedLabel(label);
  if (!text) return "Give each reference a short label, for example a name.";
  if (text.length > MAX_LABEL_CHARS) return `A label is at most ${MAX_LABEL_CHARS} characters.`;
  if (/[<>{}\u0000-\u001f\u007f]/.test(text)) return "A label cannot contain < > { } or control characters.";
  const folded = text.toLocaleLowerCase();
  if (others.some((o) => normalizedLabel(o).toLocaleLowerCase() === folded)) return `Two references are labelled “${text}”.`;
  return null;
}

/** Why a whole set is not acceptable, or null. */
export function setProblem(items: LabelledRole[]): string | null {
  if (items.length > MAX_REFERENCES) return `A scene has at most ${MAX_REFERENCES} references.`;
  if (items.filter((i) => i.role === "subject").length > MAX_SUBJECTS) return `At most ${MAX_SUBJECTS} references are subjects.`;
  if (items.filter((i) => i.role === "background").length > 1) return "At most one reference is the background.";
  for (let i = 0; i < items.length; i++) {
    const others = items.filter((_, j) => j !== i).map((o) => o.label);
    const problem = labelProblem(items[i].label, others);
    if (problem) return problem;
  }
  return null;
}

/** Whether one more reference of ``role`` fits the set. */
export function canAdd(items: { role: ReferenceRole }[], role: ReferenceRole): boolean {
  if (items.length >= MAX_REFERENCES) return false;
  const count = items.filter((i) => i.role === role).length;
  return role === "subject" ? count < MAX_SUBJECTS : count < 1;
}

/** ``list`` with the item at ``index`` moved by ``delta`` places (clamped); a new array. */
export function moved<T>(list: readonly T[], index: number, delta: number): T[] {
  const out = [...list];
  const target = Math.max(0, Math.min(out.length - 1, index + delta));
  if (index < 0 || index >= out.length || target === index) return out;
  const [item] = out.splice(index, 1);
  out.splice(target, 0, item);
  return out;
}

/** The one-line summary of the panel: the labels in slot order, or the default. */
export function summaryText(slots: { label: string; status: string }[], implicitLabel: string): string {
  if (slots.length === 0) return `None: the ${implicitLabel.toLocaleLowerCase()} is reference 1`;
  return slots.map((s) => (s.status === "ok" ? s.label : `${s.label} (${s.status})`)).join(" · ");
}

export function roleText(role: string): string {
  return role === "background" ? "Background" : "Subject";
}

export function statusText(status: string): string | null {
  if (status === "missing") return "Image missing: left out of new segments";
  if (status === "altered") return "Image changed on disk: left out of new segments";
  return null;
}
