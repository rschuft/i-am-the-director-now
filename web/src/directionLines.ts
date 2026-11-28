// The direction box's quick lines (pure; App.tsx and References.tsx use them). The Owner (2026-11-27): "Camera
// motion is another operation like cast member placement"; "The camera directions could inject into the prompt
// input box so they work with director or without". A pick or a cast change only adds an ordinary sentence of the
// user's text on its own line at the end of the box: it never replaces or reorders what is there, nothing is sent,
// and the app reads nothing back out of it.

/** The camera moves of the direction row's menu: the menu's label and the sentence it adds (plain prose; the
 * vendored LTX-2.5 guide: "If the camera moves, say how and when it moves"). The wording is the one LTX-2.5 followed
 * better in W20's GPU smoke (dev/camera_w20/RESULTS.md): the pans, the tilt up and the orbit say where the view goes. */
export const CAMERA_MOVES: readonly { id: string; label: string; line: string }[] = [
  { id: "push-in", label: "Push in", line: "The camera slowly pushes in." },
  { id: "pull-back", label: "Pull back", line: "The camera slowly pulls back." },
  { id: "pan-left", label: "Pan left", line: "The camera pans left, sweeping sideways across the scene." },
  { id: "pan-right", label: "Pan right", line: "The camera pans right, sweeping sideways across the scene." },
  { id: "tilt-up", label: "Tilt up", line: "The camera tilts upward to look above the subject." },
  { id: "tilt-down", label: "Tilt down", line: "The camera tilts slowly down." },
  { id: "orbit", label: "Orbit", line: "The camera circles around the subject in a slow arc, showing them from the side." },
  { id: "follow", label: "Follow", line: "The camera follows the subject as they move." },
  { id: "handheld", label: "Handheld", line: "The camera is handheld, with a slight natural shake." },
  { id: "still", label: "Hold still", line: "The camera stays still." },
];

/** The text with ``line`` on its own new line at the end (the existing text is kept exactly as it is). */
export function withLine(text: string, line: string): string {
  if (text === "") return line;
  return text.endsWith("\n") ? text + line : `${text}\n${line}`;
}

/** The text without its last line that is exactly ``line`` (null: no line is exactly it any more). */
export function withoutLine(text: string, line: string): string | null {
  const lines = text.split("\n");
  const at = lines.lastIndexOf(line);
  if (at < 0) return null;
  lines.splice(at, 1);
  return lines.join("\n");
}

/** The sentence a cast change adds: the actor joins the scene or leaves it. */
export function castLine(name: string, joined: boolean): string {
  return joined ? `${name} walks into the scene.` : `${name} leaves the scene.`;
}

/** The direction box as the page holds it: its text, the line each cast member's last change added (by actor) and
 * how many lines were added (the box takes the focus after each). */
export interface DirectionDraft {
  text: string;
  inserted: Readonly<Record<string, string>>;
  added: number;
}

export const EMPTY_DRAFT: DirectionDraft = { text: "", inserted: {}, added: 0 };

/** The box after a send: empty, and the cast changes' lines went with the direction (none can be taken back). */
export function sent(draft: DirectionDraft): DirectionDraft {
  return { ...EMPTY_DRAFT, added: draft.added };
}

/** A line added at the end (a camera move). */
export function addLine(draft: DirectionDraft, line: string): DirectionDraft {
  return { ...draft, text: withLine(draft.text, line), added: draft.added + 1 };
}

/** A cast member's change. The opposite change made since the last send takes its own line back out when that line
 * is still exactly as added (an edited line is the user's: it stays, and this change adds its own line). */
export function castChange(draft: DirectionDraft, key: string, line: string): DirectionDraft {
  const earlier = draft.inserted[key];
  if (earlier !== undefined && earlier !== line) {
    const without = withoutLine(draft.text, earlier);
    if (without !== null) {
      const inserted = { ...draft.inserted };
      delete inserted[key];
      return { text: without, inserted, added: draft.added + 1 };
    }
  }
  return { text: withLine(draft.text, line), inserted: { ...draft.inserted, [key]: line }, added: draft.added + 1 };
}
