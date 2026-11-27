// Hold opening look: what the Settings switch and the direction hint say (pure).
// The server's view carries the texts (domain/tone_hold.py); these are the fallbacks for an older server.

export const TONE_HOLD_ON =
  "On: each new segment's brightness and colour are pulled back toward the opening look (a small correction per segment). A lighting change you ask for with the director on is kept: its new look is held from then on.";
export const TONE_HOLD_OFF = "Off: segments keep the brightness and colour they were rendered with, which can drift.";
/** The measured limitation (T1 acceptance failed), shown under the switch. */
export const TONE_HOLD_CAVEAT =
  "Experimental, off by default: in its test the picture kept its opening brightness and colour, but faces still darkened, on one scene more than without it. It cannot tell a real change (a window coming into view) from drift.";
export const TONE_DIRECT_HINT =
  "Hold opening look is on: with the director off, a lighting change you type is held back. Turn the director on for it, or switch the hold off in Settings → Identity and look.";

export interface ToneHoldLike {
  enabled: boolean;
  note?: string;
  caveat?: string;
  direct_note?: string | null;
}

/** The note under the Settings switch. */
export function toneHoldNote(hold: ToneHoldLike | null | undefined): string {
  if (!hold) return TONE_HOLD_OFF;
  return hold.note || (hold.enabled ? TONE_HOLD_ON : TONE_HOLD_OFF);
}

/** The caveat under the Settings switch. */
export function toneHoldCaveat(hold: ToneHoldLike | null | undefined): string {
  return hold?.caveat || TONE_HOLD_CAVEAT;
}

/** The direction hint with the director off: only while the hold is on (null otherwise). */
export function toneDirectHint(hold: ToneHoldLike | null | undefined): string | null {
  if (!hold || !hold.enabled) return null;
  return hold.direct_note || TONE_DIRECT_HINT;
}
