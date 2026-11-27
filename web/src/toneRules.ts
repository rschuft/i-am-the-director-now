// Hold opening look (post-S13 T1): what the Settings switch and the direction hint say (pure).
// The server's view carries the texts (domain/tone_hold.py); these are the fallbacks for an older server.

export const TONE_HOLD_ON =
  "On: every new segment's overall brightness and colour are pulled back toward the scene's opening look (a small, bounded correction per segment). A direction that asks for a lighting change (director on) is not held back: its new look becomes the one held.";
export const TONE_HOLD_OFF = "Off: segments are shown as rendered; their brightness and colour can drift from segment to segment.";
/** The measured limitation (T1 acceptance failed), shown under the switch. */
export const TONE_HOLD_CAVEAT =
  "Experimental, off by default: in its measurement it kept the whole picture's brightness and colour at the opening look, but faces still darkened from segment to segment, on one scene much more than without it, because it cannot tell a scene that really changed (a bright window coming into view) from drift.";
export const TONE_DIRECT_HINT =
  "Hold opening look is on: with the director off, a lighting change you type is held back toward the scene's look. Turn the director on for it, or switch the hold off in Settings → Identity and look.";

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
