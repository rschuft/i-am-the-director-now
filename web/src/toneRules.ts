// Hold opening look (post-S13 T1): what the Settings switch and the direction hint say (pure).
// The server's view carries the texts (domain/tone_hold.py); these are the fallbacks for an older server.

export const TONE_HOLD_ON =
  "On: every new segment's overall brightness and colour are held to the scene's opening look (a small, bounded correction per segment), so the picture does not get darker and greyer segment by segment. A direction that asks for a lighting change (director on) is not held back: its new look becomes the one held.";
export const TONE_HOLD_OFF = "Off: segments are shown as rendered; their brightness and colour can drift from segment to segment.";
export const TONE_DIRECT_HINT =
  "Hold opening look is on: with the director off, a lighting change you type is held back toward the scene's look. Turn the director on for it, or switch the hold off in Settings.";

export interface ToneHoldLike {
  enabled: boolean;
  note?: string;
  direct_note?: string | null;
}

/** The note under the Settings switch. */
export function toneHoldNote(hold: ToneHoldLike | null | undefined): string {
  if (!hold) return TONE_HOLD_OFF;
  return hold.note || (hold.enabled ? TONE_HOLD_ON : TONE_HOLD_OFF);
}

/** The direction hint with the director off: only while the hold is on (null otherwise). */
export function toneDirectHint(hold: ToneHoldLike | null | undefined): string | null {
  if (!hold || !hold.enabled) return null;
  return hold.direct_note || TONE_DIRECT_HINT;
}
