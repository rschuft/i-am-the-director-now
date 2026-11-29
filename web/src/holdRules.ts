// End-frame hold (H1, "Preserve styling"): what the history says about an earlier build's held renders (pure).
// Post-S13 W41 superseded it with end keyframes (keyframeRules.ts): its switches are gone; its records still read.

export interface RenderHoldLike {
  requested: boolean;
  held: boolean;
  reason_text?: string | null;
  detail?: string | null;
  end_state?: string | null;
}

/** The history pill: "styling preserved", "not preserved" for a requested hold that was released, nothing for an
 * unrequested one. */
export function holdPill(hold: RenderHoldLike | null | undefined): { text: string; held: boolean } | null {
  if (!hold || !hold.requested) return null;
  return hold.held ? { text: "styling preserved", held: true } : { text: "not preserved", held: false };
}

/** The history note: the end state of a held render, or why a requested hold was released. */
export function holdNote(hold: RenderHoldLike | null | undefined): string | null {
  if (!hold || !hold.requested) return null;
  if (hold.held) return hold.end_state ? `Styling preserved toward: “${hold.end_state}”` : "Styling preserved.";
  const reason = hold.reason_text || "Styling not preserved.";
  return hold.detail ? `${reason} (${hold.detail})` : reason;
}
