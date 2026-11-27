// End-frame hold (post-S13 H1): the scene switch, the per-direction toggle and what the history says (pure).
// The UI calls it "Preserve styling" (Owner decision 2026-11-23); the code and the API keep "hold".

export const HOLD_LABEL = "Preserve styling";
// W6b: with a scene, two switches: this direction's (a one-off) and the whole scene's (every direction's default).
export const DIRECTION_HOLD_LABEL = "This direction: preserve styling";
export const SCENE_HOLD_LABEL = "Whole scene: preserve styling";
export const HOLD_TOOLTIP =
  "Ends each segment on a frame matched to the scene's look, so lighting, faces and clothes don't drift. Turn it off for a direction that should change them.";

export interface SceneHoldLike {
  enabled: boolean;
  available?: boolean;
  model_note?: string;
}

export interface RenderHoldLike {
  requested: boolean;
  held: boolean;
  reason_text?: string | null;
  detail?: string | null;
  end_state?: string | null;
}

/** The direction toggle's default: the scene's switch (off without a scene or an older server). */
export function directionHoldDefault(scene: SceneHoldLike | null | undefined): boolean {
  return Boolean(scene?.enabled);
}

/** The hint under the direction bar while a direction is to be held but nothing can hold it (null otherwise). */
export function holdUnavailableHint(scene: SceneHoldLike | null | undefined, directionHold: boolean): string | null {
  if (!scene || !directionHold || scene.available !== false) return null;
  return `Preserve styling is on, but ${scene.model_note || "no image model that can preserve styling is installed."} The direction renders without it.`;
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
