// End-frame hold (post-S13 H1): the scene switch, the per-direction toggle and what the history says (pure).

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
  return `Hold is on, but ${scene.model_note || "no hold-capable image model is installed"} The direction renders unheld.`;
}

/** The history pill: "held", "not held" for a requested hold that was released, nothing for an unrequested one. */
export function holdPill(hold: RenderHoldLike | null | undefined): { text: string; held: boolean } | null {
  if (!hold || !hold.requested) return null;
  return hold.held ? { text: "held", held: true } : { text: "not held", held: false };
}

/** The history note: the end state of a held render, or why a requested hold was released. */
export function holdNote(hold: RenderHoldLike | null | undefined): string | null {
  if (!hold || !hold.requested) return null;
  if (hold.held) return hold.end_state ? `Held toward: “${hold.end_state}”` : "Held.";
  const reason = hold.reason_text || "Not held.";
  return hold.detail ? `${reason} (${hold.detail})` : reason;
}
