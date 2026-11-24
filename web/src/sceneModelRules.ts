// The GPU bundle a scene renders on (pure; post-S13 I8).
//
// A scene that uses Ingredients renders on the official LTX transformer; every other scene on the default bundle.
// The choice is made when the scene starts and never changes inside it. The page shows: the switch in the progress
// bar ("switching model…"), the scene's model under the direction bar (official, or Ingredients released and why),
// and in the history each scene's bundle on its opening (and a segment's own bundle where it differs).

import type { RevisionView, SceneModelView } from "./api";

export const SWITCHING_PHASE = "switching_model";
export const SWITCHING_TEXT = "switching model…";
export const NEXT_SCENE_NOTE =
  "Applies to the next scene: a scene that uses Ingredients renders on the official LTX transformer, and a scene never switches models midway.";

/** The notice under the direction bar for the current scene's model; null when there is nothing to say. */
export function sceneModelNotice(model: SceneModelView | null | undefined): { text: string; released: boolean } | null {
  if (!model || !model.note) return null;
  return { text: model.note, released: !model.ingredients && Boolean(model.reason) };
}

function modelName(model: SceneModelView): string {
  return model.ingredients ? "official LTX transformer (Ingredients)" : "default model";
}

/** The history's model line for one revision: on a scene's opening the scene's bundle, elsewhere only a differing one. */
export function historyModelLine(r: Pick<RevisionView, "kind" | "gpu_bundle_id" | "scene_model">): string | null {
  const model = r.scene_model ?? null;
  const opening = r.kind === "seeded_opening" || r.kind === "literal_anchor";
  if (opening && model) {
    const why = !model.ingredients && model.reason ? ` · Ingredients released: ${model.reason}` : "";
    return `Model ${model.bundle_id} · ${modelName(model)}${why}`;
  }
  if (r.gpu_bundle_id && model && r.gpu_bundle_id !== model.bundle_id) return `Rendered on ${r.gpu_bundle_id}`;
  return null;
}
