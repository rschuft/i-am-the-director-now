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

type ModelLineInput = Pick<RevisionView, "kind" | "gpu_bundle_id" | "scene_model">;

export const OTHER_FILES_TEXT = "Rendered with other model files than the scene's opening";

/** The history's model line for one revision, in plain words (W4: the bundle ids only in {@link historyModelIds}):
 * on a scene's opening the scene's model, elsewhere only that a segment's own files differ. */
export function historyModelLine(r: ModelLineInput): string | null {
  const model = r.scene_model ?? null;
  const opening = r.kind === "seeded_opening" || r.kind === "literal_anchor";
  if (opening && model) {
    const why = !model.ingredients && model.reason ? ` · Ingredients released: ${model.reason}` : "";
    return `Video model: ${modelName(model)}${why}`;
  }
  if (r.gpu_bundle_id && model && r.gpu_bundle_id !== model.bundle_id) return OTHER_FILES_TEXT;
  return null;
}

/** The model ids behind {@link historyModelLine}, for its Details disclosure (null: no line). */
export function historyModelIds(r: ModelLineInput): string | null {
  const model = r.scene_model ?? null;
  if (!model || !historyModelLine(r)) return null;
  const own = r.gpu_bundle_id && r.gpu_bundle_id !== model.bundle_id ? `\nThis segment: ${r.gpu_bundle_id}` : "";
  return `Scene: ${model.bundle_id}${own}`;
}
