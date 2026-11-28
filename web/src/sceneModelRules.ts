// The GPU bundle a scene renders on (pure).
//
// A scene that uses Ingredients renders on the official LTX transformer; every other scene on the scene's usual
// bundle (the video model with the user's own files, the overrides). The choice is made when the scene starts and
// never changes inside it. The page shows: the switch in the progress bar ("switching model…"), the scene's model under
// the direction bar (official, or Ingredients released and why), and in the history each scene's bundle on its opening
// (and a segment's own bundle where it differs).
//
// W25 (the Owner: "The history says 'Video model: default model' but my settings say the override is in place and
// used"): the history names what the scene's bundle was made of when the scene started, as recorded then (never from
// Settings now): the video model, then the overrides it included, in Settings > Models' names. A scene of an earlier
// build, whose record does not list them, says so instead of claiming the default.

import type { RevisionView, SceneModelView } from "./api";

export const SWITCHING_PHASE = "switching_model";
export const SWITCHING_TEXT = "switching model…";
export const NEXT_SCENE_NOTE =
  "Applies to the next scene: a scene that uses Ingredients renders on the official LTX transformer, and a scene never switches models midway.";
export const OFFICIAL_NAME = "official LTX transformer (Ingredients)";
export const UNRECORDED_TEXT = "the one in use when this scene started (its record does not list the overrides)";
export const NO_OVERRIDES_TEXT = "no overrides";

/** The notice under the direction bar for the current scene's model; null when there is nothing to say. */
export function sceneModelNotice(model: SceneModelView | null | undefined): { text: string; released: boolean } | null {
  if (!model || !model.note) return null;
  return { text: model.note, released: !model.ingredients && Boolean(model.reason) };
}

/** What a scene's bundle was made of, in plain words (the server's list of its overrides, in Settings' names). */
export function modelName(model: SceneModelView): string {
  const overrides = model.overrides_text;
  if (model.ingredients) return overrides ? `${OFFICIAL_NAME} · your overrides kept: ${overrides}` : OFFICIAL_NAME;
  if (overrides === null || overrides === undefined) return UNRECORDED_TEXT;
  const name = model.video_model || "LTX";
  return `${name} · ${overrides ? `your overrides: ${overrides}` : NO_OVERRIDES_TEXT}`;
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
