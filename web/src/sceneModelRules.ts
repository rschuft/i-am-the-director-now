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
// Settings now): the video model, then the overrides it included, in Settings > Models' names. W26 (the Owner clears
// his history): a scene of an earlier build, whose record does not list them, shows no model line at all (never "no
// overrides", never "default"); its bundle ids stay in the Details disclosure.

import type { RevisionView, SceneModelView } from "./api";

export const SWITCHING_PHASE = "switching_model";
export const SWITCHING_TEXT = "switching model…";
export const NEXT_SCENE_NOTE =
  "Applies to the next scene: a scene that uses Ingredients renders on the official LTX transformer, and a scene never switches models midway.";
export const OFFICIAL_NAME = "official LTX transformer (Ingredients)";
export const NO_OVERRIDES_TEXT = "no overrides";

/** Whether a scene's record lists what its bundle was made of (an earlier build's does not: ``overrides`` absent). */
export function recorded(model: SceneModelView): boolean {
  return model.overrides !== null && model.overrides !== undefined && typeof model.overrides_text === "string";
}

/** The notice under the direction bar for the current scene's model; null when there is nothing to say. */
export function sceneModelNotice(model: SceneModelView | null | undefined): { text: string; released: boolean } | null {
  if (!model || !model.note) return null;
  return { text: model.note, released: !model.ingredients && Boolean(model.reason) };
}

/** What a scene's bundle was made of, in plain words (the server's list of its overrides, in Settings' names); null
 * when its record does not list them. */
export function modelName(model: SceneModelView): string | null {
  if (!recorded(model)) return null;
  const overrides = model.overrides_text;
  if (model.ingredients) return overrides ? `${OFFICIAL_NAME} · your overrides kept: ${overrides}` : OFFICIAL_NAME;
  const name = model.video_model || "LTX";
  return `${name} · ${overrides ? `your overrides: ${overrides}` : NO_OVERRIDES_TEXT}`;
}

type ModelLineInput = Pick<RevisionView, "kind" | "gpu_bundle_id" | "scene_model">;

export const OTHER_FILES_TEXT = "Rendered with other model files than the scene's opening";

/** The history's model line for one revision, in plain words (W4: the bundle ids only in {@link historyModelIds}):
 * on a scene's opening the scene's model, elsewhere only that a segment's own files differ. */
export function historyModelLine(r: ModelLineInput): string | null {
  const model = r.scene_model ?? null;
  if (!model || !recorded(model)) return null; // an earlier build's record: no model line at all
  const opening = r.kind === "seeded_opening" || r.kind === "literal_anchor";
  if (opening) {
    const why = !model.ingredients && model.reason ? ` · Ingredients released: ${model.reason}` : "";
    return `Video model: ${modelName(model)}${why}`;
  }
  if (r.gpu_bundle_id && r.gpu_bundle_id !== model.bundle_id) return OTHER_FILES_TEXT;
  return null;
}

/** The model ids for the Details disclosure: on a scene's opening, and where a segment's own files differ (null:
 * neither). Shown for a scene of an earlier build too, which has no {@link historyModelLine}. */
export function historyModelIds(r: ModelLineInput): string | null {
  const model = r.scene_model ?? null;
  if (!model) return null;
  const opening = r.kind === "seeded_opening" || r.kind === "literal_anchor";
  const differs = Boolean(r.gpu_bundle_id) && r.gpu_bundle_id !== model.bundle_id;
  if (!opening && !differs) return null;
  const own = differs ? `\nThis segment: ${r.gpu_bundle_id}` : "";
  return `Scene: ${model.bundle_id}${own}`;
}
