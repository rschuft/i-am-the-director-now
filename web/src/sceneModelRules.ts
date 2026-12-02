// The GPU bundle a scene renders on (pure).
//
// Every scene renders on the scene's usual bundle (the video model with the user's own files, the overrides), chosen
// when the scene starts; pending picks apply when a scene starts, is continued (W83) or is restored at launch, never
// inside a segment, and the opening's record is never rewritten. The page shows: a cast change's switch in the progress bar
// ("switching model…") and, in the history, each scene's bundle on its opening (and a segment's own bundle where it
// differs). W48a removed the readers of the records Ingredients (removed in W37) left.
//
// W25 (the Owner: "The history says 'Video model: default model' but my settings say the override is in place and
// used"): the history names what the scene's bundle was made of when the scene started, as recorded then (never from
// Settings now): the video model, then the overrides it included, in Settings > Models' names. W26: a record that does
// not list them shows no model line at all (never "no overrides", never "default"); its bundle ids stay in the Details
// disclosure.
//
// W85 (Q51): "other model files" is one thing on every page: the base model files plus the set of LoRA files, as the
// server keys them (a revision's `model_files`, its scene's `files`). A segment's bundle id also changes with a
// strength or with the actors' LoRAs fused for its cast; neither is another model file, so the note never compares ids.

import type { RevisionView, SceneModelView } from "./api";

export const NO_OVERRIDES_TEXT = "no overrides";

/** Whether a scene's record lists what its bundle was made of (``overrides`` absent: it does not). */
export function recorded(model: SceneModelView): boolean {
  return model.overrides !== null && model.overrides !== undefined && typeof model.overrides_text === "string";
}

/** What a scene's bundle was made of, in plain words (the server's list of its overrides, in Settings' names); null
 * when its record does not list them. */
export function modelName(model: SceneModelView): string | null {
  if (!recorded(model)) return null;
  const overrides = model.overrides_text;
  const name = model.video_model || "LTX";
  return `${name} · ${overrides ? `your overrides: ${overrides}` : NO_OVERRIDES_TEXT}`;
}

type ModelLineInput = Pick<RevisionView, "kind" | "gpu_bundle_id" | "scene_model" | "model_files">;

export const OTHER_FILES_TEXT = "Rendered with other model files than the scene's opening";

/** The history's model line for one revision, in plain words (W4: the bundle ids only in {@link historyModelIds}):
 * on a scene's opening the scene's model, elsewhere only that a segment's own files differ. */
export function historyModelLine(r: ModelLineInput): string | null {
  const model = r.scene_model ?? null;
  if (!model || !recorded(model)) return null; // a record that does not list them: no model line at all
  const opening = r.kind === "seeded_opening" || r.kind === "literal_anchor";
  if (opening) return `Video model: ${modelName(model)}`;
  return otherFiles(r) ? OTHER_FILES_TEXT : null;
}

/** Whether a revision rendered with other model files than its scene's opening (W85): both say which files, and they
 * differ. A record that does not say is never a difference. */
export function otherFiles(r: Pick<RevisionView, "scene_model" | "model_files">): boolean {
  const scene = r.scene_model?.files ?? null;
  const own = r.model_files ?? null;
  return scene !== null && own !== null && own !== scene;
}

/** The model ids for the Details disclosure: on a scene's opening, and where a segment's own bundle id differs (a
 * strength, its cast's LoRAs fused, other files; null: neither). Shown for a record without its parts too, which has
 * no {@link historyModelLine}. */
export function historyModelIds(r: ModelLineInput): string | null {
  const model = r.scene_model ?? null;
  if (!model) return null;
  const opening = r.kind === "seeded_opening" || r.kind === "literal_anchor";
  const differs = Boolean(r.gpu_bundle_id) && r.gpu_bundle_id !== model.bundle_id;
  if (!opening && !differs) return null;
  const own = differs ? `\nThis segment: ${r.gpu_bundle_id}` : "";
  return `Scene: ${model.bundle_id}${own}`;
}
