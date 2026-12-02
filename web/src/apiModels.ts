// Settings > Models in use: the models, their parts and LoRAs, and the picks.

import { call } from "./apiCore";

// --- Settings > Models in use ---------------------------------------------------------------------

/** One choice of a picker: a candidate's name, its label and where it is. */
export interface ModelOption {
  name: string;
  label: string;
  path: string;
}

/** A slot with more than one candidate: the user's pick (null: the first found) and the one in effect. */
export interface ModelPicker {
  key: string;
  options: ModelOption[];
  selected: string | null;
  in_effect: string | null;
  default: string | null;
  applies_to: string;
}

/** A LoRA switched on or off (default: what the app picks by role is on, a LoRA of no known role off). */
export interface LoraSwitch {
  key: string;
  on: boolean;
  default_on: boolean;
  set: boolean;
  applies_to: string;
}

/** An image LoRA's switch for one use (Generate, Fit, hold stills). */
export interface LoraUse {
  use: string; // generate | fit | stills
  label: string;
  key: string; // lora-use:<model>:<name>:<use>
  on: boolean;
  default_on: boolean;
  default_why: string;
  set: boolean; // switched for this use by hand
  carried: boolean; // the earlier single switch stands for this use
  in_use: boolean; // the use's next job takes it
  note: string | null; // on but not taken: why
  applies_to: string;
}

/** A LoRA's strength set in the app (W12): the value in effect and where it comes from ("app": set here,
 * "file": the LoRA's file, "default"), the range and its decimals (W12b), and when a change applies. Reset removes the
 * app's value. */
export interface StrengthControl {
  key: string; // lora-strength:<model>:<name> | actor-strength:<actor id>
  value: number;
  app: number | null;
  file: number | null;
  default: number;
  source: "app" | "file" | "default";
  source_label: string;
  min: number;
  max: number;
  decimals: number; // W12b: up to 3
  applies_to: string;
  note: string;
}

export interface ModelComponent {
  id: string;
  label: string;
  path: string | null;
  source: string; // override | system | default | lora | trained | none
  state: string; // in use | available | fallback | on | off | refused | replaced | disabled | not installed | none
  loaded: boolean | null; // the running process has this file (null: unknown / no process)
  loaded_path: string | null; // what is loaded instead, when it differs
  notes: string[];
  move_to: string | null;
  picker: ModelPicker | null;
  role: string | null;
  strength: number | null;
  switch: LoraSwitch | null;
  uses?: LoraUse[]; // an image LoRA's switch per use (generate, fit, stills)
  parts?: ModelPart[]; // a model's parts (image, video, language), each from the override or the system folder
  part_of?: string | null; // the id of the model row this file is a part of (shown under it, listed once)
  used_by?: string[]; // what uses this model ("the director", "scenes", "Generate", ...)
  strength_control?: StrengthControl | null; // a LoRA's strength, adjusted here (W12)
  download?: OptionalDownload | null; // an optional file not downloaded yet: its Download (S14)
}

/** An optional video model file (the official NVFP4 transformer): its name for the download and its size. */
export interface OptionalDownload {
  model: string;
  bytes: number | null;
  size_text: string;
}

export interface ModelPart {
  name: string; // model_index.json, transformer, text_encoder, vae, ...
  path: string;
  source: string; // override | system
}

export interface ModelBundleLine {
  planned: string;
  loaded: string | null;
  scene: string | null;
  pending: boolean; // information (its note), not something that needs the user's attention
  note: string;
  cast_loras?: string[]; // the actor LoRAs the running worker has fused for the current segment's cast
}

export interface ModelGroup {
  id: string;
  title: string;
  applies_to: string | null;
  components: ModelComponent[];
  bundle: ModelBundleLine | null;
  attention?: string[]; // group-wide lines that need the user's attention (the video picks not selected)
  video?: VideoChoices; // W39: the Video tab's choices (the components go under "More")
  // W87 (the Image group): the actors' picture LoRAs' heading and what it says; their rows have the role "actor picture"
  actor_pictures?: { title: string; note: string } | null;
}

/** W39: one part's dropdown (the model file, the text encoder): its usable files with their labels
 * ("<name> · your file | official · <format> · <size>"), the user's pick (null: automatic) and the file in effect. */
export interface FileChoice {
  key: string;
  options: { name: string; label: string }[];
  selected: string | null;
  in_effect: string | null;
  automatic: string; // "Automatic: <label of the file it uses>"
  fallback: string | null; // a pick that is not usable now: what is used instead
  applies_to: string;
}

/** W39: a plain video LoRA in the Video tab's list (fixed order, never renamed by its switch). */
export interface VideoLoraChoice {
  name: string;
  whose: string; // "your file" | "official"
  on: boolean;
  switch: { key: string; on: boolean }; // remembered for the model file in use (lora-with:...)
  strength_control: StrengthControl;
}

/** W39: the Video tab's choices, top to bottom. */
export interface VideoChoices {
  model_picker: ModelPicker | null; // the video model folder (two or more folders only)
  model_file: FileChoice | null;
  text_encoder: FileChoice | null; // two or more usable files only
  download: (OptionalDownload & { label: string; notes: string[] }) | null;
  // W59: the 4-bit file recommended on a PC with too little memory: why, and the pick that uses it (null: the download
  // beside it comes first). Nothing is picked without the user's click.
  recommendation: { text: string; pick: { key: string; choice: string; label: string } | null } | null;
  file_notes: { key: string; text: string }[]; // the chosen file's own words (its __metadata__)
  file_notes_label: string;
  file_notes_whose: string;
  loras_heading: string;
  loras: VideoLoraChoice[];
  strength_note: string;
  memory: string | null; // a 4-bit model file with LoRAs on: about how much main memory they use
  applies: string;
  saved: string;
}

export interface ModelsView {
  groups: ModelGroup[];
  moves: { from: string; to: string }[];
  picks: Record<string, string>;
  order: string;
  unassigned: { slot: string; reason: string | null }[];
  disabled: string[];
}

export function fetchModels(): Promise<{ models: ModelsView | null }> {
  return call<{ models: ModelsView | null }>("/api/settings/models");
}

/** A LoRA's strength set in the app (null: Reset; the LoRA's file or the default applies). */
export function putLoraStrength(key: string, value: number | null): Promise<{ models: ModelsView | null }> {
  return call<{ models: ModelsView | null }>("/api/settings/lora-strength", {
    method: "PUT",
    body: JSON.stringify({ key, value }),
    headers: { "Content-Type": "application/json" },
  });
}

/** Download an optional video model file (``download`` null: ask first; the 409 carries the question). */
export function downloadOptionalModel(model: string, download: boolean | null): Promise<{ models?: ModelsView | null }> {
  return call<{ models?: ModelsView | null }>("/api/settings/models/download", {
    method: "POST",
    body: JSON.stringify({ model, download }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putModelPick(key: string, choice: string | null): Promise<{ models: ModelsView | null }> {
  return call<{ models: ModelsView | null }>("/api/settings/model-pick", {
    method: "PUT",
    body: JSON.stringify({ key, choice }),
    headers: { "Content-Type": "application/json" },
  });
}
