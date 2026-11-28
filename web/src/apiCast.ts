// The cast: actors, photos, reference sheets and LoRA training.

import { call, JSON_HEADERS } from "./apiCore";
import type { StrengthControl } from "./apiModels";

// --- the cast --------------------------------------------------------------------

export interface CastFace {
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
  landmarks: number[][];
}

export interface CastPhoto {
  photo_id: string;
  actor_id: string;
  position: number;
  url: string;
  sha256: string;
  width: number;
  height: number;
  faces: CastFace[];
  detector: string | null;
  detector_note: string | null;
  box: { x: number; y: number; w: number; h: number } | null;
  box_origin: "proposed" | "user" | null;
  framing: "head" | "body" | null;
  orientation: "landscape" | "portrait" | null;
  crop: { url: string; sha256: string; width: number; height: number } | null;
  upscaled: boolean;
  upscale_note: string | null;
  view: string | null;
  view_origin: "detected" | "user" | null;
  caption: string | null;
  caption_origin: "drafted" | "edited" | null;
  caption_status: "queued" | "drafting" | "failed" | "done" | null;
  caption_error: string | null;
  training_caption: string | null;
  portrait?: PortraitRecord | null; // a frame of a portrait rendered with the actor's LoRA
}

/** A photo made by the actor's LoRA (the withdrawn portrait feature; never trained on). */
export interface PortraitRecord {
  lora_id: string;
  seed?: number;
  frame?: number;
  score?: number;
}

/** The reference image saved with an actor's LoRA (a real photo with its face box and crop). */
export interface LoraReference {
  lora_id: string;
  origin: "training" | "chosen" | null;
  photo_id: string | null;
  actor_id: string | null;
  url: string;
  crop_url: string;
  width: number;
  height: number;
  crop_width: number | null;
  crop_height: number | null;
  view: string | null;
  upscaled: boolean | null;
}

/** A trained LoRA on this PC no actor is bound to ("Restore actor"). */
export interface OrphanLora {
  lora_id: string;
  actor_id: string | null;
  name: string | null;
  trigger: string | null;
  trained_at: string | null;
  sidecar: "ok" | "missing" | "unreadable";
  reference: LoraReference | null;
  owner: { actor_id: string; name: string } | null;
  restore_name: string;
}

export interface CastActor {
  actor_id: string;
  name: string;
  trigger: string;
  trigger_origin: "generated" | "edited" | "lora"; // W4: "lora" = the trigger its bound LoRA was trained with
  lora_id: string | null;
  lora_loaded: boolean | null;
  lora_plain?: boolean; // W23b: its LoRA is now a plain video LoRA (every render, strength in Settings); never applied
  lora_training: boolean;
  lora_status: string; // "none" | "training later" | "bound <id>"
  photos: CastPhoto[];
  ready: number; // photos with a crop
  views: string[];
  training_set?: TrainingSet; // photos ready to train / needed
  sheet?: ActorSheet; // the reference sheet's views and card
  training_result?: TrainingResult | null; // what the actor's current trained LoRA learned
  lora_reference?: LoraReference | null; // the bound LoRA's reference image
  scene_image?: "photos" | "lora_reference" | null; // what a scene takes of the actor
  lora_strength?: StrengthControl | null; // W12: the strength of the actor's LoRA, kept by actor (none: no LoRA)
  can_join?: boolean; // a cropped photo, or the LoRA's reference image
}

/** One validation sample the trainer rendered at a step (a short silent clip). */
export interface TrainingSample {
  step: number;
  url: string;
}

/** The result of the training that made the actor's current LoRA (stored with that LoRA). */
export interface TrainingResult {
  lora_id: string;
  job_id: string;
  steps: number;
  loss: [number, number][]; // [step, loss], at most a few hundred points
  samples: TrainingSample[];
  comparison: {
    prompt: string;
    seed: number;
    width: number;
    height: number;
    frames: number;
    without_step: number;
    with_step: number;
    without_url: string;
    with_url: string;
  } | null;
  added_s: number | null; // the training time the samples added
  model: string; // the model the samples were rendered with
  prepared?: PreparedImages | null; // the images it trained on
}

/** What a training job did with the photos' backgrounds, and the images as they were trained. */
export interface PreparedImages {
  job_id: string;
  mode: string; // the setting the job started with
  used: string; // what it did: "keep" when the backgrounds stayed (see reason)
  reason: string | null;
  model: string | null;
  s: number | null;
  images: { photo_id: string; url: string; background: string | null; mask?: LossMask | null }[];
  loss_masks?: { guarded: string[]; person_fraction_mean: number; person_fraction_min: number } | null;
  left_out?: LeftOutPhoto[] | null; // Face and hair only: each photo left out, and why
  left_out_note?: string | null; // "N photos left out: the face is too small or not found"
}

/** A photo Face and hair only leaves out of the training (never trained unmasked). */
export interface LeftOutPhoto {
  photo_id: string;
  reason: string; // no_face | too_small | not_found
  text?: string; // the reason in plain words
}

/** What Face and hair only would do with an actor's photos now (before the training). */
export interface FacePlan {
  photos: number;
  kept: number;
  left_out: LeftOutPhoto[];
  note: string | null;
  can_train: boolean;
  refusal: string | null;
}

/** One training image's loss mask (the person's latent cells; guarded: too few, trained unmasked). */
export interface LossMask {
  fraction: number; // the person's share of the cells
  person_tokens: number;
  loss_tokens: number; // the cells the loss counts (every cell when guarded)
  tokens: number;
  guarded: boolean;
  head_tokens?: number; // Face and hair only: the head region's cells
  left_out?: boolean;
}

export interface BackgroundsView {
  mode: string;
  default: string;
  available: boolean;
  note: string | null;
  modes: { id: string; label: string }[];
}

/** One view of an actor's reference sheet. */
export interface SheetViewItem {
  kind: string; // face | front | three_quarter | side | back
  label: string;
  made: boolean;
  url?: string;
  sha256?: string;
  status?: "proposed" | "accepted";
  seed?: number;
  attempt?: number;
  width?: number;
  height?: number;
  model?: string | null;
  seconds?: number | null;
  sources?: SheetSource[]; // the photos the view was made from
  sources_recorded?: boolean; // false: made before C2b recorded them
  low_detail?: boolean;
  low_detail_note?: string | null;
  prompt_files?: string[] | null;
  prompt_errors?: string[];
  sources_mode?: string; // "original" or "cutout" (what the view was made from)
  sources_reason?: string | null; // why the original photos were used although "cutout" was asked
  outfit?: string | null; // the outfit text the view was dressed in (null: the photos' clothes)
  outfit_photo_omitted?: boolean; // the outfit photo was left out because of the outfit text
}

/** One photo a sheet view was made from. */
export interface SheetSource {
  role: "face" | "outfit";
  photo_id: string;
  url: string | null; // the photo's crop, null when the photo was removed
  removed: boolean;
  view: string | null;
  picked: boolean;
  scale: number | null; // canvas pixels per photo pixel (> 1: enlarged)
  face_px_photo: number | null;
  low_detail: boolean;
}

/** An actor's reference sheet: its views, the composed card, whether every view is used. */
export interface ActorSheet {
  views: SheetViewItem[];
  card: { url: string; sha256: string; status: "draft" | "accepted"; width: number; height: number } | null;
  accepted: boolean;
  used: number;
  total: number;
  outfit?: string | null; // the outfit text every made view shares (null: the photos' clothes, or mixed)
  outfit_mixed?: boolean; // the views were made in different outfits
}

/** One reference-sheet job (the running one, or an actor's last one this launch). */
export interface SheetJob {
  job_id: string;
  actor_id: string;
  state: string;
  label: string;
  kinds: string[];
  view_index: number | null;
  view_kind: string | null;
  view_label: string | null;
  step: number | null;
  steps: number | null;
  done: string[];
  fraction: number | null;
  message: string | null;
  model: { id: string; family: string; revision: string | null } | null;
  elapsed_s: number | null;
  running: boolean;
  rendering_paused: boolean;
  cut_done?: number | null; // photos cut out so far ("cutting")
  cut_total?: number | null;
  outfit?: string | null; // the outfit text the job dresses the views in
}

export interface SheetsView {
  running: SheetJob | null;
  last: Record<string, SheetJob>;
  model: {
    id: string;
    family: string;
    label: string;
    revision: string | null;
    lora: string | null;
    fast: { id: string; steps: number } | null; // a fast-sampling (Lightning) LoRA in use
  } | null;
  available: boolean;
  download?: boolean; // no image model, but Make reference sheet asks to download one first
  note: string | null;
  rejected: { id: string; reason: string }[];
  paused_note: string | null;
  sources?: BackgroundsView; // the photos as they are, or cut out (same shape as the training's)
  outfit?: SheetOutfitOffer; // whether the Outfit box is offered
}

/** The sheet's Outfit box: offered (C2g's measurement), the text's limit, whether the outfit photo is
 *  still sent with an outfit text. */
export interface SheetOutfitOffer {
  offered: boolean;
  max_chars: number;
  photo_with_text: boolean;
}

/** Whether an actor's photos can train a LoRA. */
export interface TrainingSet {
  ready: number; // cropped and captioned
  cropped: number;
  needed: number;
  good: number;
  can_train: boolean;
  note: string | null;
  portraits?: number; // portraits made by the LoRA, never counted (never trained on)
}

/** One LoRA training job (the running one, or an actor's last one). */
export interface TrainingJob {
  job_id: string;
  actor_id: string;
  state: string;
  label: string;
  step: number | null;
  total: number | null;
  loss: number | null; // the last step's loss (the progress line shows the health hint instead)
  health?: "early" | "normal" | "wrong" | null; // the health hint while it trains (training/health.py)
  eta_s: number | null;
  elapsed_s: number | null;
  message: string | null;
  lora_id: string | null;
  running: boolean;
  rendering_paused: boolean;
  finished_at?: string | null;
  prepared?: PreparedImages | null;
}

/** One model a training needs and has not downloaded, with the free space of the drive that will hold it. */
export interface NeededModel {
  name: string;
  label: string;
  bytes: number | null;
  size_text: string;
  gated: boolean;
  drive: string;
  free_bytes: number;
}

/** The question Train asks when the training needs models that are not downloaded (training/downloads.py). */
export interface ModelsOffer {
  models: NeededModel[];
  bytes: number;
  size_text: string;
  enough_space: boolean;
  text: string;
  space_text: string | null;
}

/** The download of the models a training needs: running (bytes, %, the model), or how the last one ended. */
export interface TrainingDownload {
  running: boolean;
  state: string; // downloading | verifying | failed | cancelled | dismissed
  actor_id?: string;
  model?: string;
  index?: number;
  count?: number;
  done_bytes?: number;
  total_bytes?: number;
  percent?: number | null;
  message?: string;
  kind?: string;
  offer?: ModelsOffer | null; // a failure asks the same question again
}

export interface TrainingView {
  available: boolean;
  running: TrainingJob | null;
  last: Record<string, TrainingJob>;
  min_photos: number;
  good_photos: number;
  paused_note: string | null;
  backgrounds?: BackgroundsView;
  face_plans?: Record<string, FacePlan> | null; // while the setting is Face and hair only
  download?: TrainingDownload | null;
}

export interface CastView {
  available: boolean;
  actors?: CastActor[];
  note?: string;
  detector?: { available: boolean; model: string | null; note: string | null };
  captions?: { pending: number; batch: number; done: number; available: boolean; note: string | null };
  view_kinds?: { kind: string; label: string }[];
  loras?: { id: string; trigger: string | null; strength: number | null }[];
  limits?: { actors: number; photos: number; name_chars: number; image_bytes: number; upscale_side: number };
  training?: TrainingView | null;
  sheets?: SheetsView | null;
  orphan_loras?: OrphanLora[]; // trained LoRAs no actor is bound to
  renders_paused?: string | null;
}

export function fetchCast(): Promise<CastView> {
  return call<CastView>("/api/cast");
}

export function createActor(name: string): Promise<CastView> {
  return call<CastView>("/api/cast/actors", { method: "POST", body: JSON.stringify({ name }), headers: JSON_HEADERS });
}

export function editActor(
  actorId: string,
  change: { name?: string; trigger?: string; lora?: string | null; lora_training?: boolean },
): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}`, {
    method: "PATCH",
    body: JSON.stringify(change),
    headers: JSON_HEADERS,
  });
}

export function deleteActor(actorId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}`, { method: "DELETE", body: "{}", headers: JSON_HEADERS });
}

export function addCastPhoto(actorId: string, file: File): Promise<CastView> {
  const form = new FormData();
  form.append("image", file, file.name || "photo");
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/photos`, { method: "POST", body: form });
}

export function setCastBox(
  photoId: string,
  change: { face?: number; box?: { x: number; y: number; w: number; h: number }; framing?: "head" | "body"; orientation?: "landscape" | "portrait" },
): Promise<CastView> {
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}/box`, {
    method: "PUT",
    body: JSON.stringify(change),
    headers: JSON_HEADERS,
  });
}

export function editCastPhoto(photoId: string, change: { caption?: string; view?: string }): Promise<CastView> {
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}`, {
    method: "PATCH",
    body: JSON.stringify(change),
    headers: JSON_HEADERS,
  });
}

/** Draft the caption again. W17: without the director's model the server asks first (``models_needed``);
 * ``download`` is the Owner's answer. */
export function redraftCaption(photoId: string, download: boolean | null = null): Promise<CastView> {
  const body = download === null ? "{}" : JSON.stringify({ download });
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}/caption`, { method: "POST", body, headers: JSON_HEADERS });
}

export function removeCastPhoto(photoId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}`, { method: "DELETE", body: "{}", headers: JSON_HEADERS });
}

/** Train the actor's identity LoRA (the job runs in the background; the cast view reports it). When the training
 * needs models that are not downloaded the server refuses with the question (``models_needed``); ``download`` is the
 * Owner's yes: they download first and the training starts when they verify. */
export function trainActor(actorId: string, download = false): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/train`, {
    method: "POST",
    body: JSON.stringify(download ? { download: true } : {}),
    headers: JSON_HEADERS,
  });
}

/** One of the actor's cropped photos becomes the reference image of their LoRA. */
export function setLoraReference(actorId: string, photoId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/lora-reference`, {
    method: "PUT",
    body: JSON.stringify({ photo_id: photoId }),
    headers: JSON_HEADERS,
  });
}

/** "Restore actor" for a trained LoRA no actor is bound to. */
/** Delete a LoRA without an actor (W23b): removed at once, or hidden and removed when a render lets go of it. */
export function deleteOrphanLora(loraId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/loras/${encodeURIComponent(loraId)}`, { method: "DELETE", body: "{}", headers: JSON_HEADERS });
}

export function restoreLoraActor(loraId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/loras/${encodeURIComponent(loraId)}/restore`, { method: "POST", body: "{}", headers: JSON_HEADERS });
}

export function cancelTraining(): Promise<CastView> {
  return call<CastView>("/api/cast/training/cancel", { method: "POST", body: "{}", headers: JSON_HEADERS });
}

/** What the next trainings do with the photos' backgrounds. */
export function setTrainingBackgrounds(mode: string): Promise<CastView> {
  return call<CastView>("/api/cast/training/backgrounds", { method: "PUT", body: JSON.stringify({ mode }), headers: JSON_HEADERS });
}

/** Make the actor's reference sheet (every view; the job runs in the background); dressed
 *  in ``outfit`` when given (null or blank: the photos' clothes). */
export function makeSheet(actorId: string, outfit: string | null = null, download: boolean | null = null): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/sheet`, {
    method: "POST",
    body: JSON.stringify({ ...(outfit === null ? {} : { outfit }), ...(download === null ? {} : { download }) }),
    headers: JSON_HEADERS,
  });
}

/** Render one view of the actor's sheet again (a new seed); optionally from the photos the
 *  user picked (``face``, and ``outfit`` or null for none); without a pick the app chooses them. */
export function redoSheetView(
  actorId: string,
  kind: string,
  pick?: { face: string; outfit: string | null },
  download: boolean | null = null,
): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/sheet/views/${encodeURIComponent(kind)}/redo`, {
    method: "POST",
    body: JSON.stringify({ ...(pick ? { face: pick.face, outfit: pick.outfit } : {}), ...(download === null ? {} : { download }) }),
    headers: JSON_HEADERS,
  });
}

/** Use (accept) the actor's current view; with every view used the sheet is accepted. */
export function useSheetView(actorId: string, kind: string): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/sheet/views/${encodeURIComponent(kind)}/use`, {
    method: "POST",
    body: "{}",
    headers: JSON_HEADERS,
  });
}

/** Use every view of the actor's sheet at once (the sheet is accepted when all five exist). */
export function useAllSheetViews(actorId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/sheet/use-all`, { method: "POST", body: "{}", headers: JSON_HEADERS });
}

/** Whether the next reference sheets are made from the photos as they are or cut out. */
export function setSheetSources(mode: string): Promise<CastView> {
  return call<CastView>("/api/cast/sheets/sources", { method: "PUT", body: JSON.stringify({ mode }), headers: JSON_HEADERS });
}

export function cancelSheet(): Promise<CastView> {
  return call<CastView>("/api/cast/sheets/cancel", { method: "POST", body: "{}", headers: JSON_HEADERS });
}
