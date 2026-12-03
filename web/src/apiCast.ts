// The cast: actors, photos and LoRA training.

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
  kind: "video" | "picture"; // W87: a picture LoRA is the image model's (bound as the actor's picture LoRA)
  restores_with: string | null; // the actor's LoRA of the other kind that Restore actor brings back with it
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
  training_result?: TrainingResult | null; // what the actor's current trained LoRA learned
  picture_training_result?: TrainingResult | null; // W87: what the actor's picture LoRA learned (its with/without pair)
  lora_reference?: LoraReference | null; // the bound LoRA's reference image
  scene_image?: "photos" | "lora_reference" | null; // what a scene takes of the actor
  lora_strength?: StrengthControl | null; // W12: the strength of the actor's LoRA, kept by actor (none: no LoRA)
  image_lora_id?: string | null; // W87: the actor's picture LoRA (FLUX.2 [klein]; none: null)
  picture_lora_strength?: StrengthControl | null; // W87: its strength, kept by actor (none: no picture LoRA)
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
    frames: number | null; // a picture LoRA's pair: null
    without_step: number;
    with_step: number;
    without_url: string;
    with_url: string;
    media?: "image"; // W87: a picture LoRA's pair is two pictures (else two clips)
    made_with?: string | null; // the image model that made the pair
  } | null;
  added_s: number | null; // the training time the samples added
  model: string; // the model the samples were rendered with
  prepared?: PreparedImages | null; // the images it trained on
  kind?: "video" | "picture"; // W87: which LoRA it is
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

/** Whether an actor's photos can train a LoRA. */
export interface TrainingSet {
  ready: number; // cropped and captioned
  cropped: number;
  needed: number;
  good: number;
  can_train: boolean;
  note: string | null;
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
  part?: "video" | "picture"; // W87: which LoRA the job trains
  then?: "video" | "picture" | null; // what the same press trains next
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
  last: Record<string, TrainingJob>; // each actor's last video LoRA job
  last_picture?: Record<string, TrainingJob>; // W87: each actor's last picture LoRA job
  picture?: boolean; // W87: Train trains the picture LoRA too (and "Train the picture LoRA" is offered)
  min_photos: number;
  good_photos: number;
  paused_note: string | null; // only while the running training holds the GPU (null: rendering goes on)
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
  generate_photos?: BackgroundsView | null; // W37: what Generate sends of the actors' photos (as they are or cut out)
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
 * ``download`` is the user's answer. */
export function redraftCaption(photoId: string, download: boolean | null = null): Promise<CastView> {
  const body = download === null ? "{}" : JSON.stringify({ download });
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}/caption`, { method: "POST", body, headers: JSON_HEADERS });
}

export function removeCastPhoto(photoId: string): Promise<CastView> {
  return call<CastView>(`/api/cast/photos/${encodeURIComponent(photoId)}`, { method: "DELETE", body: "{}", headers: JSON_HEADERS });
}

/** Train the actor's identity LoRAs, the video LoRA then the picture LoRA (``pictureOnly``: the picture LoRA alone);
 * the job runs in the background and the cast view reports it. When the training needs models that are not downloaded
 * the server refuses with the question (``models_needed``); ``download`` is the user's yes: they download first and
 * the training starts when they verify. */
export function trainActor(actorId: string, download = false, pictureOnly = false): Promise<CastView> {
  return call<CastView>(`/api/cast/actors/${encodeURIComponent(actorId)}/train`, {
    method: "POST",
    body: JSON.stringify({ ...(download ? { download: true } : {}), ...(pictureOnly ? { picture_only: true } : {}) }),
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

/** Whether Generate sends the actors' photos as they are or cut out (W37: the Cast's one photos setting). */
export function setGeneratePhotos(mode: string): Promise<CastView> {
  return call<CastView>("/api/cast/generate-photos", { method: "PUT", body: JSON.stringify({ mode }), headers: JSON_HEADERS });
}
