// Pure rules of the Cast screen: box geometry in photo pixels (the bucket aspect is locked; the
// server applies the same rules, cast/geometry.py), the trainer's caption, and the short status texts.

import { settingsPath, type SettingsTab } from "./settingsTabs";

export type Orientation = "landscape" | "portrait";

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

// The crop buckets, box limits and trigger pattern the server applies (GET /api/page-rules, server/page_rules.py);
// these are safe defaults until the page has loaded them (pageRules.ts).
export const BUCKETS: Record<Orientation, { width: number; height: number }> = {
  landscape: { width: 768, height: 448 },
  portrait: { width: 448, height: 768 },
};
export let MIN_BOX_SIDE = 64;
export let UPSCALE_SIDE = 448;
export let TRIGGER_RE = /^[a-z][a-z0-9]{3,23}$/;

export interface CastRules {
  trigger_pattern: string;
  buckets: Record<Orientation, { width: number; height: number }>;
  min_box_side: number;
  upscale_side: number;
}

/** Takes the server's Cast rules (``cast`` of GET /api/page-rules). */
export function applyCastRules(rules: CastRules): void {
  TRIGGER_RE = new RegExp(rules.trigger_pattern);
  BUCKETS.landscape = { ...rules.buckets.landscape };
  BUCKETS.portrait = { ...rules.buckets.portrait };
  MIN_BOX_SIDE = rules.min_box_side;
  UPSCALE_SIDE = rules.upscale_side;
}

export function aspectOf(orientation: Orientation): number {
  const b = BUCKETS[orientation];
  return b.width / b.height;
}

export function orientationOf(box: Box): Orientation {
  return box.h > box.w ? "portrait" : "landscape";
}

/** A box inside a ``width`` x ``height`` photo: moved in, and shrunk (centre kept) when it is larger. */
export function clampBox(box: Box, width: number, height: number): Box {
  let { w, h } = box;
  const scale = Math.min(1, width / w, height / h);
  const cx = box.x + w / 2;
  const cy = box.y + h / 2;
  w *= scale;
  h *= scale;
  const x = Math.min(Math.max(cx - w / 2, 0), width - w);
  const y = Math.min(Math.max(cy - h / 2, 0), height - h);
  return { x: Math.round(x), y: Math.round(y), w: Math.round(w), h: Math.round(h) };
}

/** ``box`` moved by (dx, dy) photo pixels, kept inside the photo. */
export function moveBox(box: Box, dx: number, dy: number, width: number, height: number): Box {
  return clampBox({ ...box, x: box.x + dx, y: box.y + dy }, width, height);
}

/** ``box`` resized from its bottom-right corner by ``dx`` photo pixels, the bucket aspect locked (top-left fixed). */
export function resizeBox(box: Box, dx: number, orientation: Orientation, width: number, height: number): Box {
  const a = aspectOf(orientation);
  let w = Math.max(box.w + dx, a >= 1 ? MIN_BOX_SIDE * a : MIN_BOX_SIDE);
  w = Math.min(w, width - box.x, (height - box.y) * a);
  const h = w / a;
  return { x: box.x, y: box.y, w: Math.round(w), h: Math.round(h) };
}

/** A drawn rectangle (two corners) as a box of the bucket aspect, anchored at the first corner. */
export function drawnBox(x0: number, y0: number, x1: number, y1: number, orientation: Orientation, width: number, height: number): Box {
  const a = aspectOf(orientation);
  const w = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0) * a, a >= 1 ? MIN_BOX_SIDE * a : MIN_BOX_SIDE);
  const h = w / a;
  const x = x1 >= x0 ? x0 : x0 - w;
  const y = y1 >= y0 ? y0 : y0 - h;
  return clampBox({ x, y, w, h }, width, height);
}

/** The box in another bucket around the same centre (its height kept, then fitted into the photo). */
export function rebucket(box: Box, orientation: Orientation, width: number, height: number): Box {
  const a = aspectOf(orientation);
  const h = box.h;
  const w = h * a;
  return clampBox({ x: box.x + box.w / 2 - w / 2, y: box.y + box.h / 2 - h / 2, w, h }, width, height);
}

export function upscaled(box: Box): boolean {
  return Math.min(box.w, box.h) < UPSCALE_SIDE;
}

/** The caption the trainer sees: the trigger, a space, the caption (as L1b will prepend it). */
export function trainingCaption(trigger: string, caption: string | null): string | null {
  const text = (caption ?? "").trim();
  return text ? `${trigger} ${text}` : null;
}

export function triggerProblem(trigger: string, others: string[]): string | null {
  const token = trigger.trim().toLowerCase();
  if (!TRIGGER_RE.test(token)) return "One word of 4-24 lowercase letters and digits, starting with a letter.";
  if (others.some((o) => o.toLowerCase() === token)) return "Another actor already has this trigger.";
  return null;
}

/** What an actor's trigger word is, in plain words (the Owner: "The option for trigger name uses knf
 * which I don't recognize as an acronym"). The behaviour it describes: the trainer prepends the trigger to every
 * training caption (training/recipe.py, data.lora_trigger); with the director on, a bound LoRA's trigger is put after
 * the actor's name in every prompt (domain/lora_bindings.py); with the director off nothing is inserted. */
export function triggerHelp(name: string): string {
  return (
    `A made-up word the LoRA learns to mean ${name} (not an acronym). The app adds it for you, in front of every ` +
    `training caption and after ${name} in the director's prompts; type it yourself only with the director off.`
  );
}

/** The actor's LoRA line, in plain words (the Owner: "The option for the LoRA is 'Training later' which
 * isn't clear what it does"). "Training later" was a choice that did nothing: a flag only this line showed, which no
 * training read. Training is the Train LoRA button; a finished training binds its LoRA to the actor, replacing a bound
 * one. So the line shows the state: bound, training now, or none yet and how to get one. */
export function loraStatusText(status: string, loraId: string | null, trainingNow: boolean): string {
  if (trainingNow) {
    return loraId
      ? `${status} · a new LoRA is training now and replaces it when it finishes`
      : "Training now: the new LoRA is bound to this actor when it finishes";
  }
  if (loraId) return status;
  return "No LoRA yet: Train LoRA below trains one from these photos and binds it here when it finishes";
}

/** The scene pickers' line when the cast has actors but none can join a scene yet. */
/** The actors the "no cropped photo yet" line counts (W6): not those with a LoRA and no image, which
 * {@link noImageNote} names (one line per reason, never two about the same actor). */
export function photoPending(actors: { name?: string; lora_id: string | null; ready: number; can_join?: boolean }[]): number {
  return actors.filter((a) => !(a.lora_id && !canJoin(a))).length;
}

export function castPickerNote(total: number, ready: number): string | null {
  if (total === 0 || ready > 0) return null;
  return total === 1
    ? "The cast's actor has no cropped photo yet: open Cast and choose a photo's box to use them here."
    : `None of the ${total} actors has a cropped photo yet: open Cast and choose a photo's box to use one here.`;
}

/** The scene pickers' line for actors with a LoRA but no image a scene can use (no cropped photo and no
 * reference image saved with the LoRA: they are not offered); null when there are none. */
export function noImageNote(actors: { name: string; ready: number; lora_id: string | null; can_join?: boolean }[]): string | null {
  const names = actors.filter((a) => a.lora_id && !(a.can_join ?? a.ready > 0)).map((a) => a.name);
  if (names.length === 0) return null;
  const one = names.length === 1;
  const who = one ? `${names[0]} is` : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]} are`;
  return `${who} not offered here: ${one ? "the LoRA has" : "their LoRAs have"} no image yet (add one in the Cast).`;
}

/** The actors a scene picker offers: a cropped photo of their own, or their LoRA's reference image. */
export function canJoin(actor: { ready: number; can_join?: boolean }): boolean {
  return actor.can_join ?? actor.ready > 0;
}

/** Where and how an actor is used next (the Owner: "Once closed, the cast modal closes and I have the
 * option of loading a reference image, but it's otherwise not clear"). ``hasScene``: a scene is running.
 * An actor with a LoRA joins scenes with the LoRA's reference image when they have no cropped photo; without either
 * the line says exactly what to add. */
export function sceneUseText(name: string, ready: number, hasScene: boolean, lora?: { id: string | null; reference: boolean }): string | null {
  // W6: the LoRA reference panel below says what to add, with its button (said once, where it can be acted on).
  if (ready === 0 && lora?.id && !lora.reference) return null;
  if (ready === 0 && !lora?.reference) return `${name} can join a scene once a photo is cropped (choose its box above).`;
  if (!hasScene) {
    return `To use ${name}: close the Cast, choose the starting image, pick ${name} under Cast below it, then Start scene.`;
  }
  return (
    `To use ${name} in this scene: close the Cast, open References below the direction bar, choose ${name} under ` +
    `"Actor from the cast" and press Add actor. For a new scene: press New scene, then pick ${name} under Cast.`
  );
}

/** What a scene with the actor uses of their LoRA. ``loaded``: loaded in this launch.
 * ``canJoin`` false (no image a scene can use yet): the line does not promise a scene. */
export function loraUseText(name: string, loraId: string | null, loaded: boolean | null, canJoin = true): string {
  if (!loraId) return `LoRA: none, so scenes with ${name} use the photos only (Train LoRA below makes one).`;
  if (loaded && !canJoin) return `LoRA ${loraId}: loaded.`; // W6: what is missing is said once, below
  // The LoRA shapes only the segments the actor is in.
  if (loaded) return `LoRA ${loraId}: loaded, so the segments ${name} is in use it, and only those (the app adds the trigger word).`;
  return `LoRA ${loraId}: bound but not loaded in this launch, so scenes do not use it yet: restart the app to load it.`;
}

/** Whether a scene uses the actor's accepted reference sheet: only Identity hold through
 * Ingredients does (experimental, off by default); null when the actor has no accepted sheet. */
export function sheetUseText(
  accepted: boolean,
  hold: { active: boolean; mechanism?: string | null } | null | undefined,
): string | null {
  if (!accepted) return null;
  if (hold?.active && hold.mechanism === "ingredients") {
    return "Reference sheet: used, because Identity hold runs through Ingredients.";
  }
  return `Reference sheet: not used now. Only Identity hold through Ingredients (experimental, off by default) uses it: ${SHEET_SETTING}.`;
}

/** Where the setting the actor card points to lives (the Settings tab, the link that opens it). */
export const SHEET_SETTING_TAB: SettingsTab = "identity";
export const SHEET_SETTING = settingsPath(SHEET_SETTING_TAB, "Identity hold");

export function captionProgressText(c: { pending: number; batch: number; done: number }): string | null {
  if (c.pending <= 0) return null;
  return `Drafting captions: ${c.done} of ${c.batch} done`;
}

/** The note beside an actor's trigger word (W4: a restored actor's trigger is its LoRA's own, never "edited"). */
export function triggerOriginText(origin: string | null | undefined): string {
  if (origin === "lora") return "the LoRA's own";
  return origin === "edited" ? "edited" : "generated";
}

export function captionStatusText(status: string | null, origin: string | null): string {
  if (status === "queued") return "Waiting for the director…";
  if (status === "drafting") return "Drafting…";
  if (status === "failed") return "No caption drafted";
  if (origin === "edited") return "Edited";
  if (origin === "drafted") return "Drafted by the director";
  return "No caption yet";
}

export const VIEW_TEXT: Record<string, string> = {
  face: "Face close-up",
  three_quarter: "Three-quarter",
  profile: "Profile",
  full: "Full body",
};

/** The View dropdown of a cropped photo: one source of truth with the framing buttons. A full-body crop
 * is the "Full body" view and nothing else (the dropdown only shows it); a head-and-shoulders crop picks its angle.
 * Before, the dropdown also offered "Full body" as a second, independent choice that the buttons never changed. */
export function viewControl(
  framing: string | null,
  view: string | null,
): { value: string; options: [string, string][]; locked: boolean; title: string } {
  if (framing === "body") {
    return {
      value: "full",
      options: [["full", VIEW_TEXT.full]],
      locked: true,
      title: "A full-body crop is the Full body view; choose Head & shoulders to pick an angle",
    };
  }
  const angles = (["face", "three_quarter", "profile"] as const).map((k): [string, string] => [k, VIEW_TEXT[k]]);
  const value = view !== null && angles.some(([k]) => k === view) ? view : "";
  return { value, options: angles, locked: false, title: "The angle of this head-and-shoulders crop" };
}

/** What the Cast says about a photo's box, in plain words. */
export function boxHint(faces: number, hasBox: boolean, detector: boolean): string | null {
  if (hasBox) return null;
  if (!detector) return "Draw a box around the person (drag on the photo).";
  if (faces === 0) return "No face found: draw a box around the person (drag on the photo).";
  return `${faces} faces found: click the person this actor is.`;
}

/** A caption field's text after a cast refresh: the user's unsaved words are never replaced. */
export function syncedCaption(local: string, server: string | null, dirty: boolean): string {
  return dirty ? local : server ?? "";
}

/** "3 min", "45 s", "1 h 05 min" for an ETA in seconds (null: unknown yet). */
export function durationText(seconds: number | null): string | null {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return null;
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min`;
  return `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}

/** The training's health state, judged by the job from the run's loss history (training/health.py). */
export type TrainingHealth = "early" | "normal" | "wrong";

export interface TrainingJobLike {
  state: string;
  label: string;
  step: number | null;
  total: number | null;
  loss: number | null; // kept in the API; not shown on the progress line
  health?: TrainingHealth | null; // only while it trains
  eta_s: number | null;
  running: boolean;
}

/** (the Owner's decision of 2026-11-25): the hint the progress line shows instead of the loss, and the
 * one plain sentence of its tooltip. */
export const HEALTH_TEXT: Record<TrainingHealth, { text: string; title: string }> = {
  early: { text: "Early stage training", title: "It is too early in the training to tell how well it is learning." },
  normal: { text: "Learning normally", title: "The training's error is steady or falling, as it should be." },
  wrong: {
    text: "Something's wrong, consider stopping",
    title: "The training's error has climbed and stayed up, or broken, so this LoRA is unlikely to turn out well.",
  },
};

/** The progress line in three parts: before the health hint, the hint (null: none), after it. */
export function trainingProgressParts(job: TrainingJobLike): { before: string; health: TrainingHealth | null; after: string } {
  const before = [job.label];
  if (job.state === "training" && job.step !== null && job.total) before.push(`step ${job.step} of ${job.total}`);
  if (job.state === "loading" && job.step !== null && job.total) before.push(`block ${job.step} of ${job.total}`);
  const health = job.state === "training" && job.health && job.health in HEALTH_TEXT ? job.health : null;
  const eta = durationText(job.eta_s);
  const after = job.state === "training" && eta ? `about ${eta} left` : "";
  return { before: before.join(" · "), health, after };
}

/** The progress line of a training job: "Training · step 300 of 1500 · Learning normally · about 12 min left"
 * (the health hint where the loss was). */
export function trainingProgressText(job: TrainingJobLike): string {
  const { before, health, after } = trainingProgressParts(job);
  return [before, health ? HEALTH_TEXT[health].text : "", after].filter((part) => part !== "").join(" · ");
}

/** The fraction a job's progress bar shows (training steps; other running phases show no bar). */
export function trainingFraction(job: TrainingJobLike): number | null {
  if (!job.running || job.state !== "training" || job.step === null || !job.total) return null;
  return Math.max(0, Math.min(1, job.step / job.total));
}

/** Whether "Train LoRA" can be pressed for an actor, and why not. */
export function trainState(
  set: { can_train: boolean; note: string | null } | undefined,
  running: { actor_id: string } | null | undefined,
  actorId: string,
  available: boolean,
  download?: { running: boolean; actor_id?: string } | null,
): { enabled: boolean; reason: string | null } {
  if (!available) return { enabled: false, reason: "LoRA training is not available in this runtime." };
  if (running) {
    return { enabled: false, reason: running.actor_id === actorId ? null : "Another actor's LoRA is training; one runs at a time." };
  }
  if (download?.running) {
    return {
      enabled: false,
      reason: download.actor_id === actorId ? null : "The models for another actor's training are downloading; one download runs at a time.",
    };
  }
  if (!set) return { enabled: false, reason: null };
  return { enabled: set.can_train, reason: set.can_train ? null : set.note };
}

/** Photo pixels -> displayed pixels (and back) for an image shown ``shownWidth`` wide. */
export function displayScale(photoWidth: number, shownWidth: number): number {
  return photoWidth > 0 ? shownWidth / photoWidth : 1;
}

// --- the reference image saved with a LoRA ---------------------------------------------

/** The LoRA reference panel's line: what the image is and where it came from, or (plainly) that it is missing. */
export function loraReferenceText(
  name: string,
  loraId: string,
  ref: { origin: string | null } | null,
  ready: number,
): string {
  if (!ref) {
    return `This LoRA has no reference image: add one so ${name} can join scenes${ready > 0 ? " with only the LoRA's image" : ""}. Add a reference photo here, or press "Use as LoRA reference" on one of ${name}'s photos below.`;
  }
  const where = ref.origin === "training" ? "saved by its training (one of the photos it was trained on)" : `chosen from ${name}'s photos`;
  const use = ready > 0 ? `${name}'s own photos come first in scenes; this image is used when there are none.` : `${name} joins scenes with this image.`;
  return `Reference image of LoRA ${loraId}, ${where}. ${use}`;
}

/** A LoRA without an actor: what restoring it gives, or whose it is. */
export function orphanLoraText(l: { name: string | null; restore_name: string; reference: unknown; sidecar: string; owner: { name: string } | null }): string {
  if (l.owner) return `Belongs to ${l.owner.name}: choose it in ${l.owner.name}'s LoRA list.`;
  const who = l.name ? `the actor ${l.name}` : `an actor named ${l.restore_name}`;
  const photo = l.reference ? "with its reference image as the photo" : "without a photo (add a reference image after)";
  const note = l.sidecar === "unreadable" ? " Its description file could not be read." : "";
  return `Restore actor recreates ${who}, ${photo}, the LoRA bound.${note}`;
}

/** What the tile of a photo made by the LoRA says about training (a LoRA is never trained on its own
 * output). */
export const PORTRAIT_NOT_TRAINED = "Not used for training (made by the LoRA)";

/** The training set's count line ("9 photos ready · 8 needed"), saying how many photos made by the LoRA
 * are left out. */
export function trainingSetText(set: { ready: number; needed: number; good: number; portraits?: number }): string {
  const parts = [`${set.ready} photo${set.ready === 1 ? "" : "s"} ready · ${set.needed} needed${set.ready >= set.good ? "" : ` · ${set.good}+ recommended`}`];
  const n = set.portraits ?? 0;
  if (n > 0) parts.push(`${n} made by the LoRA not counted`);
  return parts.join(" · ");
}

/** The text a photo made by the LoRA (P1's withdrawn portrait) carries in the Cast. */
export function portraitPhotoText(portrait: { lora_id: string } | null | undefined): string | null {
  return portrait ? `Made by LoRA ${portrait.lora_id}` : null;
}

// --- reference sheets -----------------------------------------------------------------

interface SheetJobLike {
  state: string;
  label: string;
  kinds: string[];
  view_index: number | null;
  view_label: string | null;
  step: number | null;
  steps: number | null;
  running: boolean;
  fraction: number | null;
  cut_done?: number | null;
  cut_total?: number | null;
}

/** The running sheet job's one-line progress: the phase, then the view and step while rendering (the
 * photos cut out while cutting). */
export function sheetProgressText(job: SheetJobLike): string {
  const parts = [job.label];
  if (job.state === "cutting" && job.cut_total) parts.push(`${job.cut_done ?? 0} of ${job.cut_total} photos`);
  if (job.state === "rendering" && job.view_index !== null) {
    parts.push(`${job.view_label ?? "view"} (${job.view_index + 1} of ${job.kinds.length})`);
    if (job.step !== null && job.steps) parts.push(`step ${job.step} of ${job.steps}`);
  }
  return parts.join(" · ");
}

/** The fraction the sheet job's bar shows (views and steps while rendering; other phases show no bar). */
export function sheetFraction(job: SheetJobLike): number | null {
  if (!job.running || job.state !== "rendering" || job.fraction === null) return null;
  return Math.max(0, Math.min(1, job.fraction));
}

/** Whether "Make reference sheet" (and Redo) can be pressed for an actor, and why not. */
export function sheetState(
  sheets: { available: boolean; note: string | null; running: { actor_id: string } | null } | null | undefined,
  trainingRunning: boolean,
  actorId: string,
  cropped: number,
): { enabled: boolean; reason: string | null } {
  if (!sheets) return { enabled: false, reason: "Reference sheets are not available in this runtime." };
  if (!sheets.available) return { enabled: false, reason: sheets.note };
  if (sheets.running) {
    return { enabled: false, reason: sheets.running.actor_id === actorId ? null : "Another actor's reference sheet is being made; one runs at a time." };
  }
  if (trainingRunning) return { enabled: false, reason: "A LoRA is training; make the reference sheet after it." };
  if (cropped === 0) return { enabled: false, reason: "Add a photo and choose its box first: the views are made from the actor's crops." };
  return { enabled: true, reason: null };
}

/** The sheet's status line under its card. */
export function sheetStatusText(
  sheet: { used: number; total: number; accepted: boolean; card: unknown; views: { made: boolean }[] } | undefined,
): string {
  if (!sheet || !sheet.views.some((v) => v.made)) return "";
  if (sheet.accepted) return "Sheet used: References → Add actor sends it with this actor (Ingredients).";
  if (!sheet.card) return "Some views are missing: make the sheet again.";
  return `${sheet.used} of ${sheet.total} views used · use every view to use the sheet.`;
}

// --- the outfit ----------------------------------------------------------------------------

/** What "Make reference sheet" sends from the Outfit box: the text (spaces collapsed), or null when blank. */
export function outfitToSend(text: string): string | null {
  const t = text.split(/\s+/).filter(Boolean).join(" ");
  return t ? t : null;
}

/** Why the Outfit box's text cannot be sent (null: it can). */
export function outfitProblem(text: string, maxChars: number): string | null {
  const t = outfitToSend(text);
  if (t !== null && t.length > maxChars) return `The outfit is ${t.length} characters; at most ${maxChars}.`;
  return null;
}

/** The sheet's outfit line under its views: what the views were dressed in. */
export function sheetOutfitText(sheet: { outfit?: string | null; outfit_mixed?: boolean; views: { made: boolean }[] } | undefined): string {
  if (!sheet || !sheet.views.some((v) => v.made)) return "";
  if (sheet.outfit_mixed) return "Outfit: the views were made in different outfits (see each view).";
  return sheet.outfit ? `Outfit: ${sheet.outfit}` : "Outfit: as in the photos";
}

/** Whether a view's photo picker offers an outfit photo: not for a view dressed in an outfit text when the app leaves
 *  the outfit photo out (C2g's rule). */
export function pickerOffersOutfit(viewOutfit: string | null | undefined, photoWithText: boolean | undefined): boolean {
  return !viewOutfit || photoWithText !== false;
}

// --- the photos a view is made from ---------------------------------------------------

export interface SheetSourceLike {
  role: string; // "face" | "outfit"
  photo_id: string;
  picked: boolean;
  scale: number | null;
  low_detail: boolean;
  removed: boolean;
}

export const LOW_DETAIL_TEXT = "low detail source";

/** What a view's pictures were made from, when it is not simply the photos as they are. */
export function sheetSourcesNote(mode: string | undefined, reason: string | null | undefined): string | null {
  if (mode === "cutout") return "from the photos cut out on grey";
  if (reason) return `from the original photos: ${reason}`;
  return null;
}

/** "Face", "Outfit · picked", with how much the photo was scaled ("enlarged 2.4x" / "reduced to 0.5x"). */
export function sourceCaption(s: SheetSourceLike): string {
  const parts = [s.role === "outfit" ? "Outfit" : "Face"];
  if (s.picked) parts.push("picked");
  if (s.removed) parts.push("photo removed");
  else if (s.scale !== null && s.scale > 1.05) parts.push(`enlarged ${s.scale.toFixed(1)}x`);
  else if (s.scale !== null && s.scale < 0.95) parts.push(`reduced to ${s.scale.toFixed(2)}x`);
  if (s.low_detail) parts.push(LOW_DETAIL_TEXT);
  return parts.join(" · ");
}

export interface SourcePick {
  face: string | null;
  outfit: string | null;
}

/** The picker's starting choice: the photos the view was made from (when the actor still has them). */
export function initialPick(sources: SheetSourceLike[] | undefined, photoIds: string[]): SourcePick {
  const have = new Set(photoIds);
  const face = sources?.find((s) => s.role === "face" && have.has(s.photo_id))?.photo_id ?? photoIds[0] ?? null;
  const outfit = sources?.find((s) => s.role === "outfit" && have.has(s.photo_id) && s.photo_id !== face)?.photo_id ?? null;
  return { face, outfit };
}

/** A face photo picks itself out of the outfit slot (one photo is never sent twice). */
export function pickFace(pick: SourcePick, photoId: string): SourcePick {
  return { face: photoId, outfit: pick.outfit === photoId ? null : pick.outfit };
}

/** An outfit photo (or none); the face photo cannot also be the outfit photo. */
export function pickOutfit(pick: SourcePick, photoId: string | null): SourcePick {
  return { face: pick.face, outfit: photoId !== null && photoId === pick.face ? null : photoId };
}

// --- layout and the training result ---------------------------------------------------

/** The actor's photos newest first (the add tile sits before them, so a new photo appears beside it). */
export function newestFirst<T extends { position: number }>(photos: T[]): T[] {
  return [...photos].sort((a, b) => b.position - a.position);
}

/** The mean of each point and the ``window - 1`` points before it (the loss curve's trend line). */
export function movingAverage(points: [number, number][], window: number): [number, number][] {
  const n = Math.max(1, Math.floor(window));
  return points.map((p, i) => {
    const part = points.slice(Math.max(0, i - n + 1), i + 1);
    return [p[0], part.reduce((sum, q) => sum + q[1], 0) / part.length] as [number, number];
  });
}

/** An SVG path of ``points`` ([step, loss]) in a ``width`` x ``height`` box: steps left to right, loss bottom to top,
 *  scaled to ``[lo, hi]`` (default: the points' own range). Empty for no points. */
export function lossPath(points: [number, number][], width: number, height: number, lo?: number, hi?: number): string {
  if (points.length === 0) return "";
  const xs = points.map((p) => p[0]);
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const min = lo ?? Math.min(...points.map((p) => p[1]));
  const max = hi ?? Math.max(...points.map((p) => p[1]));
  const sx = (x: number) => (x1 > x0 ? ((x - x0) / (x1 - x0)) * width : width / 2);
  const sy = (y: number) => (max > min ? height - ((y - min) / (max - min)) * height : height / 2);
  return points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
}

/** "loss 0.978 → 0.839" (the first and the last trend value) for the curve's caption; null without points. */
export function lossSummary(points: [number, number][], window: number): string | null {
  if (points.length === 0) return null;
  const trend = movingAverage(points, window);
  return `loss ${trend[0][1].toFixed(3)} → ${trend[trend.length - 1][1].toFixed(3)}`;
}

/** The headline of a training job's prepared images ("now": the running job, else a finished one).
 * ``mask`` trains on the photos as they are with the loss on the person only. */
/** The caption under one masked training image (dimmed: what the loss ignores); ``mode`` "face": the face and hair. */
export function maskCaption(mask: { fraction: number; guarded: boolean } | null | undefined, mode?: string): string | null {
  if (!mask) return null;
  const pct = Math.round(mask.fraction * 100);
  if (mode === "face") return `face and hair ${pct}% · rest ignored`;
  return mask.guarded ? `unmasked: person ${pct}% (under 5%)` : `person ${pct}% · rest ignored`;
}

/** The Cast's line about the photos Face and hair only leaves out (the server's note), or null. */
export function leftOutText(plan: { note: string | null } | null | undefined): string | null {
  return plan?.note ?? null;
}

export function preparedHeadline(
  prepared: { mode?: string; used: string; reason: string | null; s: number | null; images: { photo_id?: string; mask?: { guarded: boolean } | null }[] },
  when: "now" | "last" | "result",
): string {
  if (prepared.used === "keep") {
    if (prepared.mode === "face") return `Nothing trained: the face and hair could not be found${prepared.reason ? ` (${prepared.reason})` : ""}`;
    const what = prepared.mode === "mask" ? (when === "now" ? "Training unmasked" : "Trained unmasked") : "The photos' backgrounds were kept";
    return `${what}${prepared.reason ? `: ${prepared.reason}` : ""}`;
  }
  const n = prepared.images.length;
  const took = prepared.s !== null ? ` · prepared in ${Math.round(prepared.s)} s` : "";
  if (prepared.used === "face") {
    return `${when === "now" ? "Training on" : "Trained on"} ${n} photo${n === 1 ? "" : "s"}, learning the face and hair only${took}`;
  }
  if (prepared.used === "mask") {
    const guarded = prepared.images.filter((i) => i.mask?.guarded).length;
    const plain = guarded ? ` (${guarded} unmasked: too little of the person found)` : "";
    return `${when === "now" ? "Training on" : "Trained on"} ${n} photo${n === 1 ? "" : "s"}, learning the person only${plain}${took}`;
  }
  const where = prepared.used === "grey" ? "on a plain grey studio background" : prepared.used === "varied" ? "on varied plain backgrounds" : prepared.used;
  return `${when === "now" ? "Training on" : "Trained on"} ${n} photo${n === 1 ? "" : "s"} ${where}${took}`;
}

// --- the models a training needs (training/downloads.py) -----------------------------------------

/** A size as the server's question writes it: "1.8 TB", "42.0 GB", "444 MB" (decimal units). */
export function decimalSize(bytes: number | null | undefined): string {
  const b = Math.max(0, bytes ?? 0);
  if (b >= 1e12) return `${(b / 1e12).toFixed(1)} TB`;
  return b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${Math.round(b / 1e6)} MB`;
}

export interface NeededModelLike {
  label: string;
  size_text: string;
  drive: string;
  free_bytes: number;
}

/** One line of the question per model: "LTX-2.5 dev transformer · 42.0 GB · D: has 120.3 GB free". */
export function neededModelText(m: NeededModelLike): string {
  return `${m.label} · ${m.size_text} · ${m.drive} has ${decimalSize(m.free_bytes)} free`;
}

export interface ModelsOfferLike {
  models: NeededModelLike[];
  enough_space: boolean;
  text: string;
  space_text: string | null;
}

/** The question in a refused Train's body (409 ``models_needed``), or null. */
export function modelsOfferFrom(body: unknown): ModelsOfferLike | null {
  if (!body || typeof body !== "object" || !("models_needed" in body)) return null;
  const offer = (body as { models_needed: unknown }).models_needed;
  if (!offer || typeof offer !== "object" || !Array.isArray((offer as { models?: unknown }).models)) return null;
  return offer as ModelsOfferLike;
}

export interface DownloadLike {
  running: boolean;
  state: string;
  model?: string;
  index?: number;
  count?: number;
  done_bytes?: number;
  total_bytes?: number;
  percent?: number | null;
}

/** The download's line where the training status appears:
 * "Downloading LTX-2.5 dev transformer (1 of 2) · 12.3 of 42.5 GB · 29%". */
export function downloadProgressText(d: DownloadLike): string {
  const which = d.count && d.count > 1 ? ` (${d.index} of ${d.count})` : "";
  if (d.state === "verifying") return `Verifying ${d.model ?? "the download"}${which}`;
  const total = d.total_bytes ?? 0;
  const done = Math.min(d.done_bytes ?? 0, total);
  const parts = [`Downloading ${d.model ?? "the models"}${which}`];
  if (total > 0) {
    parts.push(total >= 1e9 ? `${(done / 1e9).toFixed(1)} of ${decimalSize(total)}` : `${decimalSize(done)} of ${decimalSize(total)}`);
    parts.push(`${Math.floor((100 * done) / total)}%`);
  }
  return parts.join(" · ");
}

/** The fraction the download's bar shows (null: no bar). */
export function downloadFraction(d: DownloadLike): number | null {
  if (!d.running || !d.total_bytes) return null;
  return Math.max(0, Math.min(1, (d.done_bytes ?? 0) / d.total_bytes));
}
