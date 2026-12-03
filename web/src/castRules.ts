// Pure rules of the Cast screen: box geometry in photo pixels (the bucket aspect is locked; the
// server applies the same rules, cast/geometry.py), the trainer's caption, and the short status texts.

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

const UNCOVER_GAP = 8; // px left between the control and the error line

/** How far the Cast dialog scrolls so that its error line, which stays at the dialog's bottom, does not cover the control
 * the user just used (0: it does not, or the control is out of sight). Positions in the window, in px. */
export function uncoverBy(control: { top: number; bottom: number }, line: { top: number; bottom: number }, dialogTop: number): number {
  if (control.bottom <= line.top || control.top >= line.bottom) return 0;
  return Math.max(0, Math.min(control.bottom - line.top + UNCOVER_GAP, control.top - dialogTop));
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
 * training read. Training is the Train button (W87: "Train LoRAs"); a finished training binds its LoRA to the actor, replacing a bound
 * one. So the line shows the state: bound, training now, or none yet and how to get one. */
export function loraStatusText(status: string, loraId: string | null, trainingNow: boolean): string {
  if (trainingNow) {
    return loraId
      ? `${status} · a new LoRA is training now and replaces it when it finishes`
      : "Training now: the new LoRA is bound to this actor when it finishes";
  }
  if (loraId) return status;
  return "No LoRA yet: the Train button below trains one from these photos and binds it here when it finishes";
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
export function loraUseText(name: string, loraId: string | null, loaded: boolean | null, canJoin = true, plain = false): string {
  if (!loraId) return `LoRA: none, so scenes with ${name} use the photos only (the Train button below makes one).`;
  // W23b: a LoRA of no declared role is a plain video LoRA now; the actor's binding no longer applies to it.
  if (plain) return `LoRA ${loraId}: now a video LoRA used in every render; set its strength in Settings → Models.`;
  if (loaded && !canJoin) return `LoRA ${loraId}: loaded.`; // W6: what is missing is said once, below
  // The LoRA shapes only the segments the actor is in.
  if (loaded) return `LoRA ${loraId}: loaded, so the segments ${name} is in use it, and only those (the app adds the trigger word).`;
  return `LoRA ${loraId}: bound but not loaded in this launch, so scenes do not use it yet: restart the app to load it.`;
}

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
  part?: TrainingPart; // W87: which LoRA the job trains (a job of before has none: the video LoRA)
  then?: TrainingPart | null; // the part the same press trains next
}

/** W87: an actor's Train makes a video LoRA, then a picture LoRA; each part has its own job. */
export type TrainingPart = "video" | "picture";

export const PART_LABEL: Record<TrainingPart, string> = { video: "Video LoRA", picture: "Picture LoRA" };

/** What the running press trains after this part ("The picture LoRA trains next."), or "". */
export function nextPartText(job: { then?: TrainingPart | null }): string {
  return job.then ? `The ${job.then} LoRA trains next.` : "";
}

/** Train's button names what it starts: both LoRAs where the runtime trains the picture LoRA too. */
export function trainButtonText(trainedBefore: boolean, bothParts: boolean): string {
  if (bothParts) return trainedBefore ? "Train LoRAs again" : "Train LoRAs";
  return trainedBefore ? "Train again" : "Train LoRA";
}

/** Whether "Train the picture LoRA" shows (the runtime trains picture LoRAs and the actor has a video LoRA) and can
 * be pressed now: Train's own gate. */
export function pictureTrainState(
  gate: { enabled: boolean; reason: string | null },
  hasVideoLora: boolean,
  available: boolean,
): { shown: boolean; enabled: boolean } {
  const shown = available && hasVideoLora;
  return { shown, enabled: shown && gate.enabled };
}

/** One line per LoRA after a training: each part's last job, "Video LoRA: Bound: ..." (a job that did not end done
 * says its state first). ``prefixed`` false (a runtime without the picture LoRA): the video line as before W87. */
export function partResultLines(
  video: { state: string; label: string; message: string | null } | null | undefined,
  picture: { state: string; label: string; message: string | null } | null | undefined,
  prefixed: boolean,
): { part: TrainingPart; state: string; text: string }[] {
  const out: { part: TrainingPart; state: string; text: string }[] = [];
  for (const [part, job] of [["video", video], ["picture", picture]] as const) {
    if (!job) continue;
    const head = prefixed ? `${PART_LABEL[part]}: ` : "";
    out.push({ part, state: job.state, text: `${head}${job.state === "done" ? "" : `${job.label}: `}${job.message ?? ""}` });
  }
  return out;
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
  const before = [job.part ? `${PART_LABEL[job.part]}: ${job.label}` : job.label];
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
  const line = [before, health ? HEALTH_TEXT[health].text : "", after].filter((part) => part !== "").join(" · ");
  const next = nextPartText(job);
  return next ? `${line}. ${next}` : line;
}

/** The fraction a job's progress bar shows (training steps; other running phases show no bar). */
export function trainingFraction(job: TrainingJobLike): number | null {
  if (!job.running || job.state !== "training" || job.step === null || !job.total) return null;
  return Math.max(0, Math.min(1, job.step / job.total));
}

/** Whether Train can be pressed for an actor, and why not. */
export function trainState(
  set: { can_train: boolean; note: string | null } | undefined,
  running: { actor_id: string } | null | undefined,
  actorId: string,
  available: boolean,
  download?: { running: boolean; actor_id?: string; operation?: string } | null,
): { enabled: boolean; reason: string | null } {
  if (!available) return { enabled: false, reason: "LoRA training is not available in this runtime." };
  if (running) {
    return { enabled: false, reason: running.actor_id === actorId ? null : "Another actor's LoRA is training; one runs at a time." };
  }
  if (download?.running) {
    return {
      enabled: false,
      reason:
        download.actor_id === actorId
          ? null
          : download.operation && download.operation !== "training"
            ? "A model download is running; one download runs at a time."
            : "The models for another actor's training are downloading; one download runs at a time.",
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

/** Delete actor's question (post-S13 W23, the Owner: "removal by asking for deletion should work"): what goes, in
 * plain words. Their trained LoRA is really deleted (never a "LoRA without an actor" to restore afterwards); a LoRA
 * you added yourself is never deleted. */
export function deleteActorText(name: string): string {
  return (
    `Delete ${name}? Their photos and any LoRA the app trained for them are deleted from this PC. ` +
    "This cannot be undone."
  );
}

/** Delete's question for a LoRA without an actor (W23b): the same plain words as Delete actor. */
export function deleteLoraText(loraId: string): string {
  return `Delete LoRA ${loraId}? Its files are deleted from this PC. This cannot be undone.`;
}

/** A LoRA without an actor: what restoring it gives, or whose it is. A picture LoRA (for the image model) is restored
 * with the actor's video LoRA trained for the same actor when that one has no actor either (`restores_with`), and the
 * other way round, so the actor comes back once with both. */
export function orphanLoraText(l: {
  name: string | null;
  restore_name: string;
  reference: unknown;
  sidecar: string;
  owner: { name: string } | null;
  kind?: "video" | "picture";
  restores_with?: string | null;
}): string {
  const picture = l.kind === "picture";
  if (l.owner && picture) return `Belongs to ${l.owner.name}. A picture LoRA is given only by training: delete this one when you no longer need it.`;
  if (l.owner) return `Belongs to ${l.owner.name}: choose it in ${l.owner.name}'s LoRA list.`;
  const who = l.name ? `the actor ${l.name}` : `an actor named ${l.restore_name}`;
  const note = l.sidecar === "unreadable" ? " Its description file could not be read." : "";
  if (picture && l.restores_with) return `Restore actor recreates ${who} with their LoRA ${l.restores_with}, this picture LoRA bound too.`;
  if (picture) return `Restore actor recreates ${who}, without a photo (add photos after), the picture LoRA bound.`;
  const photo = l.reference ? "with its reference image as the photo" : "without a photo (add a reference image after)";
  const also = l.restores_with ? `, and their picture LoRA ${l.restores_with}` : "";
  return `Restore actor recreates ${who}, ${photo}, the LoRA bound${also}.${note}`;
}

/** The training set's count line ("9 photos ready · 8 needed"). */
export function trainingSetText(set: { ready: number; needed: number; good: number }): string {
  return `${set.ready} photo${set.ready === 1 ? "" : "s"} ready · ${set.needed} needed${set.ready >= set.good ? "" : ` · ${set.good}+ recommended`}`;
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

// --- the models a training needs (training/downloads.py): the shared rules of every operation's question
export {
  decimalSize,
  type DownloadLike,
  downloadFraction,
  downloadProgressText,
  type ModelsOfferLike,
  modelsOfferFrom,
  type NeededModelLike,
  neededModelText,
} from "./downloadRules";
