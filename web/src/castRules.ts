// Pure rules of the Cast screen (post-S13 L1a): box geometry in photo pixels (the bucket aspect is locked; the
// server applies the same rules, cast/geometry.py), the trainer's caption, and the short status texts.

export type Orientation = "landscape" | "portrait";

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const BUCKETS: Record<Orientation, { width: number; height: number }> = {
  landscape: { width: 768, height: 448 },
  portrait: { width: 448, height: 768 },
};
export const MIN_BOX_SIDE = 64;
export const UPSCALE_SIDE = 448;
export const TRIGGER_RE = /^[a-z][a-z0-9]{3,23}$/;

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

export function captionProgressText(c: { pending: number; batch: number; done: number }): string | null {
  if (c.pending <= 0) return null;
  return `Drafting captions: ${c.done} of ${c.batch} done`;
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

/** What the Cast says about a photo's box, in plain words. */
export function boxHint(faces: number, hasBox: boolean, detector: boolean): string | null {
  if (hasBox) return null;
  if (!detector) return "Draw a box around the person (drag on the photo).";
  if (faces === 0) return "No face found: draw a box around the person (drag on the photo).";
  return `${faces} faces found: click the person this actor is.`;
}

/** Photo pixels -> displayed pixels (and back) for an image shown ``shownWidth`` wide. */
export function displayScale(photoWidth: number, shownWidth: number): number {
  return photoWidth > 0 ? shownWidth / photoWidth : 1;
}
