// Big images are reduced in the browser to the size the app uses before they are sent (post-S13 U2, the Owner's
// requests of 2026-11-25: "If I use a huge image, the system should just downscale it to avoid errors like: the image
// exceeds 33554432 bytes" and "Shrink it to the size the video or training can use then.").
//
// The sizes come from the API (GET /api/uploads/limits, server/upload_limits.py), never from constants here:
// - a starting image ("start") is scaled to COVER the largest canvas the app makes from it (the largest render size;
//   Fill cuts a window of that size, Fit and its image model need less);
// - a reference image ("reference") to the long side the server keeps of it;
// - a Cast photo ("cast") to the long side the server keeps of it (a face box in a wide photo still yields a training
//   crop at the bucket size; see server/upload_limits.py).
// An image already within its size and the upload limits is sent unchanged (the same File, byte for byte). A reduced
// one is decoded with its EXIF orientation applied, scaled, and encoded as PNG when it has transparency (alpha kept,
// as the server receives it today) or else as JPEG at high quality; a result still over the byte limit shrinks further
// until it fits. The server's guards stay as they are.

export type UploadUse = "start" | "reference" | "cast";

export interface UploadLimits {
  bytes: number; // the server's limit per image (MAX_UPLOAD_BYTES)
  pixels: number; // the server's limit per image (MAX_UPLOAD_PIXELS)
  start: { cover: { width: number; height: number } };
  reference: { long_side: number };
  cast: { long_side: number };
}

export interface Size {
  width: number;
  height: number;
}

export const JPEG_QUALITY = 0.92;
const SHRINK_MAX_STEPS = 12;

/** The scale (at most 1) at which an image of ``size`` is the largest the app uses for ``use``; also within the
 * server's pixel limit. */
export function scaleFor(size: Size, use: UploadUse, limits: UploadLimits): number {
  const { width, height } = size;
  let scale: number;
  if (use === "start") {
    const { cover } = limits.start;
    scale = Math.max(cover.width / width, cover.height / height); // cover: both sides stay at least the canvas's
  } else {
    scale = limits[use].long_side / Math.max(width, height);
  }
  scale = Math.min(1, scale, Math.sqrt(limits.pixels / (width * height)));
  return scale;
}

/** The reduced size for ``use``, or null when the image is already within it. A cover is rounded up (never below the
 * canvas), the pixel limit rounded down. */
export function targetSize(size: Size, use: UploadUse, limits: UploadLimits): Size | null {
  const scale = scaleFor(size, use, limits);
  if (scale >= 1) return null;
  let width = Math.max(1, Math.ceil(size.width * scale - 1e-9));
  let height = Math.max(1, Math.ceil(size.height * scale - 1e-9));
  if (use !== "start") {
    const side = limits[use].long_side;
    if (width > side) width = side;
    if (height > side) height = side;
  }
  while (width * height > limits.pixels) {
    width = Math.max(1, Math.floor(width * 0.999));
    height = Math.max(1, Math.floor(height * 0.999));
  }
  return { width, height };
}

/** The next size when an encoded result of ``bytes`` is over ``maxBytes``: the area scaled by the overshoot, with a
 * margin, and at least a few percent smaller each step. */
export function shrinkStep(size: Size, bytes: number, maxBytes: number): Size {
  const factor = Math.min(0.95, Math.sqrt(maxBytes / bytes) * 0.97);
  return { width: Math.max(1, Math.floor(size.width * factor)), height: Math.max(1, Math.floor(size.height * factor)) };
}

/** Whether an upload is sent as it is: within its size for ``use`` and the server's limits. */
export function sentUnchanged(size: Size, bytes: number, use: UploadUse, limits: UploadLimits): boolean {
  return targetSize(size, use, limits) === null && bytes <= limits.bytes;
}

export function reducedNote(from: Size, to: Size): string {
  if (from.width === to.width && from.height === to.height) {
    return `Re-encoded ${from.width}×${from.height} to fit the upload limit`;
  }
  return `Reduced from ${from.width}×${from.height} to ${to.width}×${to.height} to the size the app uses`;
}

/** The name of a re-encoded file: its stem with the new type's extension. */
export function reducedName(name: string, type: string): string {
  const stem = (name || "image").replace(/\.[A-Za-z0-9]{1,5}$/, "") || "image";
  return `${stem}${type === "image/png" ? ".png" : ".jpg"}`;
}

// --- decoding and encoding (the browser's; tests pass their own) --------------------------------------------------

export interface DecodedImage {
  width: number; // as shown: EXIF orientation applied
  height: number;
  close(): void;
}

export interface ImageCodec {
  decode(file: Blob): Promise<DecodedImage>;
  /** Draw ``image`` at ``size`` and encode it; ``alpha``: whether any pixel is not opaque (decides the type). */
  encode(image: DecodedImage, size: Size, mayHaveAlpha: boolean): Promise<Blob>;
}

export interface PreparedUpload {
  file: File;
  note: string | null; // what was done, for the page; null: sent unchanged
  from: Size | null;
  to: Size | null;
}

/** ``file`` as it is sent for ``use``: unchanged when within its size and the limits, else reduced (see the module).
 * A file the browser cannot decode is sent unchanged (the server says what is wrong with it). */
export async function prepareUpload(
  file: File,
  use: UploadUse,
  limits: UploadLimits,
  codec: ImageCodec = browserCodec,
): Promise<PreparedUpload> {
  let image: DecodedImage;
  try {
    image = await codec.decode(file);
  } catch {
    return { file, note: null, from: null, to: null };
  }
  try {
    const from = { width: image.width, height: image.height };
    if (sentUnchanged(from, file.size, use, limits)) return { file, note: null, from, to: null };
    const mayHaveAlpha = file.type !== "image/jpeg";
    let size = targetSize(from, use, limits) ?? from;
    let blob = await codec.encode(image, size, mayHaveAlpha);
    for (let step = 0; blob.size > limits.bytes && step < SHRINK_MAX_STEPS; step += 1) {
      size = shrinkStep(size, blob.size, limits.bytes);
      blob = await codec.encode(image, size, mayHaveAlpha);
    }
    const reduced = new File([blob], reducedName(file.name, blob.type), { type: blob.type, lastModified: file.lastModified });
    return { file: reduced, note: reducedNote(from, size), from, to: size };
  } finally {
    image.close();
  }
}

interface BrowserImage extends DecodedImage {
  bitmap: ImageBitmap;
}

function hasTransparency(data: Uint8ClampedArray): boolean {
  for (let i = 3; i < data.length; i += 4) if (data[i] !== 255) return true;
  return false;
}

/** The browser's codec: ``createImageBitmap`` with the EXIF orientation applied, an OffscreenCanvas drawn with high
 * quality smoothing, PNG when a pixel is not opaque, else JPEG at :data:`JPEG_QUALITY`. */
export const browserCodec: ImageCodec = {
  async decode(file: Blob): Promise<DecodedImage> {
    const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
    const image: BrowserImage = { width: bitmap.width, height: bitmap.height, bitmap, close: () => bitmap.close() };
    return image;
  },
  async encode(image: DecodedImage, size: Size, mayHaveAlpha: boolean): Promise<Blob> {
    const { bitmap } = image as BrowserImage;
    const canvas = new OffscreenCanvas(size.width, size.height);
    const context = canvas.getContext("2d");
    if (!context) throw new Error("this browser cannot draw the image");
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    context.drawImage(bitmap, 0, 0, size.width, size.height);
    const alpha = mayHaveAlpha && hasTransparency(context.getImageData(0, 0, size.width, size.height).data);
    return alpha ? canvas.convertToBlob({ type: "image/png" }) : canvas.convertToBlob({ type: "image/jpeg", quality: JPEG_QUALITY });
  },
};

// --- the limits, fetched once per page ----------------------------------------------------------------------------

let limitsRequest: Promise<UploadLimits> | null = null;

/** The upload limits the API serves (fetched once; a failed fetch is retried next time). */
export function uploadLimits(fetchLimits: () => Promise<UploadLimits>): Promise<UploadLimits> {
  if (!limitsRequest) {
    limitsRequest = fetchLimits().catch((err) => {
      limitsRequest = null;
      throw err;
    });
  }
  return limitsRequest;
}
