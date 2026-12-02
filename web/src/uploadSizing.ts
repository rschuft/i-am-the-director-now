// Big images are reduced in the browser to the size the app uses before they are sent (the user's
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
//
// No picker offers a file the server then refuses. The pickers offer the formats the
// server takes (served by the API, ``formats``) and the ones this page converts (:data:`CONVERTED_TYPES`, which every
// Chromium-based browser decodes). An image whose bytes are not in a format the server takes is converted whatever its
// size (PNG with transparency, else JPEG), then sized like any other. A file the browser cannot decode in such a
// format (a TIFF dropped in anyway) is not sent: the page says which formats work (unusableText).

export type UploadUse = "start" | "reference" | "cast";

export interface UploadLimits {
  bytes: number; // the server's limit per image (MAX_UPLOAD_BYTES)
  pixels: number; // the server's limit per image (MAX_UPLOAD_PIXELS)
  start: { cover: { width: number; height: number } };
  reference: { long_side: number };
  cast: { long_side: number };
  formats: string[]; // the MIME types the server takes (anchors.UPLOAD_FORMATS)
}

/** Formats the page converts before sending (the server takes none of them; every Chromium-based browser decodes
 * them). */
export const CONVERTED_TYPES = ["image/bmp", "image/gif"];

const FORMAT_NAMES: Record<string, string> = {
  "image/png": "PNG",
  "image/jpeg": "JPEG",
  "image/webp": "WebP",
  "image/bmp": "BMP",
  "image/gif": "GIF",
  "image/tiff": "TIFF",
  "image/heic": "HEIC",
  "image/heif": "HEIF",
};

/** The ``accept`` list of every image picker (pickers render before the API answers, so it is written out here):
 * the server's formats and :data:`CONVERTED_TYPES`. tests/unit/test_upload_limits.py checks it against the server's
 * formats; nothing else (TIFF, which this browser cannot decode) is offered. */
export const PICKER_ACCEPT = "image/png,image/jpeg,image/webp,image/bmp,image/gif";

/** The formats a picker may take given the server's: its own and the converted ones. */
export function pickerTypes(formats: string[]): string[] {
  return [...formats, ...CONVERTED_TYPES.filter((t) => !formats.includes(t))];
}

function formatNames(formats: string[]): string[] {
  return pickerTypes(formats).map((t) => FORMAT_NAMES[t] ?? t.replace(/^image\//, "").toUpperCase());
}

/** "PNG, JPEG, WebP, BMP or GIF": the formats a picker takes, in words. */
export function formatList(formats: string[]): string {
  const names = formatNames(formats);
  return names.length > 1 ? `${names.slice(0, -1).join(", ")} or ${names[names.length - 1]}` : names.join("");
}

/** The format of a file's first bytes (its signature, not its name): a MIME type, or null. HEIC and HEIF are known by
 * them too: Windows may give such a file no type, as it gives none to a file that is no picture. */
export function sniffType(head: Uint8Array): string | null {
  const starts = (...bytes: number[]) => bytes.every((b, i) => head[i] === b);
  if (starts(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a)) return "image/png";
  if (starts(0xff, 0xd8, 0xff)) return "image/jpeg";
  if (starts(0x52, 0x49, 0x46, 0x46) && head[8] === 0x57 && head[9] === 0x45 && head[10] === 0x42 && head[11] === 0x50) {
    return "image/webp";
  }
  if (starts(0x42, 0x4d)) return "image/bmp";
  if (starts(0x47, 0x49, 0x46, 0x38)) return "image/gif";
  if (starts(0x49, 0x49, 0x2a, 0x00) || starts(0x4d, 0x4d, 0x00, 0x2a)) return "image/tiff";
  const brand = String.fromCharCode(...head.slice(4, 12));
  if (/^ftyphe[iv]/.test(brand)) return "image/heic";
  if (/^ftypm[is]f1/.test(brand)) return "image/heif";
  return null;
}

/** A file's format in words for the notes ("BMP"), from its bytes, else its type, else its name; null: none of them
 * says. */
function formatName(sniffed: string | null, file: File): string | null {
  const type = sniffed ?? file.type;
  if (FORMAT_NAMES[type]) return FORMAT_NAMES[type];
  const ext = /\.([A-Za-z0-9]{1,5})$/.exec(file.name)?.[1].toUpperCase().replace(/^JPG$/, "JPEG");
  return ext ?? null;
}

/** What the page says of a file it cannot use (it is not sent, or has no preview). ``sniffed``: its bytes' format
 * (:func:`sniffType`). The words name a picture format that the page does not take. They name none when the bytes are
 * of no known format and the file's type is not a picture's, or when the format is one that the page does take: the file
 * is not really in it, or is broken. */
export function unusableText(sniffed: string | null, file: File, formats: string[]): string {
  const name = (sniffed ?? file.type).startsWith("image/") ? formatName(sniffed, file) : null;
  const choose = `choose a ${formatList(formats)} image instead.`;
  if (name === null || formatNames(formats).some((n) => n.toUpperCase() === name.toUpperCase())) {
    return `This file is not a picture the app can read: ${choose}`;
  }
  return `${name} images cannot be used here: ${choose}`;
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

/** The note of a converted image (and reduced, when it was bigger than the app uses). */
export function convertedNote(fromFormat: string, toFormat: string, from: Size, to: Size): string {
  if (from.width === to.width && from.height === to.height) return `Converted from ${fromFormat} to ${toFormat}`;
  return `Converted from ${fromFormat} to ${toFormat} and reduced from ${from.width}×${from.height} to ${to.width}×${to.height} to the size the app uses`;
}

/** The name of a re-encoded file: its stem with the new type's extension. */
export function reducedName(name: string, type: string): string {
  const stem = (name || "image").replace(/\.[A-Za-z0-9]{1,5}$/, "") || "image";
  return `${stem}${type === "image/png" ? ".png" : ".jpg"}`;
}

/** ``file`` as it is sent when the server's limits could not be read: unchanged (the server says what is wrong with
 * it), unless its own first bytes are no picture that any picker takes. Such a file is not sent, with the same words as
 * when the limits are known (and as its preview's: filePreview.tsx), so the page says it once, where it was chosen. */
export async function prepareWithoutLimits(file: File): Promise<PreparedUpload> {
  const head = await file
    .slice(0, 16)
    .arrayBuffer()
    .catch(() => new ArrayBuffer(0));
  const sniffed = sniffType(new Uint8Array(head));
  const types = PICKER_ACCEPT.split(",");
  if (sniffed !== null && types.includes(sniffed)) return { file, note: null, from: null, to: null };
  return { file, note: null, from: null, to: null, error: unusableText(sniffed, file, types) };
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
  error?: string | null; // the file cannot be used (not sent); the page shows this instead
}

/** ``file`` as it is sent for ``use``: unchanged when the server takes its format and it is within its size and the
 * limits, else converted and/or reduced (see the module). A file in a format the server takes that the browser cannot
 * decode is sent unchanged (the server says what is wrong with it); one in another format is refused here, in words. */
export async function prepareUpload(
  file: File,
  use: UploadUse,
  limits: UploadLimits,
  codec: ImageCodec = browserCodec,
): Promise<PreparedUpload> {
  const sniffed = sniffType(new Uint8Array(await file.slice(0, 16).arrayBuffer()));
  const taken = sniffed !== null && limits.formats.includes(sniffed);
  let image: DecodedImage;
  try {
    image = await codec.decode(file);
  } catch {
    if (taken) return { file, note: null, from: null, to: null };
    return { file, note: null, from: null, to: null, error: unusableText(sniffed, file, limits.formats) };
  }
  try {
    const from = { width: image.width, height: image.height };
    if (taken && sentUnchanged(from, file.size, use, limits)) return { file, note: null, from, to: null };
    const mayHaveAlpha = sniffed !== "image/jpeg";
    let size = targetSize(from, use, limits) ?? from;
    let blob = await codec.encode(image, size, mayHaveAlpha);
    for (let step = 0; blob.size > limits.bytes && step < SHRINK_MAX_STEPS; step += 1) {
      size = shrinkStep(size, blob.size, limits.bytes);
      blob = await codec.encode(image, size, mayHaveAlpha);
    }
    const reduced = new File([blob], reducedName(file.name, blob.type), { type: blob.type, lastModified: file.lastModified });
    const note = taken ? reducedNote(from, size) : convertedNote(formatName(sniffed, file) ?? "this format", FORMAT_NAMES[blob.type] ?? blob.type, from, size);
    return { file: reduced, note, from, to: size };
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
