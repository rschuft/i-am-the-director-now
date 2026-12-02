import { describe, expect, it } from "vitest";

import {
  type DecodedImage,
  type ImageCodec,
  type Size,
  type UploadLimits,
  prepareUpload,
  prepareWithoutLimits,
  reducedName,
  reducedNote,
  scaleFor,
  sentUnchanged,
  shrinkStep,
  targetSize,
  uploadLimits,
  CONVERTED_TYPES,
  PICKER_ACCEPT,
  formatList,
  pickerTypes,
  sniffType,
} from "./uploadSizing";
import { uploadNote, uploadProblem } from "./UploadNote";

// (the Owner's requests of 2026-11-25): big images are reduced to the size the app uses before they are
// sent. The limits are the API's (these are the values GET /api/uploads/limits serves at the time of writing).

const LIMITS: UploadLimits = {
  bytes: 32 * 1024 * 1024,
  pixels: 50_000_000,
  start: { cover: { width: 1536, height: 896 } },
  reference: { long_side: 2048 },
  cast: { long_side: 4096 },
  formats: ["image/png", "image/jpeg", "image/webp"],
};

describe("the size each use reduces to", () => {
  it("covers the largest canvas for a starting image: both sides stay at least the canvas's", () => {
    expect(targetSize({ width: 8000, height: 6000 }, "start", LIMITS)).toEqual({ width: 1536, height: 1152 });
    expect(targetSize({ width: 6000, height: 8000 }, "start", LIMITS)).toEqual({ width: 1536, height: 2048 });
    const wide = targetSize({ width: 12000, height: 2000 }, "start", LIMITS)!;
    expect(wide).toEqual({ width: 5376, height: 896 });
    for (const s of [{ width: 8000, height: 6000 }, { width: 4033, height: 3025 }, { width: 3001, height: 1999 }]) {
      const t = targetSize(s, "start", LIMITS)!;
      expect(t.width).toBeGreaterThanOrEqual(1536);
      expect(t.height).toBeGreaterThanOrEqual(896);
      expect(Math.min(t.width - 1536, t.height - 896)).toBeLessThanOrEqual(1); // no more than the cover needs
    }
  });

  it("keeps the long side the server keeps for a reference image and a Cast photo", () => {
    expect(targetSize({ width: 8000, height: 6000 }, "reference", LIMITS)).toEqual({ width: 2048, height: 1536 });
    expect(targetSize({ width: 6000, height: 8000 }, "cast", LIMITS)).toEqual({ width: 3072, height: 4096 });
    expect(targetSize({ width: 4096, height: 100 }, "cast", LIMITS)).toBeNull();
  });

  it("leaves an image within its size alone, and keeps every result within the server's pixel limit", () => {
    expect(targetSize({ width: 1536, height: 896 }, "start", LIMITS)).toBeNull();
    expect(targetSize({ width: 1600, height: 800 }, "start", LIMITS)).toBeNull(); // 800 < 896: the cover needs it all
    expect(targetSize({ width: 2048, height: 2048 }, "reference", LIMITS)).toBeNull();
    const tall = targetSize({ width: 2000, height: 60000 }, "start", LIMITS)!; // the cover alone would be 1536x46080
    expect(tall.width * tall.height).toBeLessThanOrEqual(LIMITS.pixels);
    expect(scaleFor({ width: 1000, height: 100000 }, "start", LIMITS)).toBeCloseTo(Math.sqrt(0.5), 6);
  });

  it("sends an image unchanged only when it is within its size and the byte limit", () => {
    expect(sentUnchanged({ width: 1200, height: 800 }, 5_000_000, "start", LIMITS)).toBe(true);
    expect(sentUnchanged({ width: 1200, height: 800 }, LIMITS.bytes + 1, "start", LIMITS)).toBe(false);
    expect(sentUnchanged({ width: 3000, height: 2000 }, 1_000_000, "start", LIMITS)).toBe(false);
  });

  it("shrinks a result still over the byte limit by at least a few percent a step", () => {
    expect(shrinkStep({ width: 4000, height: 3000 }, 64 * 1024 * 1024, LIMITS.bytes)).toEqual({ width: 2743, height: 2057 });
    const small = shrinkStep({ width: 1000, height: 1000 }, LIMITS.bytes + 1, LIMITS.bytes);
    expect(small.width).toBeLessThanOrEqual(950);
  });

  it("says what was done in plain words", () => {
    expect(reducedNote({ width: 8000, height: 6000 }, { width: 1536, height: 1152 })).toBe(
      "Reduced from 8000×6000 to 1536×1152 to the size the app uses",
    );
    expect(reducedNote({ width: 3000, height: 2000 }, { width: 3000, height: 2000 })).toBe("Re-encoded 3000×2000 to fit the upload limit");
    expect(reducedName("holiday.photo.PNG", "image/jpeg")).toBe("holiday.photo.jpg");
    expect(reducedName("", "image/png")).toBe("image.png");
  });
});

// A codec that "encodes" to a blob whose size is the pixel count times ``bytesPerPixel`` (a stand-in for canvas and
// createImageBitmap, which vitest's node environment does not have).
function fakeCodec(size: Size, bytesPerPixel = 3, alpha = false): ImageCodec & { encoded: Size[]; closed: number } {
  const codec = {
    encoded: [] as Size[],
    closed: 0,
    async decode(): Promise<DecodedImage> {
      return { ...size, close: () => (codec.closed += 1) };
    },
    async encode(_image: DecodedImage, s: Size, mayHaveAlpha: boolean): Promise<Blob> {
      codec.encoded.push(s);
      const type = alpha && mayHaveAlpha ? "image/png" : "image/jpeg";
      return new Blob([new Uint8Array(Math.round(s.width * s.height * bytesPerPixel))], { type });
    },
  };
  return codec;
}

// Each format's first bytes (what the server reads the format from).
const SIGNATURES: Record<string, number[]> = {
  "image/png": [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a],
  "image/jpeg": [0xff, 0xd8, 0xff, 0xe0],
  "image/webp": [0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50],
  "image/bmp": [0x42, 0x4d],
  "image/gif": [0x47, 0x49, 0x46, 0x38, 0x39, 0x61],
  "image/tiff": [0x49, 0x49, 0x2a, 0x00],
  "image/heic": [0, 0, 0, 0x18, 0x66, 0x74, 0x79, 0x70, 0x68, 0x65, 0x69, 0x63],
  "image/heif": [0, 0, 0, 0x18, 0x66, 0x74, 0x79, 0x70, 0x6d, 0x69, 0x66, 0x31],
};

/** A file of ``bytes`` bytes starting with ``signature``'s format bytes (default: the one ``type`` names). */
function fileOf(bytes: number, name: string, type: string, signature: string = type): File {
  const data = new Uint8Array(bytes);
  data.set((SIGNATURES[signature] ?? []).slice(0, bytes));
  return new File([data], name, { type, lastModified: 1 });
}

describe("preparing an upload", () => {
  it("sends a small image unchanged: the same file, byte for byte", async () => {
    const file = fileOf(1234, "small.png", "image/png");
    const codec = fakeCodec({ width: 1200, height: 900 });
    const out = await prepareUpload(file, "start", LIMITS, codec);
    expect(out.file).toBe(file);
    expect(out.note).toBeNull();
    expect(codec.encoded).toEqual([]);
    expect(codec.closed).toBe(1);
  });

  it("reduces a large starting image to the cover of the largest canvas and says so", async () => {
    const file = fileOf(40_000_000, "noise.png", "image/png");
    const out = await prepareUpload(file, "start", LIMITS, fakeCodec({ width: 8000, height: 6000 }));
    expect(out.to).toEqual({ width: 1536, height: 1152 });
    expect(out.note).toBe("Reduced from 8000×6000 to 1536×1152 to the size the app uses");
    expect(out.file.name).toBe("noise.jpg");
    expect(out.file.type).toBe("image/jpeg");
    expect(out.file.size).toBe(1536 * 1152 * 3);
  });

  it("keeps a transparent image's alpha (PNG) and shrinks it further until it fits the byte limit", async () => {
    const file = fileOf(90_000_000, "cutout.png", "image/png");
    const codec = fakeCodec({ width: 6000, height: 4500 }, 4, true);
    const out = await prepareUpload(file, "cast", LIMITS, codec);
    expect(codec.encoded[0]).toEqual({ width: 4096, height: 3072 }); // 4096x3072x4 > 32 MiB: shrunk again
    expect(codec.encoded.length).toBeGreaterThan(1);
    expect(out.file.size).toBeLessThanOrEqual(LIMITS.bytes);
    expect(out.file.type).toBe("image/png");
    expect(out.note).toBe(`Reduced from 6000×4500 to ${out.to!.width}×${out.to!.height} to the size the app uses`);
  });

  it("re-encodes an image within its size but over the byte limit", async () => {
    const file = fileOf(LIMITS.bytes + 10, "big.png", "image/png");
    const out = await prepareUpload(file, "reference", LIMITS, fakeCodec({ width: 2000, height: 1500 }));
    expect(out.to).toEqual({ width: 2000, height: 1500 });
    expect(out.note).toBe("Re-encoded 2000×1500 to fit the upload limit");
  });

  it("never asks for alpha from a JPEG, and sends a server format the browser cannot decode as it is", async () => {
    const jpeg = await prepareUpload(fileOf(10, "p.jpg", "image/jpeg"), "cast", LIMITS, fakeCodec({ width: 9000, height: 6000 }, 3, true));
    expect(jpeg.file.type).toBe("image/jpeg");
    const broken: ImageCodec = { decode: () => Promise.reject(new Error("no")), encode: () => Promise.reject(new Error("no")) };
    const png = fileOf(10, "damaged.png", "image/png");
    const out = await prepareUpload(png, "start", LIMITS, broken);
    expect(out.file).toBe(png); // the server says what is wrong with it
    expect(out.error ?? null).toBeNull();
  });

  it("words the note under the picker, with the file's name when several were picked", () => {
    const original = fileOf(10, "huge.png", "image/png");
    const reduced = { file: original, note: "Reduced from 8000×6000 to 1536×1152 to the size the app uses", from: null, to: null };
    expect(uploadNote(reduced, original, false)).toBe("Reduced from 8000×6000 to 1536×1152 to the size the app uses.");
    expect(uploadNote(reduced, original, true)).toBe("huge.png: Reduced from 8000×6000 to 1536×1152 to the size the app uses");
    expect(uploadNote({ ...reduced, note: null }, original, false)).toBeNull();
  });

  it("fetches the limits once and retries after a failure", async () => {
    let calls = 0;
    await expect(uploadLimits(() => (calls += 1, Promise.reject(new Error("offline"))))).rejects.toThrow("offline");
    expect(await uploadLimits(() => (calls += 1, Promise.resolve(LIMITS)))).toBe(LIMITS);
    expect(await uploadLimits(() => (calls += 1, Promise.resolve(LIMITS)))).toBe(LIMITS);
    expect(calls).toBe(2);
  });
});

// No picker offers a file the server then refuses.
describe("formats the server does not take", () => {
  it("offers in every picker only the server's formats and the ones the page converts", () => {
    expect(PICKER_ACCEPT.split(",")).toEqual(pickerTypes(LIMITS.formats));
    expect(PICKER_ACCEPT).not.toContain("tiff");
    for (const t of PICKER_ACCEPT.split(",")) expect(LIMITS.formats.includes(t) || CONVERTED_TYPES.includes(t)).toBe(true);
    expect(formatList(LIMITS.formats)).toBe("PNG, JPEG, WebP, BMP or GIF");
  });

  it("reads the format from the file's first bytes, as the server does", () => {
    for (const [type, bytes] of Object.entries(SIGNATURES)) expect(sniffType(new Uint8Array([...bytes, 0, 0, 0, 0]))).toBe(type);
    expect(sniffType(new Uint8Array(16))).toBeNull();
  });

  it("converts a small BMP whatever its size (JPEG without transparency), and says so", async () => {
    const codec = fakeCodec({ width: 800, height: 600 });
    const out = await prepareUpload(fileOf(1440054, "scan.bmp", "image/bmp"), "start", LIMITS, codec);
    expect(codec.encoded).toEqual([{ width: 800, height: 600 }]);
    expect(out.file.type).toBe("image/jpeg");
    expect(out.file.name).toBe("scan.jpg");
    expect(out.note).toBe("Converted from BMP to JPEG");
    expect(out.error ?? null).toBeNull();
  });

  it("keeps a GIF's transparency as PNG, and a big BMP is converted and reduced by the same rule", async () => {
    const gif = await prepareUpload(fileOf(500, "logo.gif", "image/gif"), "reference", LIMITS, fakeCodec({ width: 300, height: 200 }, 4, true));
    expect(gif.file.type).toBe("image/png");
    expect(gif.note).toBe("Converted from GIF to PNG");
    const big = await prepareUpload(fileOf(500, "big.bmp", "image/bmp"), "cast", LIMITS, fakeCodec({ width: 6000, height: 4000 }, 1));
    expect(big.to).toEqual({ width: 4096, height: 2731 });
    expect(big.note).toBe("Converted from BMP to JPEG and reduced from 6000×4000 to 4096×2731 to the size the app uses");
  });

  it("converts by the bytes, not the name: a BMP named .png is converted", async () => {
    const out = await prepareUpload(fileOf(500, "renamed.png", "image/png", "image/bmp"), "start", LIMITS, fakeCodec({ width: 640, height: 480 }));
    expect(out.note).toBe("Converted from BMP to JPEG");
  });

  it("does not send a file the browser cannot decode in a format the server does not take, and says which work", async () => {
    const broken: ImageCodec = { decode: () => Promise.reject(new Error("no")), encode: () => Promise.reject(new Error("no")) };
    const tiff = fileOf(10, "scan.tiff", "image/tiff");
    const out = await prepareUpload(tiff, "cast", LIMITS, broken);
    expect(out.error).toBe("TIFF images cannot be used here: choose a PNG, JPEG, WebP, BMP or GIF image instead.");
    expect(uploadNote(out, tiff, false)).toBeNull();
    expect(uploadProblem(out, tiff, false)).toBe(out.error);
    expect(uploadProblem(out, tiff, true)).toBe(`scan.tiff: ${out.error}`);
    const heic = await prepareUpload(fileOf(16, "photo.heic", "", "image/heic"), "start", LIMITS, broken);
    expect(heic.error).toBe("HEIC images cannot be used here: choose a PNG, JPEG, WebP, BMP or GIF image instead.");
  });

  it.each([
    // [name, type, the format of its bytes ("": none), the format the words name (null: not a picture the app can read)]
    ["page.png", "image/png", "", null],
    ["page.png", "", "", null], // only its name says so
    ["page.jpg", "", "", null],
    ["page.jpg", "image/avif", "", null],
    ["page.WEBP", "image/webp", "", null],
    ["broken.bmp", "image/bmp", "image/bmp", null], // it starts like one, and cannot be read
    ["broken.gif", "image/gif", "image/gif", null],
    ["page.html", "text/html", "", null],
    ["page.xhtml", "application/xhtml+xml", "", null],
    ["notes.txt", "text/plain", "", null],
    ["notes.xyz", "", "", null],
    ["notes.heic", "", "", null],
    ["made-up", "", "", null],
    ["made-up", "image/avif", "", null],
    ["clip.mp4", "video/mp4", "", null],
    ["phone.heic", "", "image/heic", "HEIC"],
    ["phone.heic", "image/heic", "image/heic", "HEIC"],
    ["phone.jpg", "image/jpeg", "image/heic", "HEIC"], // renamed
    ["phone.heif", "", "image/heif", "HEIF"],
    ["scan.tiff", "image/tiff", "image/tiff", "TIFF"],
    ["scan.png", "image/png", "image/tiff", "TIFF"],
    ["scan.tif", "image/tiff", "", "TIFF"], // a kind of TIFF with other first bytes
    ["drawing.svg", "image/svg+xml", "", "SVG"],
    ["photo.avif", "image/avif", "", "AVIF"],
  ])("says of %s (type %j, the bytes of %j) that its format cannot be used (%j), or that it is not such a picture", async (name, type, bytes, called) => {
    const broken: ImageCodec = { decode: () => Promise.reject(new Error("no")), encode: () => Promise.reject(new Error("no")) };
    const out = await prepareUpload(fileOf(16, name, type, bytes || "none"), "start", LIMITS, broken);
    const what = called === null ? "This file is not a picture the app can read" : `${called} images cannot be used here`;
    expect(out.error).toBe(`${what}: choose a PNG, JPEG, WebP, BMP or GIF image instead.`);
  });

  it("does not take a video or an AVIF, whose files start alike, for HEIC", () => {
    for (const brand of ["isom", "mp42", "avif", "qt  "]) {
      expect(sniffType(new TextEncoder().encode(`\0\0\0\x18ftyp${brand}\0\0\0\0`))).toBeNull();
    }
  });

  it("still converts what the browser can read, whatever its bytes or its name are", async () => {
    for (const [name, type, bytes] of [["p.heic", "", "image/heic"], ["p.avif", "image/avif", "none"], ["p", "", "none"]]) {
      const out = await prepareUpload(fileOf(16, name, type, bytes), "start", LIMITS, fakeCodec({ width: 640, height: 480 }));
      expect([out.error ?? null, out.file.type]).toEqual([null, "image/jpeg"]);
    }
  });
});

describe("preparing an upload without the server's limits", () => {
  it("sends a picture as it is, and a file whose own bytes are no picture not at all, with the words used with them", async () => {
    const png = fileOf(1234, "small.png", "image/png");
    expect(await prepareWithoutLimits(png)).toEqual({ file: png, note: null, from: null, to: null });
    const bmp = fileOf(1234, "old.bmp", "image/bmp"); // converted when the limits are known; sent as it is here
    expect((await prepareWithoutLimits(bmp)).error).toBeUndefined();
    const page = fileOf(1234, "made-up.png", "image/png", "none"); // called a PNG, but no picture
    const said = await prepareWithoutLimits(page);
    expect(said.error).toBe("This file is not a picture the app can read: choose a PNG, JPEG, WebP, BMP or GIF image instead.");
    const unreadable: ImageCodec = { decode: () => Promise.reject(new Error("not a picture")), encode: () => Promise.reject(new Error("unused")) };
    expect(said.error).toBe((await prepareUpload(page, "start", LIMITS, unreadable)).error); // as with the limits
    expect((await prepareWithoutLimits(fileOf(1234, "photo.heic", "", "image/heic"))).error).toBe(
      "HEIC images cannot be used here: choose a PNG, JPEG, WebP, BMP or GIF image instead.",
    );
  });
});