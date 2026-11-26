import { describe, expect, it } from "vitest";

import {
  type DecodedImage,
  type ImageCodec,
  type Size,
  type UploadLimits,
  prepareUpload,
  reducedName,
  reducedNote,
  scaleFor,
  sentUnchanged,
  shrinkStep,
  targetSize,
  uploadLimits,
} from "./uploadSizing";
import { uploadNote } from "./UploadNote";

// Post-S13 U2 (the Owner's requests of 2026-11-25): big images are reduced to the size the app uses before they are
// sent. The limits are the API's (these are the values GET /api/uploads/limits serves at the time of writing).

const LIMITS: UploadLimits = {
  bytes: 32 * 1024 * 1024,
  pixels: 50_000_000,
  start: { cover: { width: 1536, height: 896 } },
  reference: { long_side: 2048 },
  cast: { long_side: 4096 },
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

function fileOf(bytes: number, name: string, type: string): File {
  return new File([new Uint8Array(bytes)], name, { type, lastModified: 1 });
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

  it("never asks for alpha from a JPEG, and sends a file the browser cannot decode as it is", async () => {
    const jpeg = await prepareUpload(fileOf(10, "p.jpg", "image/jpeg"), "cast", LIMITS, fakeCodec({ width: 9000, height: 6000 }, 3, true));
    expect(jpeg.file.type).toBe("image/jpeg");
    const broken: ImageCodec = { decode: () => Promise.reject(new Error("no")), encode: () => Promise.reject(new Error("no")) };
    const tiff = fileOf(10, "scan.tiff", "image/tiff");
    expect((await prepareUpload(tiff, "start", LIMITS, broken)).file).toBe(tiff);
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
