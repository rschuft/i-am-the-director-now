import { afterEach, describe, expect, it, vi } from "vitest";

import { foundFor, openPreview, previewOf } from "./filePreview";

// A chosen file's preview: its type comes from its own first bytes, never from its name or its stated type.

const START: Record<string, number[]> = {
  "image/png": [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a],
  "image/jpeg": [0xff, 0xd8, 0xff],
  "image/webp": [0x52, 0x49, 0x46, 0x46, 0x10, 0, 0, 0, 0x57, 0x45, 0x42, 0x50],
  "image/bmp": [0x42, 0x4d],
  "image/gif": [0x47, 0x49, 0x46, 0x38, 0x39, 0x61],
};

function made(start: number[], rest: string, name: string, type: string): File {
  return new File([new Uint8Array(start), rest], name, { type });
}

async function bytes(blob: Blob): Promise<number[]> {
  return [...new Uint8Array(await blob.arrayBuffer())];
}

describe("the preview's type", () => {
  const stated = [
    ["picture.png", "image/png"],
    ["page.html", "text/html"],
    ["page.xhtml", "application/xhtml+xml"],
    ["drawing.svg", "image/svg+xml"],
    ["notes.xml", "text/xml"],
    ["none", ""],
  ];
  for (const [type, start] of Object.entries(START)) {
    it.each(stated)(`is ${type} for such a file called %s with the type %j, whose bytes are kept`, async (name, says) => {
      const file = made(start, "<p>made up</p>", name, says);
      const { blob, problem } = await previewOf(file);
      expect(blob?.type).toBe(type);
      expect(problem).toBeNull();
      expect(await bytes(blob!)).toEqual(await bytes(file));
      expect(file.type).toBe(says); // the file itself, which is uploaded, is left as it is
    });
  }

  it.each([
    ["page.png", "image/png", "<!doctype html><p>made up</p>", null],
    ["page.html", "text/html", "<!doctype html><p>made up</p>", null],
    ["drawing.svg", "image/svg+xml", "<svg xmlns='http://www.w3.org/2000/svg'/>", "SVG"],
    ["picture.webp", "image/webp", "RIFF but not a picture", null],
    ["empty.jpg", "image/jpeg", "", null],
    ["scan.tiff", "image/tiff", "II*\0made up", "TIFF"],
    ["phone.heic", "", "\0\0\0\x18ftypheic", "HEIC"],
  ])("a file called %s that is not such a picture has none, and the reason is in words", async (name, type, content, called) => {
    const { blob, problem } = await previewOf(new File([content], name, { type }));
    expect(blob).toBeNull();
    const what = called === null ? "This file is not a picture the app can read" : `${called} images cannot be used here`;
    expect(problem).toBe(`${what}: choose a PNG, JPEG, WebP, BMP or GIF image instead.`);
  });

  it("a file that cannot be read has no preview", async () => {
    const file = made(START["image/png"], "", "gone.png", "image/png");
    vi.spyOn(file, "slice").mockReturnValue({ arrayBuffer: () => Promise.reject(new Error("made up")) } as unknown as Blob);
    expect((await previewOf(file)).blob).toBeNull();
  });
});

describe("the preview's URL", () => {
  afterEach(() => vi.restoreAllMocks());

  function watched() {
    const live = new Set<string>();
    let count = 0;
    const create = vi.spyOn(URL, "createObjectURL").mockImplementation((blob) => {
      const url = `blob:made-up/${(count += 1)}/${(blob as Blob).type}`;
      live.add(url);
      return url;
    });
    vi.spyOn(URL, "revokeObjectURL").mockImplementation((url) => void live.delete(url));
    return { live, create };
  }

  /** A file whose first bytes are known only when ``release`` is called. */
  function held(start: number[]) {
    const file = made(start, "", "made-up.png", "image/png");
    const head = file.slice(0, 16);
    let release = () => undefined as void;
    const known = new Promise<void>((resolve) => (release = () => resolve()));
    const answered = known.then(() => head.arrayBuffer());
    vi.spyOn(file, "slice").mockReturnValue({ arrayBuffer: () => answered } as unknown as Blob);
    return { file, release, answered };
  }

  it("is made once from the typed blob and revoked when the preview is let go", async () => {
    const { live } = watched();
    let close = () => undefined as void;
    const url = await new Promise<string | null>((ready) => {
      close = openPreview(made(START["image/jpeg"], "", "page.html", "text/html"), ready);
    });
    expect(url).toBe("blob:made-up/1/image/jpeg");
    expect([...live]).toEqual([url]);
    close();
    expect([...live]).toEqual([]);
  });

  it("is never made when the preview is let go before the type is known", async () => {
    const { live, create } = watched();
    const first = held(START["image/png"]);
    const ready = vi.fn();
    openPreview(first.file, ready)();
    // The next file's type is known first; then the earlier file's, which is no longer shown.
    const next = await new Promise<string | null>((shown) => {
      openPreview(made(START["image/webp"], "", "next.webp", "image/webp"), shown);
    });
    first.release();
    await first.answered;
    await previewOf(made(START["image/png"], "", "later.png", "image/png")); // all that the answer starts has run by then
    expect(ready).not.toHaveBeenCalled();
    expect(create).toHaveBeenCalledTimes(1);
    expect([...live]).toEqual([next]);
  });

  it("is shown only for the file it was made from, not for another one with the same name and bytes", () => {
    const first = made(START["image/png"], "", "same.png", "image/png");
    const second = made(START["image/png"], "", "same.png", "image/png");
    const shown = { file: first, url: "blob:made-up/first" };
    expect(foundFor(shown, first)).toBe(shown);
    expect(foundFor(shown, second)).toBeNull();
    expect(foundFor(null, first)).toBeNull();
  });

  it("is none for another kind of file, and the words come with it", async () => {
    const { create } = watched();
    const [url, problem] = await new Promise<[string | null, string | null]>((resolve) => {
      openPreview(new File(["<svg/>"], "drawing.svg", { type: "image/svg+xml" }), (u, p) => resolve([u, p]));
    });
    expect(url).toBeNull();
    expect(problem).toMatch(/^SVG images cannot be used here/);
    expect(create).not.toHaveBeenCalled();
  });
});
