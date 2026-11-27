import { describe, expect, it } from "vitest";
import { boxPercent, centredBox, frameNote, keyStep, movedBox, NO_DETECTOR_NOTE, toImagePixels } from "./framingRules";

// The starting image's crop window, slid along its free axis only and kept inside the image.
describe("the crop window of the starting image", () => {
  const tall = { x: 0, y: 645, w: 1080, h: 630 }; // a 1080x1920 portrait at 768x448

  it("slides along the free axis only and stays inside the image", () => {
    expect(movedBox(tall, "y", 300, -200, 1080, 1920)).toEqual({ x: 0, y: 445, w: 1080, h: 630 });
    expect(movedBox(tall, "y", 0, -5000, 1080, 1920).y).toBe(0);
    expect(movedBox(tall, "y", 0, 5000, 1080, 1920).y).toBe(1920 - 630);
    const wide = { x: 400, y: 0, w: 1371.4, h: 800 };
    expect(movedBox(wide, "x", 90, 90, 1920, 800)).toEqual({ ...wide, x: 490 });
    expect(movedBox(wide, "x", 9000, 0, 1920, 800).x).toBeCloseTo(1920 - 1371.4);
    expect(movedBox(wide, null, 50, 50, 1920, 800)).toBe(wide); // the image has the scene's shape: nothing moves
  });

  it("turns a pointer movement on the shown image into image pixels", () => {
    expect(toImagePixels(10, 1080, 270)).toBe(40); // shown at a quarter of its size
    expect(toImagePixels(10, 1080, 0)).toBe(0);
    expect(keyStep(tall, "y", 1080, 1920)).toBeCloseTo((1920 - 630) / 20);
    expect(keyStep({ x: 0, y: 0, w: 768, h: 448 }, null, 768, 448)).toBe(1);
  });

  it("knows the server's centred window and draws a box in percent", () => {
    const { box, axis } = centredBox(1080, 1920, 768, 448);
    expect(axis).toBe("y");
    expect(box.w).toBeCloseTo(1080);
    expect(box.h).toBeCloseTo(630);
    expect(box.y).toBeCloseTo(645);
    expect(centredBox(1920, 800, 768, 448).axis).toBe("x"); // the ceil's spare row does not make it vertical
    expect(centredBox(1536, 896, 768, 448).axis).toBeNull();
    expect(boxPercent(tall, 1080, 1920)).toEqual({ left: 0, top: (100 * 645) / 1920, width: 100, height: (100 * 630) / 1920 });
  });

  it("says why the window lies where it does", () => {
    const face = { x: 1, y: 1, w: 1, h: 1 };
    expect(frameNote({ reason: "faces", axis: "y", faces: [face], kept: 1 }, false)).toBe(
      "The scene starts from the bright area, placed around the face; drag it up or down to change it.",
    );
    expect(frameNote({ reason: "faces", axis: "x", faces: [face, face, face], kept: 2 }, false)).toMatch(
      /around the largest faces; drag it sideways/,
    );
    // W16b: without the face detector it says plainly that the window was not placed by face (the Owner places it).
    expect(frameNote({ reason: "center", axis: "y", faces: [], note: NO_DETECTOR_NOTE }, false)).toBe(
      "The scene starts from the bright area, centred: not placed by face (no face detector); drag it up or down to place it.",
    );
    expect(frameNote({ reason: "center", axis: "y", faces: [], note: "no face was found" }, false)).toMatch(
      /centred \(no face found\)/,
    );
    expect(frameNote({ reason: "faces", axis: "y", faces: [face], kept: 1 }, true)).toMatch(/you placed/);
    expect(frameNote({ reason: "center", axis: null, faces: [] }, false)).toBe("The whole image fits the scene: nothing is cut.");
  });
});
