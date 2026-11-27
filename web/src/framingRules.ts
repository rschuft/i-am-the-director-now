// The starting image's crop window (the Owner's request of 2026-11-24): pure rules of the preview.
// The server proposes the window (around the faces, else centred: media/framing.py) in the image's own pixels; the
// Owner may slide it along the image's free axis (the one the scene's shape cuts), never resize it. Only a window the
// Owner moved is sent with Start scene; the server checks it again and cuts exactly there.

export interface FrameBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type FrameAxis = "x" | "y" | null;
export type FrameReason = "faces" | "center" | "user";

export interface FrameProposal {
  reason: FrameReason;
  box: FrameBox;
  axis: FrameAxis;
  offset: number;
  image: [number, number];
  size: [number, number];
  faces: FrameBox[];
  kept?: number;
  note?: string;
}

/** ``value`` within ``lo..hi``. */
function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

/** The window slid by ``dx, dy`` image pixels along ``axis`` only, kept inside the ``imageW x imageH`` image. */
export function movedBox(box: FrameBox, axis: FrameAxis, dx: number, dy: number, imageW: number, imageH: number): FrameBox {
  if (axis === "x") return { ...box, x: clamp(box.x + dx, 0, Math.max(0, imageW - box.w)) };
  if (axis === "y") return { ...box, y: clamp(box.y + dy, 0, Math.max(0, imageH - box.h)) };
  return box;
}

/** A pointer movement on the preview (CSS pixels) in image pixels, for a preview ``shownW`` pixels wide. */
export function toImagePixels(delta: number, imageW: number, shownW: number): number {
  return shownW > 0 ? (delta * imageW) / shownW : 0;
}

/** One arrow-key step: a twentieth of the free axis' travel (at least one pixel). */
export function keyStep(box: FrameBox, axis: FrameAxis, imageW: number, imageH: number): number {
  const travel = axis === "x" ? imageW - box.w : axis === "y" ? imageH - box.h : 0;
  return Math.max(1, travel / 20);
}

/** The centred window (the server's cut when it cannot propose one: upstream's cover scale), in image pixels. */
export function centredBox(imageW: number, imageH: number, width: number, height: number): { box: FrameBox; axis: FrameAxis } {
  const scale = Math.max(height / imageH, width / imageW);
  const w = width / scale;
  const h = height / scale;
  const overX = Math.ceil(imageW * scale) - width;
  const overY = Math.ceil(imageH * scale) - height;
  const axis: FrameAxis = overY > overX ? "y" : overX > 0 ? "x" : overY > 0 ? "y" : null;
  return { box: { x: (imageW - w) / 2, y: (imageH - h) / 2, w, h }, axis };
}

/** The server's note for a centred proposal without a face detector (media/anchors.py NO_DETECTOR_NOTE). */
export const NO_DETECTOR_NOTE = "no face detector is installed";

/** The line under the preview: why the window lies where it does. */
export function frameNote(proposal: Pick<FrameProposal, "reason" | "axis" | "faces" | "kept" | "note"> | null, moved: boolean): string {
  if (!proposal) return "The scene starts from the bright area.";
  if (proposal.axis === null) return "The whole image fits the scene: nothing is cut.";
  const drag = proposal.axis === "y" ? "drag it up or down" : "drag it sideways";
  if (moved) return `The scene starts from the bright area you placed; ${drag} to change it.`;
  if (proposal.reason === "faces") {
    const all = proposal.kept === proposal.faces.length;
    const faces = proposal.faces.length === 1 ? "the face" : all ? "the faces" : "the largest faces";
    return `The scene starts from the bright area, placed around ${faces}; ${drag} to change it.`;
  }
  if (proposal.note === NO_DETECTOR_NOTE) {
    return `The scene starts from the bright area, centred: not placed by face (no face detector); ${drag} to place it.`;
  }
  const why = proposal.note === "no face was found" ? " (no face found)" : "";
  return `The scene starts from the bright area, centred${why}; ${drag} to change it.`;
}

/** The share of the shown image (0..1) each edge of ``box`` sits at, for drawing it over the preview. */
export function boxPercent(box: FrameBox, imageW: number, imageH: number): { left: number; top: number; width: number; height: number } {
  return {
    left: (100 * box.x) / imageW,
    top: (100 * box.y) / imageH,
    width: (100 * box.w) / imageW,
    height: (100 * box.h) / imageH,
  };
}
