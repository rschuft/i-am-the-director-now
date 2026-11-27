// A picture with its faces and a person box: click a face to choose that person, or draw, move and resize the box.
// The Cast's photos and a scene's reference pictures share it (one crop editor, the Cast's box rules).

import { type PointerEvent as ReactPointerEvent, type ReactNode, useRef, useState } from "react";
import { type Box, displayScale, drawnBox, moveBox, type Orientation, orientationOf, resizeBox } from "./castRules";

type Drag = { mode: "move" | "resize" | "draw"; startX: number; startY: number; origin: Box; moved: boolean; box: Box | null };

export interface FaceBoxFrameProps {
  url: string;
  width: number; // the picture's pixels
  height: number;
  faces: Box[]; // the faces found, in the picture's pixels
  box: Box | null; // the chosen box
  orientation: Orientation; // the box's bucket (a moved or resized box keeps it)
  busy: boolean;
  frameHeight: number; // the frame's height on the page
  chosenFace?: number | null; // the face the box is for (marked)
  faceLabel?: (index: number) => string; // a face marker's accessible name
  onFace: (index: number) => void;
  onBox: (box: Box, orientation: Orientation) => Promise<unknown>; // a drawn, moved or resized box
  children?: ReactNode; // overlays on the picture
}

export function FaceBoxFrame({
  url,
  width,
  height,
  faces,
  box: chosen,
  orientation,
  busy,
  frameHeight,
  chosenFace = null,
  faceLabel = (i) => `Face ${i + 1}: choose this person`,
  onFace,
  onBox,
  children,
}: FaceBoxFrameProps) {
  const frame = useRef<HTMLDivElement>(null);
  const [draft, setDraft] = useState<Box | null>(null);
  const drag = useRef<Drag | null>(null);
  const box = draft ?? chosen;

  const toPicture = (event: ReactPointerEvent): [number, number] => {
    const rect = frame.current?.getBoundingClientRect();
    if (!rect) return [0, 0];
    const k = displayScale(width, rect.width);
    return [(event.clientX - rect.left) / k, (event.clientY - rect.top) / k];
  };

  const begin = (mode: Drag["mode"], event: ReactPointerEvent) => {
    if (busy) return;
    event.preventDefault();
    event.stopPropagation();
    const [x, y] = toPicture(event);
    const origin = box ?? { x, y, w: 0, h: 0 };
    drag.current = { mode, startX: x, startY: y, origin, moved: false, box: null };
    frame.current?.setPointerCapture(event.pointerId);
  };

  const onMove = (event: ReactPointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const [x, y] = toPicture(event);
    const dx = x - d.startX;
    const dy = y - d.startY;
    if (Math.abs(dx) + Math.abs(dy) > 2) d.moved = true;
    if (!d.moved) return;
    // The drag's box lives in the ref (the pointerup handler may run before React re-renders); the state draws it.
    if (d.mode === "move") d.box = moveBox(d.origin, dx, dy, width, height);
    else if (d.mode === "resize") d.box = resizeBox(d.origin, dx, orientation, width, height);
    else d.box = drawnBox(d.startX, d.startY, x, y, Math.abs(dy) > Math.abs(dx) ? "portrait" : "landscape", width, height);
    setDraft(d.box);
  };

  const end = (event: ReactPointerEvent) => {
    const d = drag.current;
    drag.current = null;
    frame.current?.releasePointerCapture?.(event.pointerId);
    if (!d || !d.moved || !d.box) {
      setDraft(null);
      return;
    }
    const drawn = d.box;
    // A drawn box takes the bucket of the drag's shape (taller than wide: portrait); a moved or resized one keeps its own.
    const bucket = d.mode === "draw" ? orientationOf(drawn) : orientation;
    void onBox(drawn, bucket).finally(() => setDraft(null));
  };

  const k = 100 / width; // percentages of the picture width
  const kh = 100 / height;
  const pct = (b: Box) => ({ left: `${b.x * k}%`, top: `${b.y * kh}%`, width: `${b.w * k}%`, height: `${b.h * kh}%` });

  return (
    <div
      className="cast-frame"
      ref={frame}
      data-testid="face-box-frame"
      style={{ aspectRatio: `${width} / ${height}`, width: `min(100%, ${Math.round((frameHeight * width) / height)}px)` }}
      onPointerDown={(e) => begin("draw", e)}
      onPointerMove={onMove}
      onPointerUp={end}
      onPointerCancel={end}
    >
      <img src={url} alt="" draggable={false} />
      {children}
      {faces.map((f, i) => (
        <button
          key={i}
          type="button"
          className={`cast-face ${chosenFace === i ? "chosen" : ""}`}
          data-testid="face-marker"
          data-index={i}
          data-chosen={chosenFace === i ? "yes" : "no"}
          style={pct(f)}
          title="This person"
          aria-label={faceLabel(i)}
          disabled={busy}
          onPointerDown={(e) => e.stopPropagation()}
          onClick={() => onFace(i)}
        />
      ))}
      {box && (
        <div className={`cast-box ${draft ? "dragging" : ""}`} data-testid="cast-box" style={pct(box)} onPointerDown={(e) => begin("move", e)}>
          <span className="cast-box-handle" data-testid="cast-box-handle" onPointerDown={(e) => begin("resize", e)} />
        </div>
      )}
    </div>
  );
}
