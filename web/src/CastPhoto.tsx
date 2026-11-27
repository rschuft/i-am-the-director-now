// One cast photo: its face box, crop and caption.

import { type PointerEvent as ReactPointerEvent, useEffect, useRef, useState } from "react";
import {
  type CastPhoto,
  type CastView,
  editCastPhoto,
  redraftCaption,
  removeCastPhoto,
  setCastBox,
  setLoraReference,
} from "./api";
import {
  type Box,
  boxHint,
  captionStatusText,
  displayScale,
  drawnBox,
  moveBox,
  type Orientation,
  orientationOf,
  PORTRAIT_NOT_TRAINED,
  portraitPhotoText,
  resizeBox,
  syncedCaption,
  viewControl,
} from "./castRules";

const FRAME_H = 200; // a photo's frame height in the grid (was 360): compact cards

// --- one photo ------------------------------------------------------------------------------------

interface PhotoCardProps {
  photo: CastPhoto;
  trigger: string;
  detector: boolean;
  busy: boolean;
  run: (change: () => Promise<CastView>) => Promise<CastView | null>;
  loraId?: string | null; // the actor's LoRA (its reference image can be chosen from the photos)
  isReference?: boolean; // this photo is the LoRA's reference image
}

type Drag = { mode: "move" | "resize" | "draw"; startX: number; startY: number; origin: Box; moved: boolean; box: Box | null };

export function PhotoCard({ photo, trigger, detector, busy, run, loraId = null, isReference = false }: PhotoCardProps) {
  const frame = useRef<HTMLDivElement>(null);
  const [draft, setDraft] = useState<Box | null>(null);
  const drag = useRef<Drag | null>(null);
  const [caption, setCaption] = useState(photo.caption ?? "");
  // A refresh (a draft arriving, the training poll) never replaces words being typed.
  const dirty = useRef(false);
  useEffect(() => setCaption((local) => syncedCaption(local, photo.caption, dirty.current)), [photo.caption]);
  const box = draft ?? photo.box;
  const orientation: Orientation = photo.orientation ?? (photo.height > photo.width ? "portrait" : "landscape");
  const hint = boxHint(photo.faces.length, photo.box !== null, detector);
  const viewChoice = viewControl(photo.framing, photo.view);

  const toPhoto = (event: ReactPointerEvent): [number, number] => {
    const rect = frame.current?.getBoundingClientRect();
    if (!rect) return [0, 0];
    const k = displayScale(photo.width, rect.width);
    return [(event.clientX - rect.left) / k, (event.clientY - rect.top) / k];
  };

  const begin = (mode: Drag["mode"], event: ReactPointerEvent) => {
    if (busy) return;
    event.preventDefault();
    event.stopPropagation();
    const [x, y] = toPhoto(event);
    const origin = box ?? { x, y, w: 0, h: 0 };
    drag.current = { mode, startX: x, startY: y, origin, moved: false, box: null };
    frame.current?.setPointerCapture(event.pointerId);
  };

  const onMove = (event: ReactPointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const [x, y] = toPhoto(event);
    const dx = x - d.startX;
    const dy = y - d.startY;
    if (Math.abs(dx) + Math.abs(dy) > 2) d.moved = true;
    if (!d.moved) return;
    // The drag's box lives in the ref (the pointerup handler may run before React re-renders); the state draws it.
    if (d.mode === "move") d.box = moveBox(d.origin, dx, dy, photo.width, photo.height);
    else if (d.mode === "resize") d.box = resizeBox(d.origin, dx, orientation, photo.width, photo.height);
    else d.box = drawnBox(d.startX, d.startY, x, y, Math.abs(dy) > Math.abs(dx) ? "portrait" : "landscape", photo.width, photo.height);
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
    const chosen = d.box;
    // A drawn box takes the bucket of the drag's shape (taller than wide: portrait); a moved or resized one keeps its own.
    const bucket = d.mode === "draw" ? orientationOf(chosen) : orientation;
    void run(() => setCastBox(photo.photo_id, { box: chosen, orientation: bucket })).finally(() => setDraft(null));
  };

  const k = 100 / photo.width; // percentages of the photo width
  const kh = 100 / photo.height;
  const pct = (b: Box) => ({ left: `${b.x * k}%`, top: `${b.y * kh}%`, width: `${b.w * k}%`, height: `${b.h * kh}%` });

  return (
    <article
      className="cast-photo"
      data-testid="cast-photo"
      data-photo-id={photo.photo_id}
      data-position={photo.position}
      data-box-origin={photo.box_origin ?? ""}
      data-view={photo.view ?? ""}
      data-faces={photo.faces.length}
    >
      <div
        className="cast-frame"
        ref={frame}
        style={{ aspectRatio: `${photo.width} / ${photo.height}`, width: `min(100%, ${Math.round((FRAME_H * photo.width) / photo.height)}px)` }}
        onPointerDown={(e) => begin("draw", e)}
        onPointerMove={onMove}
        onPointerUp={end}
        onPointerCancel={end}
      >
        <img src={photo.url} alt="" draggable={false} />
        {photo.portrait && (
          <span className="cast-portrait-badge" data-testid="cast-photo-portrait" title={`Made by LoRA ${photo.portrait.lora_id}`}>
            {portraitPhotoText(photo.portrait)}
          </span>
        )}
        {photo.faces.map((f, i) => (
          <button
            key={i}
            type="button"
            className="cast-face"
            data-testid="face-marker"
            data-index={i}
            style={pct(f)}
            title="This person"
            aria-label={`Face ${i + 1}: choose this person`}
            disabled={busy}
            onPointerDown={(e) => e.stopPropagation()}
            onClick={() => void run(() => setCastBox(photo.photo_id, { face: i, framing: "head" }))}
          />
        ))}
        {box && (
          <div className={`cast-box ${draft ? "dragging" : ""}`} data-testid="cast-box" style={pct(box)} onPointerDown={(e) => begin("move", e)}>
            <span className="cast-box-handle" data-testid="cast-box-handle" onPointerDown={(e) => begin("resize", e)} />
          </div>
        )}
      </div>
      {hint && (
        <p className="field-note cast-hint" data-testid="cast-hint">
          {hint}
        </p>
      )}
      <div className="cast-tools">
        <button
          type="button"
          className={`secondary small ${photo.framing === "head" ? "active" : ""}`}
          data-testid="cast-framing-head"
          disabled={busy || !photo.box}
          onClick={() => void run(() => setCastBox(photo.photo_id, { framing: "head" }))}
        >
          Head &amp; shoulders
        </button>
        <button
          type="button"
          className={`secondary small ${photo.framing === "body" ? "active" : ""}`}
          data-testid="cast-framing-body"
          disabled={busy || !photo.box}
          onClick={() => void run(() => setCastBox(photo.photo_id, { framing: "body" }))}
        >
          Full body
        </button>
        <button
          type="button"
          className="secondary small"
          data-testid="cast-orientation"
          disabled={busy || !photo.box || photo.framing === "body"}
          title={photo.framing === "body" ? "A full-body crop is always 448×768" : "Switch between the 768×448 and 448×768 crop"}
          onClick={() =>
            void run(() => setCastBox(photo.photo_id, { orientation: orientation === "landscape" ? "portrait" : "landscape" }))
          }
        >
          {orientation === "landscape" ? "768×448" : "448×768"}
        </button>
        <select
          className="ref-role"
          data-testid="cast-view"
          value={viewChoice.value}
          disabled={busy || !photo.box || viewChoice.locked}
          title={viewChoice.title}
          aria-label="View"
          onChange={(e) => void run(() => editCastPhoto(photo.photo_id, { view: e.target.value }))}
        >
          {viewChoice.value === "" && <option value="">View…</option>}
          {viewChoice.options.map(([kind, text]) => (
            <option key={kind} value={kind}>
              {text}
            </option>
          ))}
        </select>
        <button
          type="button"
          className="icon"
          data-testid="cast-remove-photo"
          title="Remove photo"
          aria-label="Remove photo"
          disabled={busy}
          onClick={() => void run(() => removeCastPhoto(photo.photo_id))}
        >
          ×
        </button>
      </div>
      {photo.crop && loraId && (
        <div className="cast-crop-row" data-testid="cast-photo-reference" data-reference={isReference ? "yes" : "no"}>
          {isReference ? (
            <span className="field-note">The reference image of LoRA {loraId}.</span>
          ) : (
            <button
              type="button"
              className="secondary small"
              data-testid="cast-use-as-reference"
              disabled={busy}
              title={`Save this photo with its box as the reference image of LoRA ${loraId}`}
              onClick={() => void run(() => setLoraReference(photo.actor_id, photo.photo_id))}
            >
              Use as LoRA reference
            </button>
          )}
        </div>
      )}
      {photo.crop && (
        <div className="cast-crop-row">
          <img className={`cast-crop ${photo.orientation ?? ""}`} data-testid="cast-crop" src={photo.crop.url} alt="Crop" />
          <span className="field-note">
            Crop {photo.crop.width}×{photo.crop.height}
            {photo.box_origin === "proposed" ? " · proposed" : ""}
          </span>
        </div>
      )}
      {photo.upscale_note && (
        <p className="ref-warning" data-testid="cast-upscaled">
          {photo.upscale_note}
        </p>
      )}
      {photo.portrait && (
        <p className="field-note" data-testid="cast-photo-not-trained">
          {PORTRAIT_NOT_TRAINED}
        </p>
      )}
      {photo.crop && !photo.portrait && (
        <div className="cast-caption">
          <span className="cast-caption-head">
            <span className="cast-trigger-chip" title="Prepended by the trainer">
              {trigger}
            </span>
            <span className="field-note" data-testid="cast-caption-status" data-status={photo.caption_status ?? ""}>
              {captionStatusText(photo.caption_status, photo.caption_origin)}
            </span>
            <button
              type="button"
              className="secondary small"
              data-testid="cast-redraft"
              disabled={busy || photo.caption_status === "queued" || photo.caption_status === "drafting"}
              onClick={() => void run(() => redraftCaption(photo.photo_id))}
            >
              Draft again
            </button>
          </span>
          <textarea
            className="seed-prompt cast-caption-text"
            data-testid="cast-caption"
            rows={2}
            value={caption}
            placeholder={photo.caption_status === "failed" ? "Write the caption" : "The director drafts a caption…"}
            onChange={(e) => {
              dirty.current = true;
              setCaption(e.target.value);
            }}
            onBlur={() => {
              const typed = caption;
              if (typed !== (photo.caption ?? "")) {
                void run(() => editCastPhoto(photo.photo_id, { caption: typed })).then((next) => {
                  if (next !== null) dirty.current = false;
                });
              } else {
                dirty.current = false;
              }
            }}
          />
        </div>
      )}
    </article>
  );
}
