// One cast photo: its face box, crop and caption.

import { useEffect, useRef, useState } from "react";
import {
  type CastPhoto,
  type CastView,
  editCastPhoto,
  fetchCast,
  redraftCaption,
  removeCastPhoto,
  setCastBox,
  setLoraReference,
} from "./api";
import { boxHint, captionStatusText, type Orientation, PORTRAIT_NOT_TRAINED, portraitPhotoText, syncedCaption, viewControl } from "./castRules";
import { FaceBoxFrame } from "./FaceBoxFrame";
import { useModelsGate } from "./ModelsGate";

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

export function PhotoCard({ photo, trigger, detector, busy, run, loraId = null, isReference = false }: PhotoCardProps) {
  const [caption, setCaption] = useState(photo.caption ?? "");
  // A refresh (a draft arriving, the training poll) never replaces words being typed.
  const dirty = useRef(false);
  useEffect(() => setCaption((local) => syncedCaption(local, photo.caption, dirty.current)), [photo.caption]);
  const orientation: Orientation = photo.orientation ?? (photo.height > photo.width ? "portrait" : "landscape");
  const hint = boxHint(photo.faces.length, photo.box !== null, detector);
  const viewChoice = viewControl(photo.framing, photo.view);
  const gate = useModelsGate(); // W17: drafting again asks for the director's model when it is missing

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
      <FaceBoxFrame
        url={photo.url}
        width={photo.width}
        height={photo.height}
        faces={photo.faces}
        box={photo.box}
        orientation={orientation}
        busy={busy}
        frameHeight={FRAME_H}
        onFace={(i) => void run(() => setCastBox(photo.photo_id, { face: i, framing: "head" }))}
        onBox={(box, bucket) => run(() => setCastBox(photo.photo_id, { box, orientation: bucket }))}
      >
        {photo.portrait && (
          <span className="cast-portrait-badge" data-testid="cast-photo-portrait" title={`Made by LoRA ${photo.portrait.lora_id}`}>
            {portraitPhotoText(photo.portrait)}
          </span>
        )}
      </FaceBoxFrame>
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
              onClick={() =>
                void run(async () => (await gate((download) => redraftCaption(photo.photo_id, download), { declineSends: true })) ?? fetchCast())
              }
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
