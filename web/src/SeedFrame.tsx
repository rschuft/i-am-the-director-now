// The starting image's crop, shown before the scene starts (the Owner's request of 2026-11-24).
// The chosen image with the part the scene keeps (the scene's shape) bright and the rest dimmed: the server proposes
// it around the faces (else centred); the user slides it along the free axis (pointer or arrow keys). A moved window
// is handed to the panel, which sends it with Start scene; the server cuts exactly there.

import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { answerDetection, proposeFrame } from "./api";
import { errorText } from "./errorWords";
import { modelsOfferFrom } from "./downloadRules";
import { DOWNLOAD_DONE_EVENT, useModelsAsk } from "./ModelsGate";
import { boxPercent, frameNote, keyStep, movedBox, toImagePixels, type FrameBox, type FrameProposal } from "./framingRules";

interface Props {
  file: File;
  onFrame: (box: FrameBox | null) => void; // the moved window (null: the proposal stands)
}

interface Drag {
  pointer: number;
  x: number;
  y: number;
  start: FrameBox;
}

export function SeedFrame({ file, onFrame }: Props) {
  const [url, setUrl] = useState<string | null>(null);
  const [proposal, setProposal] = useState<FrameProposal | null>(null);
  const [box, setBox] = useState<FrameBox | null>(null);
  const [moved, setMoved] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const stage = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null);
  const askModels = useModelsAsk();
  const [again, setAgain] = useState(0); // proposed again once the face detector is there (W16b)
  const movedRef = useRef(false);
  movedRef.current = moved;
  useEffect(() => {
    const done = (event: Event) => {
      if ((event as CustomEvent<{ operation?: string }>).detail?.operation === "detection" && !movedRef.current) setAgain((n) => n + 1);
    };
    window.addEventListener(DOWNLOAD_DONE_EVENT, done);
    return () => window.removeEventListener(DOWNLOAD_DONE_EVENT, done);
  }, []);

  useEffect(() => {
    const made = URL.createObjectURL(file);
    setUrl(made);
    return () => URL.revokeObjectURL(made);
  }, [file]);

  useEffect(() => {
    let live = true;
    setProposal(null);
    setBox(null);
    setMoved(false);
    setError(null);
    onFrame(null);
    proposeFrame(file)
      .then((p) => {
        if (!live) return;
        setProposal(p);
        setBox(p.box);
        // Centred because the face detector is missing: the face-detection question (once per launch). Yes: proposed
        // again around the faces after the download; no: the user places it (it is never placed by face).
        if (modelsOfferFrom(p)?.operation === "detection") void askModels(p, (download) => answerDetection(download));
      })
      .catch((err) => {
        if (live) setError(errorText(err));
      });
    return () => {
      live = false;
    };
  }, [file, onFrame, again, askModels]);

  const move = (next: FrameBox) => {
    setBox(next);
    setMoved(true);
    onFrame(next);
  };

  const [imageW, imageH] = proposal?.image ?? [1, 1];
  const axis = proposal?.axis ?? null;

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (!box || axis === null) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { pointer: e.pointerId, x: e.clientX, y: e.clientY, start: box };
  };
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d || d.pointer !== e.pointerId) return;
    const shownW = stage.current?.getBoundingClientRect().width ?? 0;
    const dx = toImagePixels(e.clientX - d.x, imageW, shownW);
    const dy = toImagePixels(e.clientY - d.y, imageW, shownW);
    move(movedBox(d.start, axis, dx, dy, imageW, imageH));
  };
  const onPointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (drag.current?.pointer === e.pointerId) drag.current = null;
  };
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!box || axis === null) return;
    const step = keyStep(box, axis, imageW, imageH);
    const by: Record<string, [number, number]> = { ArrowUp: [0, -step], ArrowDown: [0, step], ArrowLeft: [-step, 0], ArrowRight: [step, 0] };
    const delta = by[e.key];
    if (!delta) return;
    e.preventDefault();
    move(movedBox(box, axis, delta[0], delta[1], imageW, imageH));
  };

  const place = box ? boxPercent(box, imageW, imageH) : null;
  return (
    <div className="seed-frame" data-testid="seed-frame" data-reason={moved ? "user" : (proposal?.reason ?? "")}>
      <div className="seed-frame-stage" ref={stage}>
        {url && <img src={url} alt="The chosen starting image" draggable={false} />}
        {proposal &&
          proposal.faces.map((f, i) => {
            const p = boxPercent(f, imageW, imageH);
            return (
              <span
                key={i}
                className="seed-frame-face"
                data-testid="seed-frame-face"
                style={{ left: `${p.left}%`, top: `${p.top}%`, width: `${p.width}%`, height: `${p.height}%` }}
              />
            );
          })}
        {place && (
          <div
            className={`seed-frame-window axis-${axis ?? "none"}`}
            data-testid="seed-frame-window"
            data-box={box ? `${box.x.toFixed(1)},${box.y.toFixed(1)},${box.w.toFixed(1)},${box.h.toFixed(1)}` : ""}
            role="group"
            tabIndex={axis === null ? -1 : 0}
            aria-label="The part of the image the scene starts from: drag it, or use the arrow keys"
            style={{ left: `${place.left}%`, top: `${place.top}%`, width: `${place.width}%`, height: `${place.height}%` }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onKeyDown={onKeyDown}
          />
        )}
      </div>
      <p className="field-note" data-testid="seed-frame-note">
        {error ? `No crop preview: ${error}` : proposal ? frameNote(proposal, moved) : "Finding the faces…"}
      </p>
    </div>
  );
}
