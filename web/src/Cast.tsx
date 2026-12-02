// The Cast screen: actors defined once and reused across scenes. The app detects and proposes,
// the user only corrects: a photo with one person gets its box and crop at once; with several the user clicks
// one; with none the user drags a box. Boxes keep the trainer's bucket (768x448 or 448x768); captions are drafted
// by the director in the background and stay editable. Everything is read and written through the local API.

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { answerDetection, answerDirector, type CastView, createActor, fetchCast, setGeneratePhotos } from "./api";
import { modelsOfferFrom } from "./downloadRules";
import { DOWNLOAD_DONE_EVENT, useModelsAsk } from "./ModelsGate";
import { captionProgressText, uncoverBy } from "./castRules";
import { publishCastActors } from "./castStore";
import { ActorEditor, ActorList } from "./CastActor";
import { OrphanLoras } from "./CastLoras";
import { errorText } from "./errorWords";

const POLL_MS = 1500;

function pending(view: CastView | null): boolean {
  if (!view?.available) return false;
  if ((view.captions?.pending ?? 0) > 0) return true;
  if (view.training?.running) return true; // follow the training job
  if (view.training?.download?.running) return true; // follow the download of the models it needs
  return (view.actors ?? []).some((a) => a.photos.some((p) => p.caption_status === "queued" || p.caption_status === "drafting"));
}

interface CastScreenProps {
  onClose: () => void;
  hasScene?: boolean; // a scene is running (where an actor is used next)
  paused: string | null; // why rendering is paused, as the page knows it (the cast is read again only while it changes)
}

export function CastScreen({ onClose, hasScene = false, paused }: CastScreenProps) {
  const [view, setView] = useState<CastView | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const dialog = useRef<HTMLDivElement>(null);
  // An action's error stays in view at the bottom of the (long) dialog, wherever the user works. When it would cover the
  // control they used (the last one focused, or the photo they drew on, which takes no focus), the dialog scrolls by
  // just that; the focus stays where it is.
  const line = useRef<HTMLParagraphElement>(null);
  const used = useRef<Element | null>(null);
  useLayoutEffect(() => {
    if (!error || !line.current || !dialog.current || !used.current?.isConnected) return;
    const [control, over, box] = [used.current, line.current, dialog.current].map((el) => el.getBoundingClientRect());
    dialog.current.scrollTop += uncoverBy(control, over, box.top);
  }, [error]);

  const load = useCallback(async () => {
    try {
      setView(await fetchCast());
    } catch (err) {
      setError(errorText(err));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  // A model download ended (the face detector found the waiting photos' faces; a training started).
  useEffect(() => {
    const done = () => void load();
    window.addEventListener(DOWNLOAD_DONE_EVENT, done);
    return () => window.removeEventListener(DOWNLOAD_DONE_EVENT, done);
  }, [load]);
  const askModels = useModelsAsk();

  // Every view read here reaches the scene pickers (an actor added, deleted, cropped or trained).
  useEffect(() => {
    if (view?.actors) publishCastActors(view.actors);
  }, [view]);

  // Caption drafts run on the server; while any is queued or drafting, re-read the cast.
  const polling = pending(view);
  useEffect(() => {
    if (!polling) return;
    const timer = window.setTimeout(() => void load(), POLL_MS);
    return () => window.clearTimeout(timer);
  }, [polling, view, load]);

  // The dialog takes the focus once, when it opens. The page hands a new ``onClose`` with each render (every read of the
  // state): Escape calls the latest one, and nothing here takes the focus from the field the user types in.
  const close = useRef(onClose);
  close.current = onClose;
  useEffect(() => {
    dialog.current?.focus();
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") close.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const actors = view?.actors ?? [];
  const current = actors.find((a) => a.actor_id === selected) ?? actors[0] ?? null;

  const run = async (change: () => Promise<CastView>): Promise<CastView | null> => {
    if (busy) return null;
    setBusy(true);
    setError(null);
    try {
      const next = await change();
      setView(next);
      // A photo added without the face detector asks once whether to download it (no: boxes drawn by hand).
      if (modelsOfferFrom(next)?.operation === "detection") await askModels(next, (download) => answerDetection(download));
      // W17: its caption needs the director, whose model is not downloaded: asked once (no: no caption is drafted).
      if (modelsOfferFrom(next)?.operation === "director") await askModels(next, (download) => answerDirector(download));
      return next;
    } catch (err) {
      setError(errorText(err));
      return null;
    } finally {
      setBusy(false);
    }
  };

  const progress = view?.captions ? captionProgressText(view.captions) : null;

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal cast-modal" role="dialog" aria-modal="true" aria-labelledby="cast-title" data-testid="cast" tabIndex={-1} ref={dialog}
        onFocusCapture={(e) => {
          if (e.target !== dialog.current) used.current = e.target;
        }}
        onPointerDownCapture={(e) => {
          used.current = (e.target as Element).closest(".cast-frame") ?? used.current;
        }}
      >
        <div className="modal-head">
          <h2 id="cast-title">Cast</h2>
          {progress && (
            <span className="cast-progress" data-testid="cast-progress" role="status">
              <span className="dot" aria-hidden="true" />
              {progress}
            </span>
          )}
          <button type="button" className="secondary small" data-testid="cast-close" onClick={onClose}>
            Close
          </button>
        </div>
        {view && !view.available && <p className="field-note">The cast is not available in this runtime.</p>}
        {view?.available && (
          <>
            <p className="field-note cast-note" data-testid="cast-note">
              {view.note} Each actor is defined once and can be picked into any scene (References → Add actor).
            </p>
            {view.detector && !view.detector.available && (
              <p className="field-note" data-testid="cast-detector-note">
                {view.detector.note}
              </p>
            )}
            {view.captions && !view.captions.available && view.captions.note && (
              <p className="field-note">Captions: {view.captions.note}.</p>
            )}
            {view.generate_photos && (
              <label className="cast-backgrounds field-note" data-testid="cast-generate-photos">
                Actors' photos for Generate{" "}
                <select
                  value={view.generate_photos.mode}
                  data-testid="cast-generate-photos-mode"
                  disabled={busy}
                  title="What Generate sends the image model of each actor: the photo as it is, or the person cut out on plain grey, so the photo's place stays out"
                  onChange={(e) => {
                    const mode = e.currentTarget.value;
                    void run(() => setGeneratePhotos(mode));
                  }}
                >
                  {view.generate_photos.modes.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                      {m.id === view.generate_photos?.default ? " (default)" : ""}
                    </option>
                  ))}
                </select>
                {view.generate_photos.mode !== "original" && !view.generate_photos.available && (
                  <span className="ref-warning" data-testid="cast-generate-photos-note">
                    {" "}
                    {view.generate_photos.note}
                  </span>
                )}
              </label>
            )}
            <div className="cast-layout">
              <ActorList
                actors={actors}
                training={view.training?.running ?? null}
                current={current?.actor_id ?? null}
                busy={busy}
                onSelect={setSelected}
                onCreate={async (name) => {
                  const next = await run(() => createActor(name));
                  const made = next?.actors?.find((a) => a.name.toLowerCase() === name.trim().toLowerCase());
                  if (made) setSelected(made.actor_id);
                  return next !== null;
                }}
              />
              {current ? (
                <ActorEditor
                  key={current.actor_id}
                  actor={current}
                  others={actors.filter((a) => a.actor_id !== current.actor_id)}
                  view={view}
                  busy={busy}
                  run={run}
                  onDeleted={() => setSelected(null)}
                  hasScene={hasScene}
                  paused={paused}
                />
              ) : (
                <p className="field-note cast-empty">Add an actor: a name, then a few photos of them.</p>
              )}
            </div>
            <OrphanLoras loras={view.orphan_loras ?? []} busy={busy} run={run} onRestored={setSelected} />
          </>
        )}
        {error && (
          <p className="field-error cast-error" role="alert" data-testid="cast-error" ref={line}>
            {error}
          </p>
        )}
      </div>
    </div>
  );
}
