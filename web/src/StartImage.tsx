// (the Owner's requests of 2026-11-24): the starting image made by the image model, before Start scene.
// Fit: the whole photo, its empty sides a blurred copy of it or painted by the image model (outpaint;
// the default on the green-border path, experimental on the earlier one), its own pixels kept exactly;
// Generate: a picture from words and the picked actors. The result is shown; Fill again / Generate again make it with
// a new seed; Start scene uses it. W86 (ruling C4): the server keeps the panel's finished picture as the next new
// scene's starting picture (closing the panel or a restart keeps it; Remove clears it): the panel shows it from there.

import { useCallback, useEffect, useRef, useState } from "react";
import { errorText, withoutTryAgain } from "./errorWords";
import { cancelStartImage, fetchStartImage, postStartImage, putFitMode } from "./api";
import {
  caveatFor,
  fitModeChoices,
  fitModeOf,
  fitModeView,
  inputKey,
  jobLine,
  makeLabel,
  modeChoices,
  nextAttempt,
  shouldPoll,
  shownResult,
  type FitMode,
  type StartMode,
  type StartResultView,
  type StartView,
} from "./startRules";
import { isWaiting, WAITING_PICTURE } from "./downloadRules";
import { useReveal } from "./Failure";
import { greyedOut } from "./PauseLine";
import { DOWNLOAD_DONE_EVENT, useModelsGate } from "./ModelsGate";

const POLL_MS = 400;

/** The server's view of the starting-image jobs, polled while one runs. It is read again when a pause starts or ends, as
 * the job behind it may have been started elsewhere in the page (its progress and Cancel show here too). */
export function useStartView(paused: string | null): [StartView | null, (v: StartView) => void, string | null] {
  const [view, setView] = useState<StartView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => {
    fetchStartImage()
      .then((v) => {
        setView(v);
        setError(null);
      })
      .catch((err) => setError(errorText(err)));
  }, []);
  useEffect(() => load(), [load, paused]);
  useEffect(() => {
    // A download for Generate or Fit ended: its picture is being made now.
    window.addEventListener(DOWNLOAD_DONE_EVENT, load);
    return () => window.removeEventListener(DOWNLOAD_DONE_EVENT, load);
  }, [load]);
  const polling = shouldPoll(view);
  useEffect(() => {
    if (!polling) return;
    const timer = window.setTimeout(load, POLL_MS);
    return () => window.clearTimeout(timer);
  }, [polling, view, load]);
  return [view, setView, error];
}

export function StartModes({ view, mode, onMode }: { view: StartView | null; mode: StartMode; onMode: (m: StartMode) => void }) {
  return (
    <div className="start-modes repeat-toggle" role="radiogroup" aria-label="How the scene begins" data-testid="start-modes">
      {modeChoices(view).map((c) => (
        <button
          key={c.id}
          type="button"
          role="radio"
          aria-checked={mode === c.id}
          className={`repeat-option ${mode === c.id ? "on" : ""}`}
          data-testid={`start-mode-${c.id}`}
          disabled={c.disabled}
          title={c.title}
          onClick={() => onMode(c.id)}
        >
          {c.label}
        </button>
      ))}
    </div>
  );
}

/** How Fit fills the sides, next to the Fit button; the choice is kept as a preference. */
export function FitModes({ view, setView, disabled }: { view: StartView | null; setView: (v: StartView) => void; disabled: boolean }) {
  const [error, setError] = useState<string | null>(null);
  const fitMode = fitModeOf(view);
  const choose = async (m: FitMode) => {
    if (m === fitMode) return;
    try {
      setView(await putFitMode(m));
      setError(null);
    } catch (err) {
      setError(errorText(err));
    }
  };
  return (
    <>
      <div className="start-modes start-fit-modes repeat-toggle" role="radiogroup" aria-label="How Fit fills the sides" data-testid="fit-modes">
        {fitModeChoices(view).map((c) => (
          <button
            key={c.id}
            type="button"
            role="radio"
            aria-checked={fitMode === c.id}
            className={`repeat-option ${fitMode === c.id ? "on" : ""}`}
            data-testid={`fit-mode-${c.id}`}
            disabled={c.disabled || disabled}
            title={c.title}
            onClick={() => void choose(c.id)}
          >
            {c.label}
          </button>
        ))}
      </div>
      {error && (
        <span className="field-error" data-testid="fit-mode-error">
          {error}
        </span>
      )}
    </>
  );
}

interface Props {
  active: boolean; // the panel shows this mode (kept mounted while Fill is shown: the pictures made are kept)
  mode: "fit" | "generate";
  view: StartView | null;
  setView: (v: StartView) => void;
  file: File | null; // Fit's photo
  cast: string[]; // Generate's actors (the Cast row)
  onResult: (result: StartResultView | null) => void;
  purpose?: "start" | "keyframe" | "opening-keyframe"; // W41: a picture for an end keyframe (the scene's size)
  paused: string | null; // why rendering is paused
  kept?: StartResultView | null; // W86 (C4): the kept starting picture (the server keeps the panel's finished picture)
  onRemoveKept?: () => void; // W86: Remove it (the user's clear)
  beat?: string | null; // W86: an end picture for this storyboard beat (the server keeps it in its pictures)
}

export function StartImage({ active, mode, view, setView, file, cast, onResult, purpose = "start", paused, kept = null, onRemoveKept, beat = null }: Props) {
  const [text, setText] = useState("");
  // W86: Generate's words come from the kept picture's record (until the user types other words).
  const keptText = kept?.mode === "generate" ? kept.text : null;
  useEffect(() => {
    if (keptText !== null) setText((now) => (now === "" ? keptText : now));
  }, [keptText]);
  const [error, setError] = useState<{ text: string; downloading: boolean } | null>(null);
  const [madeFor, setMadeFor] = useState<Record<string, string>>({});
  const [tried, setTried] = useState<string | null>(null); // the job before the last try: how it ended is not shown any more
  const gate = useModelsGate();
  const auto = useRef<string | null>(null);
  const makeButton = useRef<HTMLButtonElement>(null);
  const fitMode = fitModeOf(view);
  const key = inputKey(mode, file, text, cast, fitMode);
  const shown = shownResult(view, kept, mode, madeFor, key, file !== null);
  const running = view?.running ?? null;
  // Fit: what its mode uses (blurred sides need no model); Generate: the mode itself.
  const current = mode === "fit" ? fitModeView(view, fitMode) : (view?.modes.find((m) => m.id === mode) ?? null);
  const label = makeLabel(mode, shown, fitMode);
  const caveat = caveatFor(view, mode, cast.length, fitMode);

  useEffect(() => onResult(shown), [shown, onResult]);
  useEffect(() => setError(null), [mode, fitMode, paused]); // it was about another way to make the picture, or a pause
  useEffect(() => {
    const done = () => setError((now) => (now?.downloading ? null : now));
    window.addEventListener(DOWNLOAD_DONE_EVENT, done);
    return () => window.removeEventListener(DOWNLOAD_DONE_EVENT, done);
  }, []);

  const last = view?.last ?? null;
  const lastId = last?.job_id ?? null;
  const make = useCallback(
    async (again: StartResultView | null) => {
      if (!key) return;
      setError(null);
      setTried(lastId);
      try {
        // Generate and Fit's outpaint ask for the models they need first (no: no picture is made).
        const next = await gate((download) =>
          postStartImage(mode, nextAttempt(again), { image: file, text, cast, fitMode }, download, purpose, beat),
        );
        if (next === null) return;
        if (isWaiting(next)) setError({ text: WAITING_PICTURE, downloading: true });
        const job = next.running ?? next.last;
        if (job) setMadeFor((m) => ({ ...m, [job.job_id]: key }));
        setView(next);
      } catch (err) {
        setError({ text: errorText(err), downloading: false });
      }
    },
    [key, mode, file, text, cast, fitMode, setView, gate, purpose, lastId, beat],
  );

  // Why the app would refuse to make it now: its image model needs the GPU a job has (blurred sides need no model, and
  // without its model it only asks to download that first).
  const waits = current?.available && !(mode === "fit" && fitMode === "blurred") ? paused : null;
  const ownPause = useRef<string | null>(null); // the pause of a starting image, as the server names it
  if (view?.paused_note) ownPause.current = view.paused_note;

  // Fit starts by itself for a newly chosen photo or Fit mode (once each); Generate waits for the words. Chosen during a
  // training, it is not started by itself at all (the button starts it); after a starting image, it starts as before.
  useEffect(() => {
    if (!active || mode !== "fit" || !file || !view || running || shown || !current?.available || auto.current === key) return;
    if (waits !== null && waits === ownPause.current) return;
    auto.current = key;
    if (waits === null) void make(null);
  }, [active, mode, file, view, running, shown, current, key, make, waits]);

  const cancel = async () => {
    try {
      setView(await cancelStartImage());
    } catch (err) {
      setError({ text: errorText(err), downloading: false });
    }
  };

  // How a job ended is shown where it was started or followed, until the next try there.
  const followed = useRef(new Set<string>());
  if (running) followed.current.add(running.job_id);
  const mine = last !== null && last.job_id !== tried && (last.job_id in madeFor || followed.current.has(last.job_id));
  const ended = mine && !running && last.mode === mode ? last : null;
  const failed = ended !== null && (ended.state === "failed" || ended.state === "cancelled");
  // A picture that was made says so itself; a failure is said beside an earlier picture too.
  const line = running ? jobLine(running) : ended && (failed || !shown) ? jobLine(ended) : null;
  const status = useReveal<HTMLParagraphElement>(failed ? ended.job_id : null, makeButton);
  const refusal = useReveal<HTMLParagraphElement>(error, makeButton);
  // A mode whose model is not installed can be pressed: the server asks to download it first.
  const canMake = !running && (current?.available || current?.download) && (mode === "fit" ? file !== null : text.trim() !== "");
  return (
    <div className="start-image" data-testid="start-image" data-mode={mode} data-state={running?.state ?? (shown ? "done" : "none")}>
      {mode === "generate" && (
        <textarea
          className="seed-prompt"
          data-testid="start-text"
          rows={2}
          maxLength={view?.max_text_chars ?? 1000}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={
            purpose === "start"
              ? "Describe the starting image: the place, the light, who is there and what they look like"
              : "Describe the end keyframe: the place, the light, who is there, how they look and where they are"
          }
          aria-label={purpose === "start" ? "Describe the starting image" : "Describe the end keyframe"}
        />
      )}
      {mode === "generate" && cast.length > 0 && (
        <p className="field-note" data-testid="start-actors">
          The {cast.length === 1 ? "actor" : `${cast.length} actors`} picked below {cast.length === 1 ? "goes" : "go"} to the image
          model as reference pictures.
        </p>
      )}
      {caveat && (
        <p className="field-note start-caveat" data-testid="start-caveat">
          {caveat}
        </p>
      )}
      {mode === "fit" && !file && !shown && ( // W86: not beside a kept picture (it was made from a photo)
        <p className="field-note" data-testid="start-fit-hint">
          {fitMode === "blurred"
            ? "Choose a photo: all of it is kept, and its sides are a blurred copy of it."
            : "Choose a photo: all of it is kept, and the image model paints the sides."}
        </p>
      )}
      <div className="start-image-actions">
        {label && (
          <button
            ref={makeButton}
            type="button"
            className="secondary"
            data-testid="start-make"
            disabled={!canMake}
            {...greyedOut(waits)}
            onClick={() => void make(shown)}
          >
            {label}
          </button>
        )}
        {running && (
          <button type="button" className="secondary" data-testid="start-cancel" onClick={() => void cancel()}>
            Cancel
          </button>
        )}
        {current?.model && <span className="field-note">{current.model.id}</span>}
      </div>
      {line && (
        <p ref={status} className={failed ? "field-error" : "field-note"} role="status" data-testid="start-status">
          {failed && paused !== null ? withoutTryAgain(line) : line}
        </p>
      )}
      {error && (
        <p ref={refusal} className="field-error" role="alert" data-testid="start-error">
          {error.text}
        </p>
      )}
      {shown && (
        <figure className="start-preview">
          <img src={shown.url} alt="The starting image the scene will begin from" data-testid="start-preview" data-job={shown.job_id} />
          <figcaption className="field-note" data-testid="start-note">
            {shown.mode === "fit"
              ? shown.exact
                ? "The photo has the scene's shape: it is used as it is."
                : shown.fit_mode === "blurred"
                  ? "The whole photo, its own pixels unchanged; the sides are a blurred copy of it."
                  : `The whole photo, its own pixels unchanged; the sides painted by ${shown.model?.id ?? "the image model"} (seed ${shown.seed}).`
              : `Made by ${shown.model?.id ?? "the image model"} from your words (seed ${shown.seed}).`}
          </figcaption>
          {shown.kept && onRemoveKept && (
            <button type="button" className="secondary small" data-testid="start-remove" onClick={onRemoveKept} aria-label="Remove the starting picture">
              Remove
            </button>
          )}
        </figure>
      )}
      {current?.notes.map((n) => (
        <p key={n} className="field-note">
          {n}
        </p>
      ))}
    </div>
  );
}
