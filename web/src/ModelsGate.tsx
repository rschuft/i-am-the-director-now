// Every operation that needs a model that is not on disk asks first (the Owner: "if they say no, no training will
// happen", and the same rule for every other operation). The page asks through one gate: the request is sent; a 409
// with ``models_needed`` shows the one question (ModelsQuestion); Download sends it again with ``download: true`` (the
// server downloads, verifies, then runs it), No sends it with ``download: false`` where a no changes what happens
// (the longest segments, a direction not held, a scene not started) and nothing otherwise. The one download is shown by the
// bar at the top (DownloadBar) with Cancel, and Retry after a failure.

import { createContext, type ReactNode, useCallback, useContext, useEffect, useRef, useState } from "react";
import { errorText } from "./errorWords";
import { ApiError, cancelDownload, fetchDownload, type ModelDownload, retryDownload } from "./api";
import {
  downloadFraction,
  downloadProgressText,
  downloadPurpose,
  finishedOperation,
  type ModelsOfferLike,
  modelsOfferFrom,
} from "./downloadRules";
import { ModelsQuestion } from "./ModelsQuestion";

type Answer = "download" | "decline" | "withdrawn";

export interface GateOptions {
  /** A no is sent to the server (``download: false``): it changes what happens. Otherwise nothing is sent. */
  declineSends?: boolean;
}

export type Gate = <T>(send: (download: boolean | null) => Promise<T>, options?: GateOptions) => Promise<T | null>;

interface GateContext {
  ask: (offer: ModelsOfferLike, until?: AbortSignal) => Promise<Answer>;
  kick: () => void;
}

const Context = createContext<GateContext | null>(null);

/** A finished download (it verified and what waited for it runs): the page reloads what it shows. */
export const DOWNLOAD_DONE_EVENT = "iatdn:model-download-done";

/** The gate: ``send(null)`` first; when the server asks, the question, then ``send(true)`` or (``declineSends``)
 * ``send(false)``; null when the user said no and nothing was sent. Without a provider it sends once (tests). */
export function useModelsGate(): Gate {
  const ctx = useContext(Context);
  return useCallback(
    async <T,>(send: (download: boolean | null) => Promise<T>, options?: GateOptions): Promise<T | null> => {
      let offer: ModelsOfferLike | null;
      try {
        return await send(null);
      } catch (err) {
        offer = err instanceof ApiError ? modelsOfferFrom(err.body) : null;
        if (!offer || !ctx) throw err;
      }
      // W16c: a yes may come back with what to do first (sign in, accept a license): the same question again, with
      // Check again, until the download starts or the user says no.
      for (;;) {
        const answer = await ctx.ask(offer);
        if (answer !== "download") return options?.declineSends ? await send(false) : null;
        try {
          const result = await send(true);
          ctx.kick();
          return result;
        } catch (err) {
          const next = err instanceof ApiError ? modelsOfferFrom(err.body) : null;
          if (!next) throw err;
          offer = next;
        }
      }
    },
    [ctx],
  );
}

/** For an answer that asks without refusing (a picture added without the face detector): show the question and
 * send the answer with ``answer(download)``. ``until``: the question is withdrawn then, and nothing is sent. */
export function useModelsAsk(): (body: unknown, answer: (download: boolean) => Promise<unknown>, until?: AbortSignal) => Promise<void> {
  const ctx = useContext(Context);
  return useCallback(
    async (body: unknown, answer: (download: boolean) => Promise<unknown>, until?: AbortSignal) => {
      let offer = modelsOfferFrom(body);
      if (!offer || !ctx) return;
      for (;;) {
        const choice = await ctx.ask(offer, until);
        if (choice === "withdrawn") return;
        try {
          await answer(choice === "download");
        } catch (err) {
          const next = err instanceof ApiError ? modelsOfferFrom(err.body) : null; // sign in or a license first
          if (!next || choice !== "download") throw err;
          offer = next;
          continue;
        }
        if (choice === "download") ctx.kick();
        return;
      }
    },
    [ctx],
  );
}

export function ModelsGateProvider({ children }: { children: ReactNode }) {
  const [question, setQuestion] = useState<{ offer: ModelsOfferLike; resolve: (a: Answer) => void } | null>(null);
  const [kicks, setKicks] = useState(0);
  const ask = useCallback(
    (offer: ModelsOfferLike, until?: AbortSignal) =>
      new Promise<Answer>((resolve) => {
        if (until?.aborted) {
          resolve("withdrawn");
          return;
        }
        setQuestion((current) => {
          current?.resolve("decline"); // one question at a time: an earlier one unanswered is a no
          return { offer, resolve };
        });
        until?.addEventListener("abort", () => {
          resolve("withdrawn"); // (nothing when it was answered)
          setQuestion((current) => (current?.resolve === resolve ? null : current));
        });
      }),
    [],
  );
  const kick = useCallback(() => setKicks((n) => n + 1), []);
  const answer = (a: Answer) => {
    question?.resolve(a);
    setQuestion(null);
  };
  return (
    <Context.Provider value={{ ask, kick }}>
      {children}
      {question && (
        <div className="models-gate" role="dialog" aria-modal="true" aria-label="Download the models it needs?" data-testid="models-gate">
          <ModelsQuestion offer={question.offer} testid="models-question" onDownload={() => answer("download")} onDecline={() => answer("decline")} />
        </div>
      )}
      <DownloadBar kicks={kicks} />
    </Context.Provider>
  );
}

const FOLLOW_MS = 500;

/** The app's one download: what it is for, the model, the bytes and the percentage, Cancel; after a failure the plain
 * reason with Retry. A training's download is shown in the Cast where the training status appears, too. */
export function DownloadBar({ kicks }: { kicks: number }) {
  const [view, setView] = useState<ModelDownload | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const last = useRef<ModelDownload | null>(null);
  const follow = useCallback(async () => {
    try {
      const next = (await fetchDownload()).download;
      const done = finishedOperation(last.current, next);
      last.current = next;
      setView(next);
      if (done) window.dispatchEvent(new CustomEvent(DOWNLOAD_DONE_EVENT, { detail: { operation: done } }));
      return next;
    } catch {
      return last.current; // the next look tries again
    }
  }, []);
  useEffect(() => {
    void follow(); // at the start, and whenever a request started a download
  }, [follow, kicks]);
  const act = async (call: () => Promise<{ download: ModelDownload | null }>) => {
    setBusy(true);
    setError(null);
    try {
      const next = (await call()).download;
      last.current = next;
      setView(next);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };
  useEffect(() => {
    if (!view?.running) return; // followed while it runs
    const timer = window.setTimeout(() => void follow(), FOLLOW_MS);
    return () => window.clearTimeout(timer);
  });
  if (!view || view.state === "dismissed" || (view.operation === "training" && !view.running && view.state !== "failed")) return null;
  const fill = view.running ? downloadFraction(view) : null;
  const purpose = downloadPurpose(view);
  return (
    <div className="download-bar" role="status" data-testid="download-bar" data-state={view.state} data-operation={view.operation ?? ""}>
      {view.running ? (
        <>
          <span data-testid="download-bar-status">{downloadProgressText(view)}</span>
          {purpose && (
            <span className="field-note" data-testid="download-bar-purpose">
              {purpose}
            </span>
          )}
          {fill !== null && (
            <span className="download-bar-fill" aria-hidden="true">
              <span style={{ width: `${Math.round(fill * 100)}%` }} />
            </span>
          )}
          <button type="button" className="secondary small" data-testid="download-bar-cancel" disabled={busy} onClick={() => void act(cancelDownload)}>
            Cancel
          </button>
        </>
      ) : (
        <>
          <span className={view.state === "failed" ? "field-error" : "field-note"} data-testid="download-bar-message">
            {view.message}
          </span>
          {view.kind === "access" &&
            (view.licenses ?? []).map((l) => (
              <a key={l.repo} className="button secondary small" href={l.url} target="_blank" rel="noopener noreferrer" data-testid="download-bar-license">
                Open license page ({l.repo})
              </a>
            ))}
          {view.state === "failed" && view.kind !== "start" && (
            <button type="button" className="primary small" data-testid="download-bar-retry" disabled={busy} onClick={() => void act(retryDownload)}>
              Retry
            </button>
          )}
          <button type="button" className="secondary small" data-testid="download-bar-dismiss" disabled={busy} onClick={() => void act(cancelDownload)}>
            Dismiss
          </button>
        </>
      )}
      {error && <span className="field-error">{error}</span>}
    </div>
  );
}
