// W83 (ADR 0032): the confirmation before another scene is continued. It appears only when something stops or is
// gone (the server's notes, one sentence each); Cancel and Escape change nothing, and Cancel has the focus.

import { useEffect, useRef } from "react";
import type { ContinueView } from "./apiTimeline";
import { continueLabel } from "./continueRules";

interface ContinueDialogProps {
  view: ContinueView;
  busy: boolean; // the continue was sent and has not answered yet
  error: string | null; // the server refused it (its words)
  onConfirm: () => void;
  onCancel: () => void;
}

export function ContinueDialog({ view, busy, error, onConfirm, onCancel }: ContinueDialogProps) {
  const dialog = useRef<HTMLDivElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    (cancel.current ?? dialog.current)?.focus(); // the safe choice has the focus
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopImmediatePropagation();
      onCancel();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onCancel]);

  return (
    <div className="modal-backdrop delete-backdrop" onMouseDown={(e) => e.target === e.currentTarget && !busy && onCancel()}>
      <div
        className="modal delete-modal continue-modal"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="continue-title"
        aria-describedby="continue-what"
        data-testid="continue-dialog"
        data-epoch={view.epoch}
        tabIndex={-1}
        ref={dialog}
      >
        <div className="modal-head">
          <h2 id="continue-title">{continueLabel(view.epoch)}?</h2>
        </div>
        <div id="continue-what">
          <ul className="delete-lines" data-testid="continue-lines">
            {view.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
          {error && (
            <p className="field-error" data-testid="continue-error">
              {error}
            </p>
          )}
        </div>
        <div className="delete-actions">
          <button type="button" className="secondary small" data-testid="continue-cancel" ref={cancel} disabled={busy} onClick={onCancel}>
            Cancel
          </button>
          <button type="button" className="primary small" data-testid="continue-confirm" disabled={busy} onClick={onConfirm}>
            {busy ? "Continuing…" : continueLabel(view.epoch)}
          </button>
        </div>
      </div>
    </div>
  );
}
