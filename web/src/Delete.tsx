// Deleting scenes, segments and history: one confirmation dialog for every delete. It asks the server
// what would go (counts, disk space, what is in use now), deletes only after "Delete" is pressed, and shows what went.

import { createContext, useContext, useEffect, useRef, useState } from "react";
import { ApiError, deleteTarget, fetchDeletePreview, type DeletePreview, type DeleteReport, type DeleteTarget } from "./api";
import { deleteDoneText, deleteLines, deleteNotes, deleteTitle, spaceLine } from "./deleteRules";

function message(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}

interface DeleteDialogProps {
  target: DeleteTarget;
  onClose: (deleted: boolean) => void; // W54: whether something was deleted (where the focus goes next)
  onDeleted: (report: DeleteReport) => void;
}

export function DeleteDialog({ target, onClose, onDeleted }: DeleteDialogProps) {
  const [preview, setPreview] = useState<DeletePreview | null>(null);
  const [report, setReport] = useState<DeleteReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const dialog = useRef<HTMLDivElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);
  const close = useRef<HTMLButtonElement>(null);
  const deleted = useRef(false); // read by the Escape key's listener

  useEffect(() => {
    let live = true;
    fetchDeletePreview(target)
      .then((view) => live && setPreview(view))
      .catch((err: unknown) => live && setError(message(err)));
    return () => {
      live = false;
    };
  }, [target]);

  useEffect(() => {
    (cancel.current ?? dialog.current)?.focus(); // the safe choice has the focus
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopImmediatePropagation(); // a dialog under this one (Settings) stays open
      onClose(deleted.current);
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onClose]);

  // W59: "Delete" is greyed out while it runs and gone after it; meanwhile the dialog itself holds the focus (it fell
  // to the page), which then goes to Close, or back to Cancel when nothing was deleted.
  useEffect(() => {
    if (!deleting && document.activeElement === dialog.current) (report ? close : cancel).current?.focus();
  }, [deleting, report]);

  const confirm = async () => {
    dialog.current?.focus();
    setDeleting(true);
    setError(null);
    try {
      const done = await deleteTarget(target);
      deleted.current = true;
      setReport(done);
      onDeleted(done);
    } catch (err) {
      setError(message(err));
    } finally {
      setDeleting(false);
    }
  };

  const blocked = preview?.blocked ?? null;
  return (
    <div className="modal-backdrop delete-backdrop" onMouseDown={(e) => e.target === e.currentTarget && !deleting && onClose(report !== null)}>
      <div
        className="modal delete-modal"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="delete-title"
        aria-describedby="delete-what"
        data-testid="delete-dialog"
        data-kind={preview?.kind ?? target.kind}
        data-state={report ? "done" : preview ? "ready" : error ? "error" : "loading"}
        tabIndex={-1}
        ref={dialog}
      >
        <div className="modal-head">
          <h2 id="delete-title">{report ? "Deleted" : deleteTitle(target, preview)}</h2>
        </div>
        <div id="delete-what">
          {!preview && !error && <p className="field-note">Checking what this deletes…</p>}
          {preview && !report && (
            <>
              <ul className="delete-lines" data-testid="delete-lines">
                {deleteLines(preview).map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
              <p className="delete-space" data-testid="delete-space">
                {spaceLine(preview)}
              </p>
              {deleteNotes(preview).map((note) => (
                <p className="field-note" key={note}>
                  {note}
                </p>
              ))}
              {blocked && (
                <p className="field-error" data-testid="delete-blocked">
                  {blocked}
                </p>
              )}
            </>
          )}
          {report && (
            <p className="field-note" data-testid="delete-done">
              {deleteDoneText(report)}
            </p>
          )}
          {error && (
            <p className="field-error" data-testid="delete-error">
              {error}
            </p>
          )}
        </div>
        <div className="delete-actions">
          {report ? (
            <button type="button" className="primary small" data-testid="delete-close" ref={close} onClick={() => onClose(true)}>
              Close
            </button>
          ) : (
            <>
              <button type="button" className="secondary small" data-testid="delete-cancel" ref={cancel} disabled={deleting} onClick={() => onClose(false)}>
                Cancel
              </button>
              <button
                type="button"
                className="secondary small danger"
                data-testid="delete-confirm"
                disabled={!preview || blocked !== null || deleting}
                onClick={() => void confirm()}
              >
                {deleting ? "Deleting…" : preview?.kind === "all" ? "Delete all scenes" : "Delete"}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

/** What the dialog deletes and who is told when it closes (W54: the History puts the focus back). */
export interface DeleteAsk {
  target: DeleteTarget;
  onClosed?: (deleted: boolean) => void;
}

/** Opens the page's one confirmation dialog (App.tsx hosts it, so it outlives the entry it deletes). */
export const DeleteContext = createContext<(ask: DeleteAsk) => void>(() => undefined);

interface DeleteButtonProps {
  target: DeleteTarget;
  label: string;
  title?: string;
  testId: string;
  className?: string;
  disabled?: boolean;
  onClosed?: (deleted: boolean) => void; // W54: told when the dialog closes, whether it deleted
}

/** A delete link or button: it opens the confirmation dialog for ``target``. */
export function DeleteButton({ target, label, title, testId, className = "link danger-link", disabled, onClosed }: DeleteButtonProps) {
  const ask = useContext(DeleteContext);
  return (
    <button type="button" className={className} data-testid={testId} title={title} disabled={disabled} onClick={() => ask({ target, onClosed })}>
      {label}
    </button>
  );
}
