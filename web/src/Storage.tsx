// Settings > Storage (W7): every kind of file the app writes, with its size, count and what it is for, measured when
// the tab opens (never while scenes play), and the cleanups, each confirmed in a dialog that lists what goes.

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  fetchStorage,
  fetchStoragePlan,
  runStorageClean,
  type StorageCategory,
  type StoragePlan,
  type StorageReport,
} from "./api";
import {
  ACTION_LABELS,
  actionButtons,
  categoryLine,
  keptLines,
  MEASURING_TEXT,
  planSpaceLine,
  reportText,
  totalLine,
} from "./storageRules";
import { bytesText } from "./timelineRules";

function message(err: unknown): string {
  if (err instanceof ApiError || err instanceof Error) return err.message;
  return String(err);
}

export function StoragePanel() {
  const [categories, setCategories] = useState<StorageCategory[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cleaning, setCleaning] = useState<string | null>(null);
  const measure = useCallback(() => {
    setCategories(null);
    setError(null);
    fetchStorage()
      .then((view) => setCategories(view.categories))
      .catch((err: unknown) => setError(message(err)));
  }, []);
  useEffect(measure, [measure]);
  const buttons = categories ? actionButtons(categories) : new Map<string, string>();
  return (
    <section className="settings-section storage" data-testid="settings-storage">
      <h3>Disk space</h3>
      {!categories && !error && (
        <p className="field-note" role="status" data-testid="storage-measuring">
          {MEASURING_TEXT}
        </p>
      )}
      {error && (
        <p className="field-error" data-testid="storage-error">
          {error}
        </p>
      )}
      {categories && (
        <>
          <ul className="storage-list" data-testid="storage-list">
            {categories.map((c) => (
              <li key={c.id} className="storage-row" data-testid={`storage-${c.id}`} data-bytes={c.bytes}>
                <div className="storage-head">
                  <strong>{c.label}</strong>
                  <span className="storage-size" data-testid={`storage-${c.id}-size`}>
                    {categoryLine(c)}
                  </span>
                  {c.action && buttons.get(c.action) === c.id && (
                    <button
                      type="button"
                      className="secondary small"
                      data-testid={`storage-clean-${c.action}`}
                      onClick={() => setCleaning(c.action)}
                    >
                      {ACTION_LABELS[c.action] ?? "Clean up…"}
                    </button>
                  )}
                </div>
                <p className="field-note">
                  {c.purpose}
                  {c.note ? ` ${c.note}` : ""}
                </p>
              </li>
            ))}
          </ul>
          <p className="field-note" data-testid="storage-total">
            {totalLine(categories)}{" "}
            <button type="button" className="link" data-testid="storage-measure" onClick={measure}>
              Measure again
            </button>
          </p>
        </>
      )}
      {cleaning && (
        <CleanDialog
          action={cleaning}
          onClose={(done) => {
            setCleaning(null);
            if (done) measure();
          }}
        />
      )}
    </section>
  );
}

/** One cleanup: what it would remove now and the space freed, then Remove; afterwards what went. */
function CleanDialog({ action, onClose }: { action: string; onClose: (done: boolean) => void }) {
  const [plan, setPlan] = useState<StoragePlan | null>(null);
  const [report, setReport] = useState<StorageReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const cancel = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    let live = true;
    fetchStoragePlan(action)
      .then((p) => live && setPlan(p))
      .catch((err: unknown) => live && setError(message(err)));
    return () => {
      live = false;
    };
  }, [action]);
  useEffect(() => {
    cancel.current?.focus();
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopImmediatePropagation(); // Settings under it stays open
      onClose(report !== null);
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onClose, report]);
  const confirm = async () => {
    setBusy(true);
    setError(null);
    try {
      setReport(await runStorageClean(action));
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };
  const nothing = plan !== null && plan.items.length === 0;
  return (
    <div className="modal-backdrop delete-backdrop" onMouseDown={(e) => e.target === e.currentTarget && !busy && onClose(report !== null)}>
      <div
        className="modal delete-modal"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="clean-title"
        data-testid="clean-dialog"
        data-state={report ? "done" : plan ? "ready" : error ? "error" : "loading"}
      >
        <div className="modal-head">
          <h2 id="clean-title">{report ? "Done" : (plan?.title ?? "Checking…")}</h2>
        </div>
        {!plan && !error && <p className="field-note">Checking what this removes…</p>}
        {plan && !report && (
          <>
            {plan.items.length > 0 && (
              <ul className="delete-lines" data-testid="clean-lines">
                {plan.items.map((item) => (
                  <li key={item.label}>
                    {item.label} · {bytesText(item.bytes)}
                  </li>
                ))}
              </ul>
            )}
            <p className="delete-space" data-testid="clean-space">
              {planSpaceLine(plan)}
            </p>
            {keptLines(plan).map((line) => (
              <p className="field-note" key={line} data-testid="clean-kept">
                {line}
              </p>
            ))}
            {plan.blocked && (
              <p className="field-error" data-testid="clean-blocked">
                {plan.blocked}
              </p>
            )}
          </>
        )}
        {report && (
          <p className="field-note" data-testid="clean-done">
            {reportText(report)}
          </p>
        )}
        {error && (
          <p className="field-error" data-testid="clean-error">
            {error}
          </p>
        )}
        <div className="delete-actions">
          {report ? (
            <button type="button" className="primary small" data-testid="clean-close" onClick={() => onClose(true)}>
              Close
            </button>
          ) : (
            <>
              <button type="button" className="secondary small" data-testid="clean-cancel" ref={cancel} disabled={busy} onClick={() => onClose(false)}>
                Cancel
              </button>
              <button
                type="button"
                className="secondary small danger"
                data-testid="clean-confirm"
                disabled={!plan || nothing || plan.blocked !== null || busy}
                onClick={() => void confirm()}
              >
                {busy ? "Removing…" : "Remove"}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
