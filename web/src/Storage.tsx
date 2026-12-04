// Settings > Storage (W7): every kind of file the app writes, with its size, count and what it is for, measured when
// the tab opens (never while scenes play), and the cleanups, each confirmed in a dialog that lists what goes.
// Since the Owner's request of 2026-11-28 ("Storage might need sub tabs."): a sub-tab per kind of file (storageRules.ts),
// each with its size, what it holds and its clean-ups, including Delete all actors, Delete history and Delete logs.
// W85 (ADR 0011): the scenes are kept until the user deletes them; the line under the heading says the drive's free
// space and where new segments stop (the server's words), red when they are refused now; #44: Storage then opens on the
// sub-tab where scenes are deleted (the server's ``room_tab``).

import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import {
  fetchStorage,
  fetchStoragePlan,
  runStorageClean,
  type StorageCategory,
  type StorageDisk,
  type StoragePlan,
  type StorageReport,
  type StorageTab,
} from "./api";
import { errorText } from "./errorWords";
import {
  ACTION_LABELS,
  activeStorageTab,
  categoryLine,
  deletes,
  keptLines,
  MEASURING_TEXT,
  nextStorageTab,
  openingStorageTab,
  planSpaceLine,
  rememberedStorageTab,
  rememberStorageTab,
  reportText,
  tabCategories,
  tabSize,
  totalLine,
} from "./storageRules";
import { bytesText } from "./timelineRules";

function browserStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

interface StoragePanelProps {
  tab?: string | null; // a deep link's sub-tab ("#settings/storage/<tab>")
  onCleaned?: (report: StorageReport) => void; // a clean-up ran (the page follows a deleted history or cast)
}

export function StoragePanel({ tab: linked = null, onCleaned }: StoragePanelProps) {
  const [categories, setCategories] = useState<StorageCategory[] | null>(null);
  const [tabs, setTabs] = useState<StorageTab[]>([]);
  const [disk, setDisk] = useState<StorageDisk | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cleaning, setCleaning] = useState<string | null>(null);
  // The sub-tab the user chose in this window (a link's, a click's); until then the one it opened on, decided by the
  // first measurement and kept while the window is open (#44: the scenes' while the drive is short, else the
  // remembered one), so a clean-up that makes room does not move it.
  const [wanted, setWanted] = useState<string | null>(linked);
  const [opening, setOpening] = useState<string | null>(null);
  const opened = useRef(false);
  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const measure = useCallback(() => {
    setCategories(null);
    setError(null);
    fetchStorage()
      .then((view) => {
        setTabs(view.tabs);
        setDisk(view.disk ?? null);
        setCategories(view.categories);
        if (!opened.current) {
          opened.current = true;
          setOpening(openingStorageTab(rememberedStorageTab(browserStorage()), view.disk ?? null));
        }
      })
      .catch((err: unknown) => setError(errorText(err)));
  }, []);
  useEffect(measure, [measure]);
  useEffect(() => {
    if (linked) setWanted(linked); // a link followed while the window is open
  }, [linked]);
  const ids = tabs.map((t) => t.id);
  const active = activeStorageTab(ids, wanted ?? opening);
  useEffect(() => {
    if (active && active === wanted) rememberStorageTab(browserStorage(), active); // the user's choice only
  }, [active, wanted]);
  const onTabKey = (event: KeyboardEvent<HTMLDivElement>) => {
    const next = nextStorageTab(ids, active, event.key);
    if (!next) return;
    event.preventDefault();
    event.stopPropagation(); // the Settings tabs above keep their own keys
    setWanted(next);
    tabRefs.current[next]?.focus();
  };
  const shown = tabs.find((t) => t.id === active) ?? null;
  return (
    <section className="settings-section storage" data-testid="settings-storage">
      <h3>Disk space</h3>
      {disk && (
        <p className={disk.low ? "field-error" : "field-note"} data-testid="storage-disk" data-low={disk.low}>
          {disk.text}
        </p>
      )}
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
          <div className="models-tabs storage-tabs" role="tablist" aria-label="Kinds of files" data-testid="storage-tabs" onKeyDown={onTabKey}>
            {tabs.map((t) => {
              const on = t.id === active;
              return (
                <button
                  key={t.id}
                  ref={(el) => {
                    tabRefs.current[t.id] = el;
                  }}
                  type="button"
                  role="tab"
                  id={`storage-tab-${t.id}`}
                  aria-selected={on}
                  aria-controls={`storage-panel-${t.id}`}
                  tabIndex={on ? 0 : -1}
                  className={`models-tab ${on ? "on" : ""}`}
                  data-testid={`storage-tab-${t.id}`}
                  title={t.holds}
                  onClick={() => setWanted(t.id)}
                >
                  {t.label}
                  <span className="storage-tab-size">{tabSize(t)}</span>
                </button>
              );
            })}
          </div>
          {shown && (
            <div
              className="storage-panel"
              role="tabpanel"
              id={`storage-panel-${shown.id}`}
              aria-labelledby={`storage-tab-${shown.id}`}
              data-testid="storage-panel"
              data-tab={shown.id}
            >
              <p className="field-note" data-testid="storage-holds">
                {shown.holds} <span className="storage-size">{bytesText(shown.bytes)} in all.</span>
              </p>
              <ul className="storage-list" data-testid="storage-list">
                {tabCategories(categories, shown.id).map((c) => (
                  <li key={c.id} className="storage-row" data-testid={`storage-${c.id}`} data-bytes={c.bytes}>
                    <div className="storage-head">
                      <strong>{c.label}</strong>
                      <span className="storage-size" data-testid={`storage-${c.id}-size`}>
                        {categoryLine(c)}
                      </span>
                    </div>
                    <p className="field-note">
                      {c.purpose}
                      {c.note ? ` ${c.note}` : ""}
                    </p>
                  </li>
                ))}
              </ul>
              {shown.actions.length > 0 && (
                <div className="storage-actions" data-testid="storage-actions">
                  {shown.actions.map((a) => (
                    <button
                      key={a.id}
                      type="button"
                      className={`secondary small${deletes(a.id) ? " danger" : ""}`}
                      data-testid={`storage-clean-${a.id}`}
                      title={`${a.title} (shows what goes first; nothing is removed until you confirm)`}
                      onClick={() => setCleaning(a.id)}
                    >
                      {ACTION_LABELS[a.id] ?? `${a.title}…`}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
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
          onDone={(report) => onCleaned?.(report)}
          onClose={(done) => {
            setCleaning(null);
            if (done) measure();
          }}
        />
      )}
    </section>
  );
}

/** One cleanup: what it would remove now and the space freed, then the confirming button; afterwards what went. */
function CleanDialog({
  action,
  onClose,
  onDone,
}: {
  action: string;
  onClose: (done: boolean) => void;
  onDone: (report: StorageReport) => void;
}) {
  const [plan, setPlan] = useState<StoragePlan | null>(null);
  const [report, setReport] = useState<StorageReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const cancel = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    let live = true;
    fetchStoragePlan(action)
      .then((p) => live && setPlan(p))
      .catch((err: unknown) => live && setError(errorText(err)));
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
      const done = await runStorageClean(action);
      setReport(done);
      onDone(done);
    } catch (err) {
      setError(errorText(err));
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
        data-action={action}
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
                {busy ? "Removing…" : (plan?.confirm ?? "Remove")}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
