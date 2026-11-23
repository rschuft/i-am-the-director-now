// The timeline (post-S13 D7): the scene list, the view-only banner of an earlier scene, the scene export
// and the history (this scene, or every scene). Earlier scenes can be watched, played from any segment and
// exported; continuing one is not offered.

import { useEffect, useRef, useState } from "react";
import {
  fetchExport,
  fetchHistory,
  fetchScene,
  fetchScenes,
  postExport,
  type ExportView,
  type HistoryRevision,
  type RevisionView,
  type SceneDetail,
  type SceneSummary,
  type StateSnapshot,
} from "./api";
import { holdNote, holdPill } from "./holdRules";
import { errorSummary } from "./model";
import {
  exportActive,
  exportText,
  groupByScene,
  mergeRevisions,
  missingText,
  sceneLine,
  sceneTitle,
  startedText,
} from "./timelineRules";

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

// --- the scene list ---------------------------------------------------------------------------------

interface ScenesPanelProps {
  shownEpoch: number | null; // the scene in the player
  refreshKey: string; // changes when the live scene changed (a segment published, a new scene)
  onOpen: (epoch: number) => void;
}

export function ScenesPanel({ shownEpoch, refreshKey, onOpen }: ScenesPanelProps) {
  const [open, setOpen] = useState(false);
  const [scenes, setScenes] = useState<SceneSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return undefined;
    let live = true;
    fetchScenes()
      .then((view) => {
        if (!live) return;
        setScenes(view.scenes);
        setError(null);
      })
      .catch((err: unknown) => live && setError(message(err)));
    return () => {
      live = false;
    };
  }, [open, refreshKey]);

  return (
    <details className="scenes" data-testid="scenes" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Scenes{scenes ? ` (${scenes.length})` : ""}</summary>
      {error && <p className="field-error">{error}</p>}
      {scenes !== null && scenes.length === 0 && <p className="field-note">No scenes yet.</p>}
      {scenes !== null && scenes.length > 0 && (
        <ol className="scene-list">
          {scenes.map((scene) => {
            const shown = scene.epoch === shownEpoch;
            return (
              <li
                key={scene.epoch}
                className={`scene-item ${shown ? "shown" : ""}`}
                data-testid="scene-item"
                data-epoch={scene.epoch}
                data-current={scene.current}
              >
                <div className="scene-thumb" aria-hidden="true">
                  {scene.preview ? <img src={scene.preview.url} alt="" draggable={false} /> : <span>{scene.epoch}</span>}
                </div>
                <div className="scene-text">
                  <div className="scene-head">
                    <strong>Scene {scene.epoch}</strong>
                    {scene.current ? (
                      <span className="pill pill-current">current</span>
                    ) : (
                      <span className="pill" title="Earlier scenes can be watched and exported, not continued">
                        view only
                      </span>
                    )}
                    <span className="muted scene-started">{startedText(scene.started_at)}</span>
                  </div>
                  <p className="scene-title">{sceneTitle(scene)}</p>
                  <p className="field-note" data-testid="scene-line">
                    {sceneLine(scene)}
                  </p>
                </div>
                <button
                  type="button"
                  className={shown ? "secondary small active" : "secondary small"}
                  data-testid={`scene-open-${scene.epoch}`}
                  disabled={shown}
                  onClick={() => onOpen(scene.epoch)}
                >
                  {shown ? "Showing" : scene.current ? "Back to it" : "Watch"}
                </button>
              </li>
            );
          })}
        </ol>
      )}
    </details>
  );
}

// --- an earlier scene, view-only ---------------------------------------------------------------------

export function ViewingBanner({ detail, onBack }: { detail: SceneDetail; onBack: () => void }) {
  const scene = detail.scene;
  const missing = missingText(detail.missing, detail.segments.length, "player");
  return (
    <div className="viewing-banner" role="status" data-testid="view-only" data-epoch={scene.epoch}>
      <div>
        <strong>Watching Scene {scene.epoch}</strong> <span className="pill">view only</span>
        <span className="muted"> · started {startedText(scene.started_at)} · {sceneLine(scene)}</span>
        <p className="field-note">
          This is an earlier scene: you can watch it, play it from any segment and export it. Continuing it is not
          available; new directions go to the current scene.
        </p>
        {missing && (
          <p className="field-note" data-testid="view-missing">
            {missing}
          </p>
        )}
      </div>
      <button type="button" className="primary small" data-testid="view-current" onClick={onBack}>
        Back to the current scene
      </button>
    </div>
  );
}

// --- the scene export -------------------------------------------------------------------------------

const POLL_RUNNING_MS = 400;
const POLL_DONE_MS = 1000;

export function ExportControl({ epoch, segments }: { epoch: number | null; segments: number }) {
  const [view, setView] = useState<ExportView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const id = view?.id ?? null;
  const state = view?.state ?? null;

  // Follow the export while it runs, and while its file waits for the download (then it is removed).
  useEffect(() => {
    if (id === null || (state !== "running" && state !== "done")) return undefined;
    const timer = window.setTimeout(
      () => {
        fetchExport(id)
          .then(setView)
          .catch((err: unknown) => setError(message(err)));
      },
      state === "running" ? POLL_RUNNING_MS : POLL_DONE_MS,
    );
    return () => window.clearTimeout(timer);
  }, [id, state, view]);

  const start = async () => {
    if (epoch === null) return;
    setStarting(true);
    setError(null);
    try {
      setView(await postExport(epoch));
    } catch (err) {
      setError(message(err));
    } finally {
      setStarting(false);
    }
  };

  const running = state === "running";
  const missing = view ? missingText(view.missing, view.segments) : null;
  return (
    <div className="export" data-testid="export" data-state={state ?? ""}>
      <button
        type="button"
        className="secondary small"
        data-testid="export-start"
        disabled={epoch === null || segments === 0 || running || starting}
        onClick={() => void start()}
        title="One MP4 of this scene's segments, joined exactly as the player joins them (a temporary file)"
      >
        {running ? "Exporting…" : "Export scene"}
      </button>
      {(view || error) && (
        <div className={`export-report ${state === "failed" || error ? "error" : ""}`} data-testid="export-report">
          {view && (
            <p className={state === "failed" ? "field-error" : "field-note"} data-testid="export-text">
              {running && <span className="spinner" aria-hidden="true" />}
              {exportText(view)}
            </p>
          )}
          {view && missing && (
            <p className="field-note export-missing" data-testid="export-missing">
              {missing}
            </p>
          )}
          {view?.state === "done" && view.url && (
            <a className="primary small" href={view.url} download={view.file_name} data-testid="export-download">
              Download {view.file_name}
            </a>
          )}
          {error && <p className="field-error">{error}</p>}
          {view && !exportActive(view) && (
            <button type="button" className="link" onClick={() => setView(null)}>
              Dismiss
            </button>
          )}
        </div>
      )}
    </div>
  );
}

// --- history: this scene, or every scene ---------------------------------------------------------------

const DIRECTING = new Set(["received", "queued", "directing", "directed"]);

const STATUS_TEXT: Record<string, string> = {
  received: "received",
  queued: "queued",
  directing: "directing",
  directed: "directed",
  rendering: "rendering",
  packaged: "finishing",
  validated: "finishing",
  published: "published",
  superseded: "superseded",
  failed: "failed",
};

function kindText(r: RevisionView): string {
  if (r.kind === "literal_anchor") return "Starting image";
  if (r.kind === "seeded_opening") return "Starting image + opening";
  return "Direction";
}

function isDirect(r: RevisionView): boolean {
  return r.direct === true || r.direction_mode === "direct";
}

function pillText(r: RevisionView, snapshot: StateSnapshot | null): string {
  // A direction sent before the opening is ready waits for it, whatever the director does meanwhile.
  const waiting =
    snapshot !== null && snapshot.epoch_status === "initializing" && r.epoch === snapshot.epoch && r.kind === "continuation";
  if (waiting && DIRECTING.has(r.status)) return "queued";
  return STATUS_TEXT[r.status] ?? r.status;
}

function HistoryItem({
  r,
  snapshot,
  onPlayFrom,
}: {
  r: HistoryRevision;
  snapshot: StateSnapshot | null;
  onPlayFrom: ((r: HistoryRevision) => void) | null;
}) {
  return (
    <li className={`history-item status-${r.status}`} data-revision={r.revision} data-status={r.status} data-epoch={r.epoch}>
      <div className="history-head">
        <span className="history-kind">{kindText(r)}</span>
        {isDirect(r) && (
          <span className="pill pill-direct" data-testid="history-direct" title="Sent to LTX exactly as typed">
            direct
          </span>
        )}
        <span className="pill">{pillText(r, snapshot)}</span>
        {holdPill(r.hold) && (
          <span
            className={`pill ${holdPill(r.hold)?.held ? "pill-held" : "pill-unheld"}`}
            data-testid="history-hold"
            title={holdNote(r.hold) ?? undefined}
          >
            {holdPill(r.hold)?.text}
          </span>
        )}
        {r.segment && onPlayFrom && (
          <button
            type="button"
            className="link history-play"
            data-testid="history-play-from"
            onClick={(event) => {
              event.currentTarget.blur();
              onPlayFrom(r);
            }}
          >
            Play from here
          </button>
        )}
        {r.segment_missing && (
          <span className="muted" data-testid="history-missing" title="Removed to keep the media folder under its size cap">
            video removed
          </span>
        )}
        <span className="history-rev">#{r.revision}</span>
      </div>
      {r.instruction !== null ? (
        <p className="history-instruction">“{r.instruction}”</p>
      ) : (
        r.kind === "literal_anchor" && <p className="history-instruction muted">The image itself opens the scene.</p>
      )}
      {r.resolved_prompt && !isDirect(r) && (
        <p className="history-prompt">
          <span className="muted">Rendered as:</span> {r.resolved_prompt}
        </p>
      )}
      {isDirect(r) && <p className="field-note">Director off: sent to LTX exactly as typed.</p>}
      {holdNote(r.hold) && (
        <p className="field-note" data-testid="history-hold-note">
          {holdNote(r.hold)}
        </p>
      )}
      {r.size && r.kind !== "continuation" && (
        <p className="field-note" data-testid="history-size">
          Scene size {r.size.width}×{r.size.height}
        </p>
      )}
      {r.references?.source === "user" && (r.references.change === "user_supplied" || r.kind !== "continuation") && (
        <p className="field-note" data-testid="history-references">
          {r.references.change === "user_supplied" ? "References changed: " : "References: "}
          {r.references.slots.map((s) => s.label).join(" · ")}
        </p>
      )}
      {r.references?.unavailable?.map((u) => (
        <p className="field-note" key={u.ref_id}>
          Left out: {u.label} ({u.status === "missing" ? "image missing" : "image changed"})
        </p>
      ))}
      {r.direction_mode === "literal_fallback" && (
        <p className="field-note">The director was unavailable; your words were rendered literally.</p>
      )}
      {r.error && (
        <p className="field-error" title={r.error}>
          {errorSummary(r.error)}
        </p>
      )}
    </li>
  );
}

type Scope = "scene" | "all";

interface HistoryPanelProps {
  snapshot: StateSnapshot | null;
  shownEpoch: number | null; // the scene in the player (the current one, or an earlier one being watched)
  viewing: SceneDetail | null;
  onPlayFrom: (epoch: number, bundleId: string) => void;
  onOpenScene: (epoch: number) => void;
}

export function HistoryPanel({ snapshot, shownEpoch, viewing, onPlayFrom, onOpenScene }: HistoryPanelProps) {
  const [open, setOpen] = useState(false);
  const [scope, setScope] = useState<Scope>("scene");
  const [stored, setStored] = useState<HistoryRevision[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const current = snapshot?.epoch ?? 0;
  const live = snapshot?.revisions ?? [];
  // Re-read the stored history when the live scene's records change (a status, a new direction).
  const liveKey = live.map((r) => `${r.revision}:${r.status}`).join(",");
  const request = useRef(0);

  useEffect(() => {
    if (!open) return undefined;
    if (scope === "scene" && (shownEpoch === null || shownEpoch <= 0)) {
      setStored([]);
      return undefined;
    }
    if (scope === "scene" && viewing !== null && viewing.scene.epoch === shownEpoch) {
      setStored(viewing.revisions); // an earlier scene does not change
      return undefined;
    }
    const mine = ++request.current;
    const load = scope === "all" ? fetchHistory().then((v) => v.revisions) : fetchScene(shownEpoch as number).then((v) => v.revisions);
    load
      .then((revisions) => {
        if (mine !== request.current) return;
        setStored(revisions);
        setError(null);
      })
      .catch((err: unknown) => mine === request.current && setError(message(err)));
    return undefined;
  }, [open, scope, shownEpoch, viewing, liveKey]);

  const sceneRecords =
    shownEpoch === null ? [] : shownEpoch === current ? mergeRevisions(stored ?? [], live, current) : (stored ?? []);
  const allRecords = stored === null ? [] : [...stored.filter((r) => r.epoch !== current), ...mergeRevisions(stored.filter((r) => r.epoch === current), live, current)];
  const count = scope === "scene" ? sceneRecords.length : allRecords.length;
  const play = (r: HistoryRevision) => r.bundle_id && onPlayFrom(r.epoch, r.bundle_id);

  return (
    <details className="history" data-testid="history" data-scope={scope} open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>History{open && count > 0 ? ` (${count})` : ""}</summary>
      <div className="history-scope repeat-toggle" role="radiogroup" aria-label="Show the history of">
        {(["scene", "all"] as const).map((s) => (
          <button
            key={s}
            type="button"
            role="radio"
            aria-checked={scope === s}
            className={`repeat-option ${scope === s ? "on" : ""}`}
            data-testid={`history-scope-${s}`}
            onClick={() => setScope(s)}
          >
            {s === "scene" ? (shownEpoch ? `Scene ${shownEpoch}` : "This scene") : "All scenes"}
          </button>
        ))}
      </div>
      {error && <p className="field-error">{error}</p>}
      {scope === "scene" &&
        (sceneRecords.length === 0 ? (
          <p className="field-note">Nothing yet.</p>
        ) : (
          <ol className="history-list">
            {[...sceneRecords].reverse().map((r) => (
              <HistoryItem key={r.revision} r={r} snapshot={snapshot} onPlayFrom={play} />
            ))}
          </ol>
        ))}
      {scope === "all" &&
        (stored === null ? null : allRecords.length === 0 ? (
          <p className="field-note">Nothing yet.</p>
        ) : (
          groupByScene(allRecords, current).map((group) => (
            <section className="history-group" key={group.epoch} data-testid="history-group" data-epoch={group.epoch}>
              <h3 className="history-group-head">
                Scene {group.epoch}
                {group.current ? <span className="pill pill-current">current</span> : <span className="pill">view only</span>}
                {group.epoch !== shownEpoch && (
                  <button type="button" className="link" onClick={() => onOpenScene(group.epoch)}>
                    {group.current ? "Back to it" : "Watch"}
                  </button>
                )}
              </h3>
              <ol className="history-list">
                {group.revisions.map((r) => (
                  <HistoryItem key={r.revision} r={r} snapshot={snapshot} onPlayFrom={play} />
                ))}
              </ol>
            </section>
          ))
        ))}
    </details>
  );
}
