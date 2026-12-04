// The timeline: the scene list, the banner over another scene on screen, the scene export and the history (this
// scene, or every scene). Another scene can be watched, played from any segment and exported, and (W83, ADR 0032)
// continued: the banner offers "Continue Scene N", or says why it cannot be.

import { useEffect, useRef, useState, type FormEvent, type RefObject } from "react";
import {
  fetchExport,
  fetchHistory,
  fetchScene,
  fetchScenes,
  postExport,
  postRedo,
  putTake,
  retryDirection,
  type ExportView,
  type HistoryRevision,
  type RevisionView,
  type SceneDetail,
  type SceneSummary,
  type SlotView,
  type StateSnapshot,
} from "./api";
import { errorText } from "./errorWords";
import { canRetry, interruptedNote, revisionError } from "./crashRules";
import { DeleteButton } from "./Delete";
import { directorNow, useDirectorOn } from "./directorSwitch";
import { around, focusLost, handOff, takeHandOff, testId, useFocusAfter } from "./focusAfter";
import { entryDeleteAction } from "./deleteRules";
import { historyKeyframeText } from "./keyframeRules";
import { historyModelIds, historyModelLine } from "./sceneModelRules";
import { historyReferencesText } from "./referenceRules";
import { lengthText, partLabel } from "./partRules";
import { isWaiting, WAITING_DIRECTION } from "./downloadRules";
import { useModelsGate } from "./ModelsGate";
import { greyedOut, usePauseRefusal } from "./PauseLine";
import { activeSlotOf, bodyNote, redoBlocked, redoKind, switchNote, takeLabel, takeLocked, takeOf } from "./takeRules";
import { continueBlocked, continueLabel, watchingText } from "./continueRules";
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
      .catch((err: unknown) => live && setError(errorText(err)));
    return () => {
      live = false;
    };
  }, [open, refreshKey]);

  // W59: the Delete dialog gives the focus back when it closes, as the History's does (W54): to the scene's own Delete
  // button when nothing was deleted; after a delete, once the scene has left the list, to the nearest scene's (those
  // below it first), else the list's heading. Meanwhile it waits on the panel.
  const { container, hold } = useFocusAfter<HTMLDetailsElement>();
  const deleteClosed = (epoch: number, deleted: boolean) => {
    const own = testId(`scene-delete-${epoch}`);
    if (!deleted) {
      hold([own], true);
      return;
    }
    const epochs = (scenes ?? []).map((scene) => scene.epoch);
    const near = around(epochs, epochs.indexOf(epoch)).map((e) => testId(`scene-delete-${e}`));
    hold([...near, ":scope > summary"], true, () => !container.current?.querySelector(own));
  };

  return (
    <details
      ref={container}
      tabIndex={-1}
      className="scenes"
      data-testid="scenes"
      open={open}
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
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
                    {scene.current && <span className="pill pill-current">current</span>}
                    <span className="muted scene-started">{startedText(scene.started_at)}</span>
                  </div>
                  <p className="scene-title">{sceneTitle(scene)}</p>
                  <p className="field-note" data-testid="scene-line">
                    {sceneLine(scene)}
                  </p>
                  {continueBlocked(scene) && (
                    <p className="field-note" data-testid="scene-continue-why">
                      {continueBlocked(scene)}
                    </p>
                  )}
                </div>
                <div className="scene-actions">
                  <button
                    type="button"
                    className={shown ? "secondary small active" : "secondary small"}
                    data-testid={`scene-open-${scene.epoch}`}
                    disabled={shown}
                    onClick={() => onOpen(scene.epoch)}
                  >
                    {shown ? "Showing" : scene.current ? "Back to it" : "Watch"}
                  </button>
                  <DeleteButton
                    target={{ kind: "scene", epoch: scene.epoch }}
                    label="Delete…"
                    title={`Delete Scene ${scene.epoch}: its segments, history and files`}
                    className="secondary small danger"
                    testId={`scene-delete-${scene.epoch}`}
                    onClosed={(deleted) => deleteClosed(scene.epoch, deleted)}
                  />
                </div>
              </li>
            );
          })}
        </ol>
      )}
    </details>
  );
}

// --- another scene on screen: watched, or continued (W83) ---------------------------------------------------

interface ViewingBannerProps {
  boxRef?: RefObject<HTMLDivElement | null>; // the page brings the banner into view when another scene opens
  detail: SceneDetail;
  current: number | null; // the scene being directed (null: none)
  busy: boolean; // a continue is on its way
  error: string | null; // why the last continue was refused (its words)
  onBack: () => void;
  onContinue: () => void;
}

export function ViewingBanner({ boxRef, detail, current, busy, error, onBack, onContinue }: ViewingBannerProps) {
  const scene = detail.scene;
  const missing = missingText(detail.missing, detail.segments.length, "player");
  const blocked = continueBlocked(scene);
  return (
    <div ref={boxRef} className="viewing-banner" role="status" data-testid="other-scene" data-epoch={scene.epoch}>
      <div>
        <strong>Watching Scene {scene.epoch}</strong>
        <span className="muted"> · started {startedText(scene.started_at)} · {sceneLine(scene)}</span>
        <p className="field-note" data-testid="other-scene-note">
          {blocked ?? watchingText(current)}
        </p>
        {missing && (
          <p className="field-note" data-testid="view-missing">
            {missing}
          </p>
        )}
        {error && (
          <p className="field-error" data-testid="continue-refused">
            {error}
          </p>
        )}
      </div>
      <div className="viewing-actions">
        {blocked === null && (
          <button type="button" className="primary small" data-testid="continue-scene" disabled={busy} onClick={onContinue}>
            {busy ? "Continuing…" : continueLabel(scene.epoch)}
          </button>
        )}
        {current !== null && current > 0 && (
          <button type="button" className="secondary small" data-testid="view-current" onClick={onBack}>
            Back to Scene {current}
          </button>
        )}
      </div>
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
          .catch((err: unknown) => setError(errorText(err)));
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
      setError(errorText(err));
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
        title="One MP4 of the scene, joined exactly as the player plays it (a temporary file)"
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
  removed: "removed by you", // taken out of the queue before it rendered
  failed: "failed",
};

// Why the queue let a waiting direction go (it never rendered).
const CLEARED_TEXT: Record<string, string> = {
  stop: "Stop",
  new_scene: "a new scene started",
  delete: "the scene was deleted",
  opening_failed: "the opening failed",
  other_scene: "you went on with another scene",
};

/** The history's note on what the queue did with a direction (null: nothing). */
export function queueNote(r: RevisionView): string | null {
  const q = r.queue;
  if (!q) return null;
  if (q.cleared && q.interrupted) return null; // #42: a cut-off direction's note says it (crashRules.interruptedNote)
  if (q.cleared) return `Cleared from the queue (${CLEARED_TEXT[q.cleared] ?? q.cleared}) before it was made.`;
  if (q.retry_of) return `A retry of #${q.retry_of}.`;
  if (q.rerun_of) return `Made again by itself after #${q.rerun_of} was cut off.`;
  if (q.held && q.retried_by) return `It held the queue until you retried it (#${q.retried_by}).`;
  if (q.held && q.removed) return "It held the queue until you removed it; the directions after it then went on.";
  if (q.held) return "It holds the queue: the directions after it wait until it is retried or removed.";
  if (q.retried_by) return `Retried as #${q.retried_by}.`;
  if (q.removed) return "Removed from the queue by you before it was made.";
  return null;
}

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
  if (r.status === "superseded" && r.queue?.cleared) return "cleared";
  return STATUS_TEXT[r.status] ?? r.status;
}

// --- takes of a segment: the Redo control and the take list -----------------------------------------

/** A segment's redo: its words, the director switch, Make a new take. The History's own control, and (W47s) a made
 * storyboard beat's. */
export function RedoForm({
  slot,
  snapshot,
  instruction,
  onDone,
  onCancel,
}: {
  slot: SlotView;
  snapshot: StateSnapshot | null;
  instruction: string;
  onDone: () => void;
  onCancel: () => void;
}) {
  const [text, setText] = useState(instruction);
  // It starts as the page's switch is when the form opens (W59: or, not known yet, as it becomes known).
  const shared = useDirectorOn();
  const [own, setOwn] = useState<boolean | null>(directorNow);
  const directorOn = own ?? shared;
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const gate = useModelsGate();
  const paused = snapshot?.renders_paused ?? null; // the app takes no redo: the words stay
  usePauseRefusal(error, paused, () => setError(null));

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!text.trim() || sending || directorOn === null || paused !== null) return;
    setSending(true);
    setError(null);
    try {
      const done = await gate(
        (download) => postRedo(slot.slot, text.trim(), !directorOn, download),
        { declineSends: true }, // no: the longest segments for this scene
      );
      if (done === null) return;
      if (isWaiting(done)) {
        setError(WAITING_DIRECTION);
        return;
      }
      onDone();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSending(false);
    }
  };

  return (
    <form className="redo-form" data-testid="redo-form" data-mode={slot.latest ? "latest" : "body"} onSubmit={submit}>
      <textarea
        className="redo-text"
        data-testid="redo-text"
        rows={2}
        maxLength={2000}
        value={text}
        onChange={(e) => setText(e.target.value)}
        aria-label={`Direction for the new take of segment ${slot.position}`}
      />
      {slot.latest ? (
        <p className="field-note" data-testid="redo-note">
          A new take of the latest segment, from the same start. It replaces what plays from there.
          {(snapshot?.queue?.count ?? 0) > 0 &&
            ` It is made before the ${snapshot?.queue?.count === 1 ? "waiting direction" : `${snapshot?.queue?.count} waiting directions`}, which then continue from the new take.`}
        </p>
      ) : (
        <p className="field-note" data-testid="redo-note">
          {snapshot?.redo?.body_experimental && <span className="pill pill-experimental">experimental</span>}{" "}
          {bodyNote(snapshot?.redo).replace(/^Experimental\. /, "")}
        </p>
      )}
      {!slot.latest && (
        <p className="field-note" data-testid="redo-no-cascade">
          The segments after it are not rendered again: they stay as they are.
        </p>
      )}
      <div className="redo-actions">
        {directorOn !== null && (
          <button
            type="button"
            role="switch"
            aria-checked={directorOn}
            className={`director-switch ${directorOn ? "on" : "off"}`}
            data-testid="redo-director"
            onClick={() => setOwn(!directorOn)}
          >
            <span className="switch-track" aria-hidden="true">
              <span className="switch-thumb" />
            </span>
            <span className="switch-label">Director {directorOn ? "on" : "off"}</span>
          </button>
        )}

        <button type="button" className="secondary small" onClick={onCancel}>
          Cancel
        </button>
        <button
          type="submit"
          className="primary small"
          data-testid="redo-submit"
          disabled={sending || !text.trim() || directorOn === null}
          {...greyedOut(paused)}
        >
          {sending ? "Sending…" : "Make a new take"}
        </button>
      </div>
      {error && (
        <p className="field-error" data-testid="redo-error">
          {error}
        </p>
      )}
    </form>
  );
}

const REDO_OPEN = testId("redo-open");
const HISTORY_DELETE = testId("history-delete");

function SegmentTakes({
  slot,
  r,
  snapshot,
  live,
  onChanged,
}: {
  slot: SlotView;
  r: HistoryRevision;
  snapshot: StateSnapshot | null;
  live: boolean;
  onChanged: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [switching, setSwitching] = useState(false);
  const blocked = live ? redoBlocked(snapshot, slot) : null;
  // W53: the switched-to take's "Use this take" goes away: the take that played until now offers the way back (the takes
  // are shown under the take that plays, so this list mounts again there and takes the focus over); a redo form closed
  // hands the focus back to its Redo button once another redo can start.
  const { container, hold } = useFocusAfter<HTMLDivElement>();
  const key = `takes:${slot.slot}`;
  useEffect(() => {
    const selectors = takeHandOff(key);
    if (selectors && focusLost()) hold(selectors, true);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const use = async (revision: number) => {
    const playing = slot.takes.find((t) => t.active)?.revision;
    const back = [...(playing === undefined ? [] : [`[data-revision="${playing}"] ${testId("take-use")}`]), REDO_OPEN];
    hold(back);
    handOff(key, back);
    setSwitching(true);
    setError(null);
    try {
      await putTake(slot.slot, revision);
      onChanged();
    } catch (err) {
      takeHandOff(key);
      setError(errorText(err));
    } finally {
      setSwitching(false);
    }
  };

  return (
    <div ref={container} tabIndex={-1} className="segment-takes" data-testid="segment-takes" data-slot={slot.slot} data-latest={slot.latest}>
      {slot.takes.length > 1 && (
        <ol className="take-list" data-testid="take-list" aria-label={`Takes of segment ${slot.position}`}>
          {slot.takes.map((t) => (
            <li key={t.revision} className={`take ${t.active ? "active" : ""}`} data-testid="take" data-revision={t.revision}
                data-active={t.active}>
              <span className="take-label" title={t.instruction ?? undefined}>
                {takeLabel(t)} <span className="history-rev">#{t.revision}</span>
              </span>
              {!t.active && (
                <DeleteButton
                  target={{ kind: "entry", revision: t.revision }}
                  label="Delete"
                  title="Delete this take (it does not play)"
                  testId="take-delete"
                />
              )}
              {t.active ? (
                <span className="pill pill-current">playing</span>
              ) : live && t.switchable ? (
                <button
                  type="button"
                  className="link"
                  data-testid="take-use"
                  disabled={switching || takeLocked(snapshot, slot)}
                  onClick={() => void use(t.revision)}
                >
                  Use this take
                </button>
              ) : (
                live && <span className="muted">{switchNote(t, slot)}</span>
              )}
            </li>
          ))}
        </ol>
      )}
      {live && !open && (
        <button
          type="button"
          className="secondary small"
          data-testid="redo-open"
          disabled={blocked !== null}
          title={blocked ?? (slot.latest ? "Make a new take of the latest segment" : "Remake the middle of this segment")}
          onClick={() => setOpen(true)}
        >
          Redo segment {slot.position}
        </button>
      )}
      {live && blocked && !snapshot?.renders_paused && <span className="muted redo-blocked" data-testid="redo-blocked">{blocked}</span>}
      {live && open && (
        <RedoForm
          slot={slot}
          snapshot={snapshot}
          instruction={r.instruction ?? ""}
          onCancel={() => {
            hold([REDO_OPEN]);
            setOpen(false);
          }}
          onDone={() => {
            hold([REDO_OPEN]);
            handOff(key, [REDO_OPEN]); // a new latest take moves the list under it when it is made
            setOpen(false);
            onChanged();
          }}
        />
      )}
      {error && (
        <p className="field-error" data-testid="take-error">
          {error}
        </p>
      )}
    </div>
  );
}

function HistoryItem({
  r,
  snapshot,
  onPlayFrom,
  slots,
  live = false,
  onChanged = () => undefined,
  onDeleteClosed,
}: {
  r: HistoryRevision;
  snapshot: StateSnapshot | null;
  onPlayFrom: ((r: HistoryRevision) => void) | null;
  slots?: SlotView[];
  live?: boolean;
  onChanged?: () => void;
  onDeleteClosed?: (revision: number, deleted: boolean) => void;
}) {
  const slot = activeSlotOf(r, slots);
  const take = takeOf(r, slots);
  const inactive = r.active_take === false || (take !== null && !take.active);
  const remove = entryDeleteAction(r, slots);
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<string | null>(null);
  const paused = live ? (snapshot?.renders_paused ?? null) : null; // the app takes no Retry
  usePauseRefusal(retryError, paused, () => setRetryError(null));
  const retry = async () => {
    setRetrying(true);
    setRetryError(null);
    try {
      await retryDirection(r.revision);
      onChanged();
    } catch (err) {
      setRetryError(errorText(err));
    } finally {
      setRetrying(false);
    }
  };
  return (
    <li className={`history-item status-${r.status}`} data-revision={r.revision} data-status={r.status} data-epoch={r.epoch}
        data-take={take?.take ?? ""} data-playing={take ? String(take.active) : ""}>
      <div className="history-head">
        <span className="history-kind">{redoKind(r) ?? kindText(r)}</span>
        {take && (slot?.takes.length ?? 2) > 1 && (
          <span className={`pill ${take.active ? "pill-current" : "pill-muted"}`} data-testid="history-take">
            take {take.take}
            {take.active ? " · playing" : " · not playing"}
          </span>
        )}
        {isDirect(r) && (
          <span className="pill pill-direct" data-testid="history-direct" title="Sent to LTX exactly as typed">
            direct
          </span>
        )}
        <span className="pill">{pillText(r, snapshot)}</span>
        {r.keyframe && (
          <span className="history-keyframe" data-testid="history-keyframe" title={historyKeyframeText(r.keyframe) ?? undefined}>
            {r.keyframe.url ? (
              <img src={r.keyframe.url} alt="The end keyframe" data-testid="history-keyframe-thumb" />
            ) : (
              <span className="pill">end picture</span>
            )}
          </span>
        )}
        {r.segment && onPlayFrom && !inactive && (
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
          <span className="muted" data-testid="history-missing" title="Its video file is no longer in the media folder">
            video missing
          </span>
        )}
        <span className="history-rev">#{r.revision}</span>
        {remove && (
          <DeleteButton
            target={remove.target}
            label={remove.label}
            title={remove.title}
            testId="history-delete"
            onClosed={onDeleteClosed && ((deleted) => onDeleteClosed(r.revision, deleted))}
          />
        )}
      </div>
      {(partLabel(r) || lengthText(r.length)) && (
        <p className="field-note" data-testid="history-part">
          {partLabel(r) && <span title={r.part?.text ? `“${r.part.text}”` : undefined}>{partLabel(r)} of a direction</span>}
          {partLabel(r) && lengthText(r.length) && " · "}
          {lengthText(r.length) && (
            <span title={r.length?.reason ?? undefined}>
              {lengthText(r.length)}
              {r.length?.source === "duration-head" && typeof r.length.predicted_s === "number"
                ? ` (predicted ${r.length.predicted_s.toFixed(1)} s)`
                : ""}
            </span>
          )}
        </p>
      )}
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
      {historyModelLine(r) && (
        <p className="field-note" data-testid="history-model">
          {historyModelLine(r)}
        </p>
      )}
      {historyModelIds(r) && (
        <details className="history-error-details" data-testid="history-model-details">
          <summary>Model ids</summary>
          <pre>{historyModelIds(r)}</pre>
        </details>
      )}
      {r.size && r.kind !== "continuation" && (
        <p className="field-note" data-testid="history-size">
          Scene size {r.size.width}×{r.size.height}
        </p>
      )}
      {r.references?.source === "user" && (r.references.change === "user_supplied" || r.kind !== "continuation") && (
        <p className="field-note" data-testid="history-references">
          {historyReferencesText(r.references.slots, r.references.change === "user_supplied")}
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
      {queueNote(r) && (
        <p className="field-note" data-testid="history-queue">
          {queueNote(r)}
        </p>
      )}
      {/* A render a crash or a stop cut off is said in plain words (it ran again); a real failure
          shows its plain reason and Retry; the raw error (ids, exit codes) only under Details. */}
      {interruptedNote(r) ? (
        <p className="field-note" data-testid="history-interrupted">
          {interruptedNote(r)}
        </p>
      ) : (
        r.error && (
          <p className="field-error" data-testid="history-error">
            {revisionError(r, live, paused !== null)}
          </p>
        )
      )}
      {r.error && (
        <details className="history-error-details" data-testid="history-error-details">
          <summary>Details</summary>
          <pre>{r.error}</pre>
        </details>
      )}
      {live && canRetry(r, snapshot) && (
        <button
          type="button"
          className="secondary small"
          data-testid="history-retry"
          disabled={retrying}
          title="Make this direction again: the same words, first in line"
          {...greyedOut(paused)}
          onClick={() => void retry()}
        >
          Retry
        </button>
      )}
      {retryError && (
        <p className="field-error" data-testid="history-retry-error">
          {retryError}
        </p>
      )}
      {slot && <SegmentTakes slot={slot} r={r} snapshot={snapshot} live={live} onChanged={onChanged} />}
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
  onChanged?: () => void; // a redo was submitted or a take switched (re-read the state)
  refreshKey?: number; // bumped after a delete (re-read the stored history)
}

export function HistoryPanel({
  snapshot,
  shownEpoch,
  viewing,
  onPlayFrom,
  onOpenScene,
  onChanged = () => undefined,
  refreshKey = 0,
}: HistoryPanelProps) {
  const [open, setOpen] = useState(false);
  const [scope, setScope] = useState<Scope>("scene");
  const [stored, setStored] = useState<HistoryRevision[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const current = snapshot?.epoch ?? 0;
  const live = snapshot?.revisions ?? [];
  // Re-read the stored history when the live scene's records change (a status, a new direction).
  const liveKey = live.map((r) => `${r.revision}:${r.status}`).join(",");
  const request = useRef(0);
  // The current scene's segments can be redone and their takes switched; another scene's takes are listed only
  // (continuing it, W83, makes them the current scene's).
  const liveScene = viewing === null && shownEpoch !== null && shownEpoch === current;
  const slots = liveScene ? snapshot?.takes : viewing?.scene.epoch === shownEpoch ? viewing?.takes : undefined;
  // A switch or a published redo changes the take lists: re-read the stored history too.
  const takesKey = (snapshot?.takes ?? []).map((s) => `${s.slot}:${s.active}:${s.takes.length}`).join(",");

  useEffect(() => {
    if (!open) return undefined;
    if (scope === "scene" && (shownEpoch === null || shownEpoch <= 0)) {
      ++request.current; // a load still on its way (a scene just deleted) is no longer wanted
      setStored([]);
      setError(null);
      return undefined;
    }
    if (scope === "scene" && viewing !== null && viewing.scene.epoch === shownEpoch) {
      ++request.current;
      setStored(viewing.revisions); // a scene on screen that is not directed does not change (a delete reloads it)
      setError(null);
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
      .catch((err: unknown) => mine === request.current && setError(errorText(err)));
    return undefined;
  }, [open, scope, shownEpoch, viewing, liveKey, takesKey, refreshKey]);

  const sceneRecords =
    shownEpoch === null ? [] : shownEpoch === current ? mergeRevisions(stored ?? [], live, current) : (stored ?? []);
  const allRecords = stored === null ? [] : [...stored.filter((r) => r.epoch !== current), ...mergeRevisions(stored.filter((r) => r.epoch === current), live, current)];
  const count = scope === "scene" ? sceneRecords.length : allRecords.length;
  const play = (r: HistoryRevision) => r.bundle_id && onPlayFrom(r.epoch, r.bundle_id);
  // W54: the Delete dialog gives the focus back when it closes: to the entry's Delete button when nothing was deleted;
  // after a delete, once the entry has left the list, to the nearest entry still listed (the older ones below it first),
  // else the History's heading. Meanwhile it waits on the panel.
  const { container, hold } = useFocusAfter<HTMLDetailsElement>();
  const deleteClosed = (revision: number, deleted: boolean) => {
    const box = container.current;
    if (!box) return;
    const own = `[data-revision="${revision}"] ${HISTORY_DELETE}`;
    if (!deleted) {
      hold([own], true);
      return;
    }
    const items = [...box.querySelectorAll<HTMLElement>("li.history-item")];
    const at = items.findIndex((li) => li.dataset.revision === String(revision));
    const near = around(items, at).map((li) => `[data-revision="${li.dataset.revision}"] ${HISTORY_DELETE}`);
    hold([...near, ":scope > summary"], true, () => box.querySelector(own) === null);
  };

  return (
    <details
      ref={container}
      tabIndex={-1}
      className="history"
      data-testid="history"
      data-scope={scope}
      open={open}
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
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
              <HistoryItem
                key={r.revision}
                r={r}
                snapshot={snapshot}
                onPlayFrom={play}
                slots={slots}
                live={liveScene}
                onChanged={onChanged}
                onDeleteClosed={deleteClosed}
              />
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
                {group.current && <span className="pill pill-current">current</span>}
                {group.epoch !== shownEpoch && (
                  <button type="button" className="link" onClick={() => onOpenScene(group.epoch)}>
                    {group.current ? "Back to it" : "Watch"}
                  </button>
                )}
              </h3>
              <ol className="history-list">
                {group.revisions.map((r) => (
                  <HistoryItem key={r.revision} r={r} snapshot={snapshot} onPlayFrom={play} onDeleteClosed={deleteClosed} />
                ))}
              </ol>
            </section>
          ))
        ))}
    </details>
  );
}
