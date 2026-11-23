// The single page: widescreen player, direction input underneath, small status with the render
// progress, collapsed history, and a Settings window (prompts and the render size; post-S13 D-ui).
// No model screen, no chat, no inference knobs.

import { useCallback, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { ApiError, postScene, postSeed, type DraftReference, type RevisionView, type StateSnapshot } from "./api";
import { useSceneFeed } from "./feed";
import { errorSummary, OPEN_STATUSES, statusFor, type Model, type Status } from "./model";
import { heldMedia, Player, usePlayback, usePlaybackLeases } from "./playback";
import { progressFor, type ProgressView } from "./progress";
import { CastScreen } from "./Cast";
import { DraftActors, DraftReferences, ReferencePanel } from "./References";
import { setProblem, triggerHint } from "./referenceRules";
import { toneDirectHint } from "./toneRules";
import { SettingsDialog } from "./Settings";

const MAX_TEXT = 2000;
const DIRECTING = new Set(["received", "queued", "directing", "directed"]);

export function message(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}

// --- the director switch (per submission; the last choice is remembered in this browser) ------

const DIRECTOR_KEY = "iatdn.director";

function readDirectorOn(): boolean {
  try {
    return window.localStorage.getItem(DIRECTOR_KEY) !== "off";
  } catch {
    return true; // no storage (private window, blocked site data): the default, director on
  }
}

function useDirectorSwitch(): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState<boolean>(readDirectorOn);
  const set = useCallback((value: boolean) => {
    setOn(value);
    try {
      window.localStorage.setItem(DIRECTOR_KEY, value ? "on" : "off");
    } catch {
      // not remembered; the switch still applies to this page
    }
  }, []);
  return [on, set];
}

function DirectorSwitch({ on, onChange, testId }: { on: boolean; onChange: (on: boolean) => void; testId: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      className={`director-switch ${on ? "on" : "off"}`}
      data-testid={testId}
      title={
        on
          ? "Director on: the CPU director turns your words into the LTX prompt"
          : "Director off: your words go to LTX exactly as typed"
      }
      onClick={() => onChange(!on)}
    >
      <span className="switch-track" aria-hidden="true">
        <span className="switch-thumb" />
      </span>
      <span className="switch-label">Director {on ? "on" : "off"}</span>
    </button>
  );
}

export function App() {
  const playback = usePlayback();
  const [model, dispatch] = useSceneFeed(playback.send);
  usePlaybackLeases(heldMedia(playback.state));
  const [seedOpen, setSeedOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [castOpen, setCastOpen] = useState(false);
  const [directorOn, setDirectorOn] = useDirectorSwitch();
  const snapshot = model.snapshot;
  const status = statusFor(model);
  const hasScene = snapshot !== null && (snapshot.epoch_status === "initializing" || snapshot.epoch_status === "ready");
  const showSeed = seedOpen || (snapshot !== null && !hasScene);

  const failedOpening = snapshot?.epoch_status === "failed";
  const previewNote = failedOpening
    ? "The opening could not be rendered. Add an image again."
    : snapshot?.mode === "seeded_opening"
      ? "Initializing: the opening action renders from this exact frame."
      : "Describe what happens first: the scene starts from this image.";

  return (
    <div className="app">
      <StatusBar
        status={status}
        progress={progressFor(snapshot)}
        snapshot={snapshot}
        onSettings={() => setSettingsOpen(true)}
        onCast={() => setCastOpen(true)}
      />
      {castOpen && (
        <CastScreen
          onClose={() => {
            setCastOpen(false);
            dispatch({ type: "resync" });
          }}
        />
      )}
      {settingsOpen && (
        <SettingsDialog
          snapshot={snapshot}
          onClose={() => setSettingsOpen(false)}
          onToneHold={() => dispatch({ type: "resync" })}
        />
      )}
      <main className="main">
        <Player
          state={playback.state}
          send={playback.send}
          onMode={playback.setMode}
          previewLabel="Starting image"
          previewNote={previewNote}
          empty={
            <div className="empty">
              <p>Add a starting image to open the scene.</p>
              <button type="button" className="primary" onClick={() => setSeedOpen(true)}>
                Add image
              </button>
            </div>
          }
        />
        <DirectionBar
          model={model}
          enabled={hasScene}
          seedOpen={showSeed}
          onToggleSeed={() => setSeedOpen((open) => !open)}
          directorOn={directorOn}
          onDirector={setDirectorOn}
          onSubmitted={(revision, epoch, recordStatus, instruction, direct) =>
            dispatch({ type: "submitted", revision, epoch, kind: "continuation", status: recordStatus, instruction, direct })
          }
        />
        {hasScene && snapshot?.references && (
          <ReferencePanel view={snapshot.references} onChanged={() => dispatch({ type: "resync" })} />
        )}
        {showSeed && (
          <SeedPanel
            replacing={hasScene}
            directorOn={directorOn}
            onDirector={setDirectorOn}
            onCancel={hasScene ? () => setSeedOpen(false) : null}
            onStarted={(accepted) => {
              setSeedOpen(false);
              playback.send({ type: "epoch", epoch: accepted.epoch, previewUrl: accepted.preview?.url ?? null });
              dispatch({
                type: "submitted",
                revision: accepted.revision,
                epoch: accepted.epoch,
                kind: accepted.mode ?? "literal_anchor",
                status: accepted.status,
                instruction: accepted.seedPrompt,
                direct: accepted.direct,
              });
            }}
          />
        )}
        <History snapshot={snapshot} />
      </main>
    </div>
  );
}

// --- status ---------------------------------------------------------------------------------

interface StatusBarProps {
  status: Status;
  progress: ProgressView | null;
  snapshot: StateSnapshot | null;
  onSettings: () => void;
  onCast: () => void;
}

function StatusBar({ status, progress, snapshot, onSettings, onCast }: StatusBarProps) {
  return (
    <header className="statusbar">
      <span className="brand">I Am the Director Now</span>
      <span className={`status tone-${status.tone}`} data-testid="status" role="status" aria-live="polite">
        <span className="dot" aria-hidden="true" />
        <span className="status-label">{status.label}</span>
        {status.detail && <span className="status-detail">{status.detail}</span>}
      </span>
      {progress && <RenderProgress view={progress} />}
      <Resolution snapshot={snapshot} />
      <button type="button" className="settings-button" data-testid="cast-open" onClick={onCast}>
        Cast
      </button>
      <button type="button" className="settings-button" data-testid="settings-open" onClick={onSettings}>
        Settings
      </button>
    </header>
  );
}

/** The current scene's render size (read-only; the size for the next scene is chosen in Settings). */
function Resolution({ snapshot }: { snapshot: StateSnapshot | null }) {
  if (!snapshot) return <span className="resolution" />;
  const hasScene = snapshot.epoch_status !== "none" && snapshot.scene_size;
  const size = hasScene && snapshot.scene_size ? snapshot.scene_size : snapshot.preferences;
  return (
    <span
      className="resolution"
      data-testid="resolution"
      title={hasScene ? "This scene's render size (Settings chooses the next scene's)" : "The next scene's render size"}
    >
      {size.width}×{size.height} · {snapshot.preferences.fps} FPS
    </span>
  );
}

function RenderProgress({ view }: { view: ProgressView }) {
  const current = view.steps.find((s) => s.state === "active");
  return (
    <span
      className="progress"
      data-testid="progress"
      data-revision={view.revision}
      data-step={current?.key ?? ""}
      title={`Direction #${view.revision}: ${view.title}`}
    >
      <span className="progress-bar" role="list" aria-label="Render progress">
        {view.steps.map((s) => (
          <span
            key={s.key}
            role="listitem"
            aria-label={`${s.label}: ${s.state}`}
            className={`progress-seg ${s.state} ${s.state === "active" && s.fraction === null ? "indeterminate" : ""}`}
            data-key={s.key}
            data-state={s.state}
          >
            {s.state === "active" && s.fraction !== null && (
              <span className="progress-fill" style={{ width: `${Math.round(s.fraction * 100)}%` }} />
            )}
          </span>
        ))}
      </span>
      <span className="progress-label" data-testid="progress-label">
        {view.title}
      </span>
      {view.waiting > 0 && (
        <span className="progress-queue" data-testid="progress-queue">
          +{view.waiting} waiting
        </span>
      )}
    </span>
  );
}

// --- direction --------------------------------------------------------------------------------

interface DirectionBarProps {
  model: Model;
  enabled: boolean;
  seedOpen: boolean;
  onToggleSeed: () => void;
  directorOn: boolean;
  onDirector: (on: boolean) => void;
  onSubmitted: (revision: number, epoch: number | null, status: string | null, instruction: string, direct: boolean) => void;
}

function DirectionBar({ model, enabled, seedOpen, onToggleSeed, directorOn, onDirector, onSubmitted }: DirectionBarProps) {
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [note, setNote] = useState<{ text: string; error: boolean; revision: number | null } | null>(null);
  const initializing = model.snapshot?.epoch_status === "initializing";
  // An acknowledgement stays only while its direction is still on its way to the screen.
  const noteRecord = note?.revision != null ? model.snapshot?.revisions.find((r) => r.revision === note.revision) : undefined;
  const showNote = note !== null && (note.error || noteRecord === undefined || OPEN_STATUSES.has(noteRecord.status));
  // Post-S13 I6: with the director off nothing is added to the typed text; the bound triggers are shown instead.
  const hint = enabled && !directorOn ? triggerHint(model.snapshot?.references?.slots ?? []) : null;
  // Post-S13 T1: with the director off, the tone hold holds a typed lighting change back (no re-anchor).
  const toneHint = enabled && !directorOn ? toneDirectHint(model.snapshot?.tone_hold) : null;

  const submit = async (event?: FormEvent) => {
    event?.preventDefault();
    const instruction = text.trim();
    if (!instruction || sending || !enabled) return;
    setSending(true);
    setNote(null);
    const direct = !directorOn; // as set at the moment of submitting
    try {
      const accepted = await postScene(instruction, direct);
      setText("");
      onSubmitted(accepted.revision, accepted.epoch, accepted.status, accepted.instruction, direct);
      setNote({
        text: initializing
          ? "Queued: it starts as soon as the opening is ready."
          : "Directing: it joins the scene as soon as it is ready.",
        error: false,
        revision: accepted.revision,
      });
    } catch (err) {
      setNote({ text: message(err), error: true, revision: null });
    } finally {
      setSending(false);
    }
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void submit();
    }
  };

  return (
    <form className="direction" onSubmit={submit}>
      <div className="direction-row">
        <textarea
          className="direction-input"
          data-testid="direction"
          rows={1}
          maxLength={MAX_TEXT}
          value={text}
          disabled={!enabled}
          placeholder={
            !enabled
              ? "Add a starting image first"
              : directorOn
                ? "What happens next? Describe the action…"
                : "Your LTX prompt, sent exactly as typed…"
          }
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          aria-label="Direction"
        />
        <button type="button" className={`secondary ${seedOpen ? "active" : ""}`} onClick={onToggleSeed} aria-expanded={seedOpen}>
          Add image
        </button>
        <DirectorSwitch on={directorOn} onChange={onDirector} testId="director-switch" />
        <button type="submit" className="primary" data-testid="direct-submit" disabled={!enabled || sending || !text.trim()}>
          Direct →
        </button>
      </div>
      {note && showNote && (
        <p className={note.error ? "field-error" : "field-note"} data-testid="direction-note">
          {note.text}
        </p>
      )}
      {hint && (
        <p className="field-note direction-hint" data-testid="trigger-hint">
          {hint}
        </p>
      )}
      {toneHint && (
        <p className="field-note direction-hint" data-testid="tone-hold-hint">
          {toneHint}
        </p>
      )}
      {model.snapshot?.renders_paused && (
        <p className="renders-paused" role="status" data-testid="renders-paused">
          {model.snapshot.renders_paused}
        </p>
      )}
    </form>
  );
}

// --- starting image -----------------------------------------------------------------------------

interface Started {
  revision: number;
  epoch: number;
  mode: string | null;
  status: string | null;
  preview: { url: string } | null;
  seedPrompt: string | null;
  direct: boolean;
}

interface SeedPanelProps {
  replacing: boolean;
  directorOn: boolean;
  onDirector: (on: boolean) => void;
  onCancel: (() => void) | null;
  onStarted: (accepted: Started) => void;
}

function SeedPanel({ replacing, directorOn, onDirector, onCancel, onStarted }: SeedPanelProps) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [prompt, setPrompt] = useState("");
  const [drafts, setDrafts] = useState<DraftReference[]>([]);
  const [cast, setCast] = useState<string[]>([]);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const draftProblem = drafts.length > 0 ? setProblem(drafts) : null;

  const start = async (event: FormEvent) => {
    event.preventDefault();
    if (!file || sending) return;
    if (draftProblem) {
      setError(draftProblem);
      return;
    }
    setSending(true);
    setError(null);
    try {
      const seedPrompt = prompt.trim() ? prompt : null;
      const direct = seedPrompt !== null && !directorOn; // as set at the moment of submitting
      const accepted = await postSeed(file, prompt, direct, drafts, cast);
      setFile(null);
      setPrompt("");
      setDrafts([]);
      setCast([]);
      if (fileInput.current) fileInput.current.value = "";
      onStarted({ ...accepted, seedPrompt, direct });
    } catch (err) {
      setError(message(err));
    } finally {
      setSending(false);
    }
  };

  return (
    <form className="seed" onSubmit={start} data-testid="seed-panel">
      <div className="seed-row">
        <input
          ref={fileInput}
          type="file"
          accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff"
          data-testid="seed-file"
          className="visually-hidden"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
        <button type="button" className="secondary" onClick={() => fileInput.current?.click()}>
          {file ? "Change image" : "Choose image"}
        </button>
        <span className="seed-file">{file ? file.name : "No image chosen"}</span>
      </div>
      <textarea
        className="seed-prompt"
        data-testid="seed-prompt"
        rows={2}
        maxLength={MAX_TEXT}
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder="Optional: describe what happens from this image"
        aria-label="Optional seed prompt"
      />
      <p className="field-note">
        Leave it blank and the image itself opens the scene. With a prompt, the scene opens with that action, starting
        from this exact image: the prompt cannot change the place or the look of the scene.
        {!directorOn && " With the director off, the prompt goes to LTX exactly as typed."}
      </p>
      <DraftReferences drafts={drafts} onChange={setDrafts} />
      <DraftActors chosen={cast} drafts={drafts} onChange={setCast} />
      <div className="seed-actions">
        {replacing && <span className="field-note">Starting a new scene replaces the current one.</span>}
        {onCancel && (
          <button type="button" className="secondary" onClick={onCancel}>
            Cancel
          </button>
        )}
        <DirectorSwitch on={directorOn} onChange={onDirector} testId="seed-director-switch" />
        <button type="submit" className="primary" disabled={!file || sending || draftProblem !== null} data-testid="seed-start">
          {sending ? "Uploading…" : "Start scene"}
        </button>
      </div>
      {error && <p className="field-error">{error}</p>}
    </form>
  );
}

// --- history ----------------------------------------------------------------------------------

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

function pillText(r: RevisionView, snapshot: StateSnapshot): string {
  // A direction sent before the opening is ready waits for it, whatever the director does meanwhile.
  const waiting = snapshot.epoch_status === "initializing" && r.epoch === snapshot.epoch && r.kind === "continuation";
  if (waiting && DIRECTING.has(r.status)) return "queued";
  return STATUS_TEXT[r.status] ?? r.status;
}

function History({ snapshot }: { snapshot: StateSnapshot | null }) {
  const records = snapshot ? [...snapshot.revisions].reverse() : [];
  return (
    <details className="history" data-testid="history">
      <summary>History{records.length > 0 ? ` (${records.length})` : ""}</summary>
      {records.length === 0 ? (
        <p className="field-note">Nothing yet.</p>
      ) : (
        <ol className="history-list">
          {records.map((r) => (
            <li key={r.revision} className={`history-item status-${r.status}`} data-revision={r.revision} data-status={r.status}>
              <div className="history-head">
                <span className="history-kind">{kindText(r)}</span>
                {isDirect(r) && (
                  <span className="pill pill-direct" data-testid="history-direct" title="Sent to LTX exactly as typed">
                    direct
                  </span>
                )}
                <span className="pill">{snapshot ? pillText(r, snapshot) : r.status}</span>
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
          ))}
        </ol>
      )}
    </details>
  );
}
