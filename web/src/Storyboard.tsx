// The storyboard panel (post-S13 W42): a row of beat cards (thumbnail, words, state) for the next new scene or the
// current scene, with Add beat, Edit, Duplicate, Delete, Move earlier/later, Render all and Render from here. A beat is
// a keyframe direction made ahead of time: its words and an optional end keyframe (the W41 slot). Render all sends the
// beats into the direction queue in order; Stop and Retry stay the queue's own controls.

import { useCallback, useEffect, useRef, useState } from "react";
import type { KeyframesView, KeyframeView, SceneToBe } from "./apiKeyframes";
import {
  addBeat,
  type BeatView,
  clearStoryboard,
  deleteBeat,
  duplicateBeat,
  fetchStoryboard,
  moveBeat,
  patchBeat,
  putStoryboardStart,
  renderStoryboard,
  type StoryboardScope,
  type StoryboardView,
  type Suggestion,
  suggestMovement,
} from "./apiStoryboard";
import { isWaiting } from "./downloadRules";
import type { FrameSourceLike } from "./keyframeRules";
import { KeyframeSlot } from "./KeyframeSlot";
import { useModelsGate } from "./ModelsGate";
import { beatActions, beatCount, keyframeLine, renderAllBlocked, renderAllLabel, STATE_WORDS, STORYBOARD_TITLE } from "./storyboardRules";
import { Tip } from "./Tip";

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export interface StoryboardPanelProps {
  scope: StoryboardScope;
  refreshKey: string; // the scene's revisions and queue: the cards read again when they change
  keyframes: KeyframesView | null | undefined;
  directorOn: boolean;
  segments: FrameSourceLike[];
  onClose: () => void;
  // The new scene's storyboard: the seed panel's starting picture (to use it here) and its Render all (the scene
  // starts with the seed panel's references and cast).
  seedPicture?: SceneToBe | null;
  onRenderNew?: () => Promise<void>;
  onSent?: () => void; // the current scene's beats went into the queue
}

export function StoryboardPanel({ scope, refreshKey, keyframes, directorOn, segments, onClose, seedPicture = null, onRenderNew, onSent }: StoryboardPanelProps) {
  const [view, setView] = useState<StoryboardView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<{ id: string; fresh: boolean } | null>(null);
  const [busy, setBusy] = useState(false);
  const gate = useModelsGate();
  const reload = useCallback(async () => {
    try {
      setView(await fetchStoryboard(scope));
    } catch (err) {
      setError(message(err));
    }
  }, [scope]);
  useEffect(() => {
    void reload();
  }, [reload, refreshKey]);
  const run = async (call: () => Promise<StoryboardView | null | void>) => {
    setBusy(true);
    setError(null);
    try {
      const next = await call();
      if (next) setView(next);
    } catch (err) {
      setError(message(err));
      void reload();
    } finally {
      setBusy(false);
    }
  };
  const add = () =>
    run(async () => {
      const next = await addBeat(scope, "", null);
      setEditing({ id: next.beats[next.beats.length - 1].id, fresh: true });
      return next;
    });
  const renderAll = () =>
    run(async () => {
      if (scope === "new") {
        await onRenderNew?.();
        return null;
      }
      const next = await gate((download) => renderStoryboard(null, !directorOn, download), { declineSends: true });
      if (next === null || isWaiting(next)) return null;
      onSent?.();
      return next;
    });
  const renderFrom = (beat: BeatView) =>
    run(async () => {
      const next = await gate((download) => renderStoryboard(beat.id, !directorOn, download), { declineSends: true });
      if (next === null || isWaiting(next)) return null;
      onSent?.();
      return next;
    });
  if (!view) {
    return (
      <section className="storyboard" data-testid="storyboard" data-scope={scope}>
        <p className="field-note">{error ?? "Loading the storyboard…"}</p>
      </section>
    );
  }
  const full = view.beats.length >= view.max_beats;
  const blocked = renderAllBlocked(view);
  const editBeat = editing ? view.beats.find((b) => b.id === editing.id) ?? null : null;
  return (
    <section className="storyboard" data-testid="storyboard" data-scope={scope}>
      <div className="storyboard-head">
        <h3>{scope === "new" ? `${STORYBOARD_TITLE} for the new scene` : STORYBOARD_TITLE}</h3>
        <span className="field-note" data-testid="storyboard-count">
          {beatCount(view)}
        </span>
        <button type="button" className="link" onClick={onClose} data-testid="storyboard-close">
          Close
        </button>
      </div>
      <Tip id="storyboard-keyframes-first" />
      <ol className="beat-cards" data-testid="beat-cards">
        {scope === "new" && <StartCard view={view} seedPicture={seedPicture} busy={busy} onUse={(p) => run(() => putStoryboardStart(p))} />}
        {view.beats.map((beat, i) => {
          const can = beatActions(view.beats, i, scope, full);
          return (
            <li key={beat.id} className={`beat-card beat-${beat.state}`} data-testid="beat-card" data-beat={beat.id} data-state={beat.state} data-index={beat.index}>
              {beat.keyframe ? (
                <img className="beat-thumb" src={beat.keyframe.url} alt={`Beat ${beat.index}'s keyframe`} />
              ) : (
                <div className="beat-thumb beat-thumb-empty" aria-hidden="true">
                  No keyframe
                </div>
              )}
              <div className="beat-head">
                <strong>
                  Beat {beat.index}
                  {beat.opening ? " · opening" : ""}
                </strong>
                <span className={`beat-state state-${beat.state}`} data-testid="beat-state">
                  {STATE_WORDS[beat.state]}
                </span>
              </div>
              <p className="beat-text" data-testid="beat-text">
                {beat.text.trim() || <em>No words yet</em>}
              </p>
              <p className="field-note beat-line">{keyframeLine(beat)}</p>
              {beat.note && (
                <p className={beat.state === "failed" ? "field-error" : "field-note"} data-testid="beat-note">
                  {beat.note}
                </p>
              )}
              <div className="beat-actions">
                <button type="button" className="secondary small" disabled={busy || !can.edit} onClick={() => setEditing({ id: beat.id, fresh: false })} data-testid="beat-edit">
                  Edit
                </button>
                <button type="button" className="secondary small" disabled={busy || !can.duplicate} onClick={() => run(() => duplicateBeat(scope, beat.id))} data-testid="beat-duplicate">
                  Duplicate
                </button>
                <button
                  type="button"
                  className="secondary small"
                  disabled={busy || !can.remove}
                  onClick={() => run(() => deleteBeat(scope, beat.id))}
                  data-testid="beat-delete"
                  title={beat.state === "queued" ? "Also takes it out of the queue" : undefined}
                >
                  Delete
                </button>
                <button type="button" className="secondary small" disabled={busy || !can.earlier} onClick={() => run(() => moveBeat(scope, beat.id, -1))} aria-label="Move earlier" data-testid="beat-earlier">
                  ←
                </button>
                <button type="button" className="secondary small" disabled={busy || !can.later} onClick={() => run(() => moveBeat(scope, beat.id, 1))} aria-label="Move later" data-testid="beat-later">
                  →
                </button>
                {scope === "scene" && (
                  <button type="button" className="secondary small" disabled={busy || !can.renderFromHere} onClick={() => renderFrom(beat)} data-testid="beat-render-from" title={beat.state === "done" ? "Makes this beat and the later ones again, as new segments after the scene's last one" : "Sends this beat and the later ones, in order"}>
                    Render from here
                  </button>
                )}
              </div>
            </li>
          );
        })}
        <li className="beat-card beat-add">
          <button type="button" className="secondary" disabled={busy || full} onClick={() => void add()} data-testid="beat-add">
            + Add beat
          </button>
        </li>
      </ol>
      {editBeat && (
        <BeatEditor
          key={editBeat.id}
          scope={scope}
          beat={editBeat}
          canSuggest={view.suggest}
          keyframes={keyframes}
          directorOn={directorOn}
          segments={segments}
          onSaved={(next) => {
            setView(next);
            setEditing(null);
          }}
          onUpdated={setView}
          onCancel={() => {
            const fresh = editing?.fresh && !editBeat.text.trim() && !editBeat.keyframe;
            setEditing(null);
            if (fresh) void run(() => deleteBeat(scope, editBeat.id)); // an empty beat just added goes again
          }}
        />
      )}
      <div className="storyboard-actions">
        <button type="button" className="primary" disabled={busy || blocked !== null} onClick={() => void renderAll()} data-testid="storyboard-render-all" title={blocked ?? undefined}>
          {renderAllLabel(view)}
        </button>
        <button type="button" className="secondary" disabled={busy || view.sent || (view.beats.length === 0 && !view.start)} onClick={() => run(() => clearStoryboard(scope))} data-testid="storyboard-clear">
          Clear
        </button>
        {blocked && view.beats.length > 0 && (
          <span className="field-note" data-testid="storyboard-blocked">
            {blocked}
          </span>
        )}
      </div>
      <p className="field-note" data-testid="storyboard-redo-note">
        {view.redo_note} Stop and Retry are the queue's controls.
      </p>
      {error && (
        <p className="field-error" data-testid="storyboard-error">
          {error}
        </p>
      )}
    </section>
  );
}

function StartCard({ view, seedPicture, busy, onUse }: { view: StoryboardView; seedPicture: SceneToBe | null; busy: boolean; onUse: (p: SceneToBe) => void }) {
  const ready = seedPicture !== null && (seedPicture.file !== null || seedPicture.startImage !== null);
  return (
    <li className="beat-card beat-start" data-testid="storyboard-start">
      {view.start ? (
        <img className="beat-thumb" src={view.start.url} alt="The starting picture" data-testid="storyboard-start-thumb" />
      ) : (
        <div className="beat-thumb beat-thumb-empty" aria-hidden="true">
          No picture
        </div>
      )}
      <div className="beat-head">
        <strong>Starting picture</strong>
      </div>
      <p className="field-note beat-line">
        {view.start
          ? view.start.other_size
            ? `${view.start.width}x${view.start.height}: not the next scene's size.`
            : "The opening starts from it."
          : "Choose an image above, then use it here."}
      </p>
      <div className="beat-actions">
        <button type="button" className="secondary small" disabled={busy || !ready} onClick={() => seedPicture && onUse(seedPicture)} data-testid="storyboard-use-start">
          {view.start ? "Use the picture above instead" : "Use the picture above"}
        </button>
      </div>
    </li>
  );
}

interface BeatEditorProps {
  scope: StoryboardScope;
  beat: BeatView;
  canSuggest: boolean;
  keyframes: KeyframesView | null | undefined;
  directorOn: boolean;
  segments: FrameSourceLike[];
  onSaved: (view: StoryboardView) => void;
  onUpdated: (view: StoryboardView) => void; // saved without closing the editor (a keyframe kept for a suggestion)
  onCancel: () => void;
}

function BeatEditor({ scope, beat, canSuggest, keyframes, directorOn, segments, onSaved, onUpdated, onCancel }: BeatEditorProps) {
  const [text, setText] = useState(beat.text);
  const [keyframe, setKeyframe] = useState<KeyframeView | null>(beat.keyframe);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [suggesting, setSuggesting] = useState(false);
  const [suggestion, setSuggestion] = useState<Suggestion | null>(null);
  const box = useRef<HTMLTextAreaElement>(null);
  useEffect(() => box.current?.focus(), []);
  const opening: SceneToBe | null = scope === "new" ? { file: null, frame: null, startImage: null } : null;
  const save = async () => {
    setSaving(true);
    setError(null);
    try {
      onSaved(await patchBeat(scope, beat.id, { text, keyframe: keyframe?.id ?? null }));
    } catch (err) {
      setError(message(err));
    } finally {
      setSaving(false);
    }
  };
  const suggest = async () => {
    setSuggesting(true);
    setError(null);
    setSuggestion(null);
    try {
      if (keyframe && keyframe.id !== beat.keyframe?.id) {
        // The suggestion reads the beat as saved: the new keyframe is kept with it first (the words as typed too).
        onUpdated(await patchBeat(scope, beat.id, { keyframe: keyframe.id }));
      }
      setSuggestion(await suggestMovement(scope, beat.id));
    } catch (err) {
      setError(message(err));
    } finally {
      setSuggesting(false);
    }
  };
  return (
    <div className="beat-editor" data-testid="beat-editor" data-beat={beat.id}>
      <h4>
        Beat {beat.index}
        {beat.opening ? " · the opening" : ""}
        {beat.state === "queued" ? " · waiting in the queue (saving makes it again in its place)" : ""}
      </h4>
      <textarea
        ref={box}
        className="beat-input"
        rows={3}
        maxLength={2000}
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder={directorOn ? "What happens: the movement that leads to this beat's keyframe…" : "Your LTX prompt for this beat, sent as typed…"}
        aria-label="What happens in this beat"
        data-testid="beat-input"
      />
      <Tip id="storyboard-one-movement" />
      <Tip id="storyboard-length" />
      <KeyframeSlot
        value={keyframe}
        onChange={setKeyframe}
        disabled={saving}
        view={keyframes}
        opening={opening}
        text={text}
        direct={!directorOn}
        segments={segments}
        testId="beat-keyframe"
        sources={beat.edit_sources}
        defaultSource={beat.edit_default}
        previewFrom={beat.preview_from}
      />
      {canSuggest && (
        <div className="beat-suggest">
          <button
            type="button"
            className="secondary small"
            disabled={suggesting || saving || !keyframe}
            onClick={() => void suggest()}
            title={keyframe ? "The director proposes the movement from the picture before this beat to its keyframe" : "Set the keyframe first"}
            data-testid="beat-suggest"
          >
            {suggesting ? "The director is looking…" : "Suggest the movement"}
          </button>
          {suggestion && (
            <div className="beat-suggestion" data-testid="beat-suggestion">
              {suggestion.text ? (
                <>
                  <p>
                    <span className="field-note">From {suggestion.from} to this keyframe:</span> {suggestion.text}
                  </p>
                  <button type="button" className="secondary small" onClick={() => { setText(suggestion.text ?? text); setSuggestion(null); }} data-testid="beat-suggestion-use">
                    Use these words
                  </button>
                  <button type="button" className="link" onClick={() => setSuggestion(null)}>
                    Dismiss
                  </button>
                </>
              ) : (
                <p className="field-note">No suggestion this time ({suggestion.failure ?? "the director wrote nothing usable"}).</p>
              )}
            </div>
          )}
        </div>
      )}
      <div className="beat-editor-actions">
        <button type="button" className="primary small" disabled={saving} onClick={() => void save()} data-testid="beat-save">
          {saving ? "Saving…" : "Save beat"}
        </button>
        <button type="button" className="secondary small" disabled={saving} onClick={onCancel} data-testid="beat-cancel">
          Cancel
        </button>
      </div>
      {error && (
        <p className="field-error" data-testid="beat-error">
          {error}
        </p>
      )}
    </div>
  );
}
