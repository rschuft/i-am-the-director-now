// The Cast screen (post-S13 L1a): actors defined once and reused across scenes. The app detects and proposes,
// the user only corrects: a photo with one person gets its box and crop at once; with several the user clicks
// one; with none the user drags a box. Boxes keep the trainer's bucket (768x448 or 448x768); captions are drafted
// by the director in the background and stay editable. Everything is read and written through the local API.

import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import {
  addCastPhoto,
  ApiError,
  cancelSheet,
  cancelTraining,
  setTrainingBackgrounds,
  setSheetSources,
  createActor,
  deleteActor,
  editActor,
  editCastPhoto,
  fetchCast,
  makeSheet,
  prepareImage,
  redoSheetView,
  restoreLoraActor,
  setLoraReference,
  redraftCaption,
  removeCastPhoto,
  setCastBox,
  trainActor,
  useAllSheetViews,
  useSheetView,
  type CastActor,
  type CastPhoto,
  type CastView,
  type IdentityHold,
  type OrphanLora,
  type TrainingJob,
  type PreparedImages,
  type TrainingResult,
} from "./api";
import {
  boxHint,
  captionProgressText,
  captionStatusText,
  displayScale,
  drawnBox,
  lossPath,
  lossSummary,
  movingAverage,
  newestFirst,
  moveBox,
  orientationOf,
  resizeBox,
  outfitProblem,
  outfitToSend,
  pickerOffersOutfit,
  loraReferenceText,
  orphanLoraText,
  portraitPhotoText,
  PORTRAIT_NOT_TRAINED,
  trainingSetText,
  sheetFraction,
  sheetOutfitText,
  sheetProgressText,
  sheetSourcesNote,
  sheetState,
  sheetStatusText,
  initialPick,
  pickFace,
  pickOutfit,
  maskCaption,
  preparedHeadline,
  sourceCaption,
  syncedCaption,
  type SourcePick,
  trainingFraction,
  trainingProgressParts,
  HEALTH_TEXT,
  trainState,
  loraStatusText,
  loraUseText,
  sceneUseText,
  SHEET_SETTING,
  SHEET_SETTING_TAB,
  sheetUseText,
  triggerHelp,
  triggerOriginText,
  triggerProblem,
  VIEW_TEXT,
  viewControl,
  type Box,
  type Orientation,
} from "./castRules";
import { publishCastActors } from "./castStore";
import { settingsHash } from "./settingsTabs";
import { UploadNotes, uploadNote, uploadProblem } from "./UploadNote";
import { PICKER_ACCEPT } from "./uploadSizing";

const ACCEPT = PICKER_ACCEPT; // post-S13 U2b: the server's formats and the ones the page converts
const FRAME_H = 200; // post-S13 C2a: a photo's frame height in the grid (was 360): compact cards
const POLL_MS = 1500;

function message(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}

/** The actor card's sheet line; where it names the Settings place, that place is a link that opens its tab. */
function SheetUse({ text }: { text: string }) {
  const at = text.indexOf(SHEET_SETTING);
  if (at < 0) return <p data-testid="actor-use-sheet">{text}</p>;
  return (
    <p data-testid="actor-use-sheet">
      {text.slice(0, at)}
      <a href={settingsHash(SHEET_SETTING_TAB)} data-testid="actor-use-sheet-settings">
        {SHEET_SETTING}
      </a>
      {text.slice(at + SHEET_SETTING.length)}
    </p>
  );
}

function pending(view: CastView | null): boolean {
  if (!view?.available) return false;
  if ((view.captions?.pending ?? 0) > 0) return true;
  if (view.training?.running) return true; // post-S13 L1b: follow the training job
  if (view.sheets?.running) return true; // post-S13 L1c: follow the reference sheet job
  return (view.actors ?? []).some((a) => a.photos.some((p) => p.caption_status === "queued" || p.caption_status === "drafting"));
}

interface CastScreenProps {
  onClose: () => void;
  hasScene?: boolean; // post-S13 C2e: a scene is running (where an actor is used next)
  hold?: IdentityHold | null; // post-S13 C2e: whether a reference sheet is used
}

export function CastScreen({ onClose, hasScene = false, hold = null }: CastScreenProps) {
  const [view, setView] = useState<CastView | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const dialog = useRef<HTMLDivElement>(null);

  const load = useCallback(async () => {
    try {
      setView(await fetchCast());
    } catch (err) {
      setError(message(err));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  // Post-S13 C2e: every view read here reaches the scene pickers (an actor added, deleted, cropped or trained).
  useEffect(() => {
    if (view?.actors) publishCastActors(view.actors);
  }, [view]);

  // Caption drafts run on the server; while any is queued or drafting, re-read the cast.
  const polling = pending(view);
  useEffect(() => {
    if (!polling) return;
    const timer = window.setTimeout(() => void load(), POLL_MS);
    return () => window.clearTimeout(timer);
  }, [polling, view, load]);

  useEffect(() => {
    dialog.current?.focus();
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const actors = view?.actors ?? [];
  const current = actors.find((a) => a.actor_id === selected) ?? actors[0] ?? null;

  const run = async (change: () => Promise<CastView>): Promise<CastView | null> => {
    if (busy) return null;
    setBusy(true);
    setError(null);
    try {
      const next = await change();
      setView(next);
      return next;
    } catch (err) {
      setError(message(err));
      return null;
    } finally {
      setBusy(false);
    }
  };

  const progress = view?.captions ? captionProgressText(view.captions) : null;

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal cast-modal" role="dialog" aria-modal="true" aria-labelledby="cast-title" data-testid="cast" tabIndex={-1} ref={dialog}>
        <div className="modal-head">
          <h2 id="cast-title">Cast</h2>
          {progress && (
            <span className="cast-progress" data-testid="cast-progress" role="status">
              <span className="dot" aria-hidden="true" />
              {progress}
            </span>
          )}
          <button type="button" className="secondary small" data-testid="cast-close" onClick={onClose}>
            Close
          </button>
        </div>
        {view && !view.available && <p className="field-note">The cast is not available in this runtime.</p>}
        {view?.available && (
          <>
            <p className="field-note cast-note" data-testid="cast-note">
              {view.note} Each actor is defined once and can be picked into any scene (References → Add actor).
            </p>
            {view.detector && !view.detector.available && (
              <p className="field-note" data-testid="cast-detector-note">
                {view.detector.note}
              </p>
            )}
            {view.captions && !view.captions.available && view.captions.note && (
              <p className="field-note">Captions: {view.captions.note}.</p>
            )}
            <div className="cast-layout">
              <ActorList
                actors={actors}
                training={view.training?.running ?? null}
                current={current?.actor_id ?? null}
                busy={busy}
                onSelect={setSelected}
                onCreate={async (name) => {
                  const next = await run(() => createActor(name));
                  const made = next?.actors?.find((a) => a.name.toLowerCase() === name.trim().toLowerCase());
                  if (made) setSelected(made.actor_id);
                  return next !== null;
                }}
              />
              {current ? (
                <ActorEditor
                  key={current.actor_id}
                  actor={current}
                  others={actors.filter((a) => a.actor_id !== current.actor_id)}
                  view={view}
                  busy={busy}
                  run={run}
                  onDeleted={() => setSelected(null)}
                  hasScene={hasScene}
                  hold={hold}
                />
              ) : (
                <p className="field-note cast-empty">Add an actor: a name, then a few photos of them.</p>
              )}
            </div>
            <OrphanLoras loras={view.orphan_loras ?? []} busy={busy} run={run} onRestored={setSelected} />
          </>
        )}
        {error && (
          <p className="field-error" data-testid="cast-error">
            {error}
          </p>
        )}
      </div>
    </div>
  );
}

// --- the actor list -------------------------------------------------------------------------------

interface ActorListProps {
  actors: CastActor[];
  training?: TrainingJob | null;
  current: string | null;
  busy: boolean;
  onSelect: (id: string) => void;
  onCreate: (name: string) => Promise<boolean>;
}

function ActorList({ actors, training, current, busy, onSelect, onCreate }: ActorListProps) {
  const [name, setName] = useState("");
  return (
    <aside className="cast-actors">
      <ol className="cast-actor-list">
        {actors.map((a) => (
          <li key={a.actor_id}>
            <button
              type="button"
              className={`cast-actor ${a.actor_id === current ? "active" : ""}`}
              data-testid="cast-actor"
              data-actor-id={a.actor_id}
              aria-pressed={a.actor_id === current}
              onClick={() => onSelect(a.actor_id)}
            >
              <span className="cast-actor-name">{a.name}</span>
              <span className="cast-actor-meta">
                {a.photos.length} photo{a.photos.length === 1 ? "" : "s"} · {training?.actor_id === a.actor_id ? "training…" : a.lora_status}
              </span>
            </button>
          </li>
        ))}
      </ol>
      <form
        className="cast-add"
        onSubmit={async (e) => {
          e.preventDefault();
          if (!name.trim()) return;
          if (await onCreate(name)) setName("");
        }}
      >
        <input
          className="ref-label"
          data-testid="cast-add-name"
          value={name}
          maxLength={40}
          placeholder="Name, e.g. Anna"
          aria-label="Name of the new actor"
          onChange={(e) => setName(e.target.value)}
        />
        <button type="submit" className="primary small" data-testid="cast-add-submit" disabled={busy || !name.trim()}>
          Add actor
        </button>
      </form>
    </aside>
  );
}

// --- one actor ------------------------------------------------------------------------------------

interface ActorEditorProps {
  actor: CastActor;
  others: CastActor[];
  view: CastView;
  busy: boolean;
  run: (change: () => Promise<CastView>) => Promise<CastView | null>;
  onDeleted: () => void;
  hasScene: boolean;
  hold: IdentityHold | null;
}

function ActorEditor({ actor, others, view, busy, run, onDeleted, hasScene, hold }: ActorEditorProps) {
  const [name, setName] = useState(actor.name);
  const [trigger, setTrigger] = useState(actor.trigger);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [uploading, setUploading] = useState<string | null>(null);
  const [reduced, setReduced] = useState<(string | null)[]>([]); // post-S13 U2: photos reduced before they were sent
  const [problems, setProblems] = useState<(string | null)[]>([]); // post-S13 U2b: files it cannot use (not sent)
  const files = useRef<HTMLInputElement>(null);
  useEffect(() => setName(actor.name), [actor.name]);
  useEffect(() => setTrigger(actor.trigger), [actor.trigger]);
  const problem = trigger !== actor.trigger ? triggerProblem(trigger, others.map((o) => o.trigger)) : null;
  const loras = view.loras ?? [];
  const loraValue = actor.lora_id ? `bound:${actor.lora_id}` : "none";
  const trainingNow = view.training?.running?.actor_id === actor.actor_id;

  const upload = async (list: File[]) => {
    const notes: (string | null)[] = [];
    const wrong: (string | null)[] = [];
    setReduced([]);
    setProblems([]);
    for (let i = 0; i < list.length; i += 1) {
      setUploading(`Adding photo ${i + 1} of ${list.length}…`);
      const prepared = await prepareImage(list[i], "cast"); // post-S13 U2: reduced to the size the app keeps
      notes.push(uploadNote(prepared, list[i], list.length > 1));
      setReduced([...notes]);
      if (prepared.error) {
        wrong.push(uploadProblem(prepared, list[i], list.length > 1)); // post-S13 U2b: not sent; the others are
        setProblems([...wrong]);
        continue;
      }
      const done = await run(() => addCastPhoto(actor.actor_id, prepared.file));
      if (done === null) break;
    }
    setUploading(null);
  };

  return (
    <section className="cast-actor-editor" data-testid="actor-editor" data-actor-id={actor.actor_id}>
      <div className="cast-fields">
        <label className="cast-field">
          <span>Name</span>
          <input
            className="ref-label"
            data-testid="actor-name"
            value={name}
            maxLength={40}
            onChange={(e) => setName(e.target.value)}
            onBlur={() => {
              if (name.trim() && name !== actor.name) void run(() => editActor(actor.actor_id, { name }));
              else setName(actor.name);
            }}
            onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
          />
        </label>
        <label className="cast-field">
          <span>Trigger word</span>
          <input
            className="ref-label cast-trigger"
            data-testid="actor-trigger"
            value={trigger}
            maxLength={24}
            spellCheck={false}
            title={triggerHelp(actor.name)}
            onChange={(e) => setTrigger(e.target.value)}
            onBlur={() => {
              if (trigger !== actor.trigger && !problem) void run(() => editActor(actor.actor_id, { trigger }));
              else setTrigger(actor.trigger);
            }}
            onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
          />
          <span className="field-note" data-testid="actor-trigger-origin">
            {triggerOriginText(actor.trigger_origin)}
          </span>
        </label>
        <label className="cast-field">
          <span>LoRA</span>
          <select
            className="ref-role ref-lora"
            data-testid="actor-lora"
            value={loraValue}
            disabled={busy}
            onChange={(e) => {
              const v = e.target.value;
              if (v === "none") void run(() => editActor(actor.actor_id, { lora: null, lora_training: false }));
              else void run(() => editActor(actor.actor_id, { lora: v.slice("bound:".length) }));
            }}
          >
            <option value="none">No LoRA</option>
            {actor.lora_id && !loras.some((l) => l.id === actor.lora_id) && (
              <option value={`bound:${actor.lora_id}`}>Bound: {actor.lora_id} · not loaded</option>
            )}
            {loras.map((l) => {
              const owner = others.find((o) => o.lora_id === l.id);
              return (
                <option key={l.id} value={`bound:${l.id}`} disabled={owner !== undefined}>
                  Bound: {l.id}
                  {l.trigger ? ` (${l.trigger})` : ""}
                  {owner ? ` · ${owner.name}'s` : ""}
                </option>
              );
            })}
          </select>
          <span className="field-note" data-testid="actor-lora-status" data-training={trainingNow ? "yes" : "no"}>
            {loraStatusText(actor.lora_status, actor.lora_id, trainingNow)}
          </span>
        </label>
        <span className="cast-actions">
          {confirmDelete ? (
            <>
              <button
                type="button"
                className="secondary small danger"
                data-testid="cast-delete-actor"
                disabled={busy}
                onClick={async () => {
                  if (await run(() => deleteActor(actor.actor_id))) onDeleted();
                }}
              >
                Delete {actor.name}
              </button>
              <button type="button" className="secondary small" onClick={() => setConfirmDelete(false)}>
                Keep
              </button>
            </>
          ) : (
            <button type="button" className="secondary small" onClick={() => setConfirmDelete(true)}>
              Delete actor…
            </button>
          )}
        </span>
      </div>
      {problem && <p className="ref-warning">{problem}</p>}
      <p className="field-note" data-testid="actor-trigger-help">
        Trigger word <code>{actor.trigger}</code>: {triggerHelp(actor.name)}
      </p>
      <div className="field-note cast-use" data-testid="actor-use" data-scene={hasScene ? "running" : "none"}>
        {sceneUseText(actor.name, actor.ready, hasScene, { id: actor.lora_id, reference: actor.lora_reference != null }) && (
          <p data-testid="actor-use-next">
            {sceneUseText(actor.name, actor.ready, hasScene, { id: actor.lora_id, reference: actor.lora_reference != null })}
          </p>
        )}
        <p data-testid="actor-use-lora">{loraUseText(actor.name, actor.lora_id, actor.lora_loaded, actor.can_join)}</p>
        {sheetUseText(Boolean(actor.sheet?.accepted), hold) && (
          <SheetUse text={sheetUseText(Boolean(actor.sheet?.accepted), hold) ?? ""} />
        )}
      </div>
      <LoraReferencePanel actor={actor} busy={busy} run={run} />
      <TrainingPanel actor={actor} view={view} busy={busy} run={run} />
      <SheetPanel actor={actor} view={view} busy={busy} run={run} />
      <p className="field-note">
        {actor.ready} of {actor.photos.length} photos cropped{actor.views.length > 0 ? ` · views: ${actor.views.map((v) => VIEW_TEXT[v] ?? v).join(", ")}` : ""}.
      </p>
      <div className="cast-photos">
        {/* Post-S13 C2a: the add control is the grid's first tile and new photos appear right after it (newest
            first), so adding never needs a scroll between the control and the new photo. */}
        <div className="cast-photo-add" data-testid="cast-add-tile">
          <input
            ref={files}
            type="file"
            accept={ACCEPT}
            multiple
            className="visually-hidden"
            data-testid="cast-photo-files"
            onChange={(e) => {
              const list = Array.from(e.target.files ?? []);
              e.target.value = "";
              if (list.length) void upload(list);
            }}
          />
          <button type="button" className="cast-add-button" data-testid="cast-add-photos" disabled={busy} onClick={() => files.current?.click()}>
            <span aria-hidden="true">+</span> Add photos
          </button>
          <span className="field-note" data-testid={uploading ? "cast-uploading" : undefined}>
            {uploading ?? "New photos appear here, newest first."}
          </span>
          <UploadNotes notes={reduced} problems={problems} testId="cast-photos-reduced" />
        </div>
        {newestFirst(actor.photos).map((p) => (
          <PhotoCard
            key={p.photo_id}
            photo={p}
            trigger={actor.trigger}
            detector={view.detector?.available ?? false}
            busy={busy}
            run={run}
            loraId={actor.lora_id}
            isReference={actor.lora_reference?.photo_id === p.photo_id && actor.lora_reference?.actor_id === actor.actor_id}
          />
        ))}
      </div>
    </section>
  );
}

// --- the reference image saved with the actor's LoRA (post-S13 P3) ---------------------------------------

/** The LoRA's reference image: shown when there is one; asked for when there is none (an upload gets its face box as
 * usual and becomes the reference when its crop is made; or "Use as LoRA reference" on a photo). */
function LoraReferencePanel({ actor, busy, run }: { actor: CastActor; busy: boolean; run: TrainingPanelProps["run"] }) {
  const files = useRef<HTMLInputElement>(null);
  const [reduced, setReduced] = useState<string | null>(null); // post-S13 U2: the photo was reduced before it was sent
  const [problem, setProblem] = useState<string | null>(null); // post-S13 U2b: a file it cannot use (not sent)
  if (!actor.lora_id) return null;
  const ref = actor.lora_reference ?? null;
  const text = loraReferenceText(actor.name, actor.lora_id, ref, actor.ready);
  const upload = async (file: File) => {
    const before = new Set(actor.photos.map((p) => p.photo_id));
    const prepared = await prepareImage(file, "cast");
    setReduced(uploadNote(prepared, file, false));
    setProblem(uploadProblem(prepared, file, false));
    if (prepared.error) return;
    const next = await run(() => addCastPhoto(actor.actor_id, prepared.file));
    const added = next?.actors?.find((a) => a.actor_id === actor.actor_id)?.photos.find((p) => !before.has(p.photo_id));
    if (added?.crop) await run(() => setLoraReference(actor.actor_id, added.photo_id));
  };
  return (
    <div className="cast-lora-ref" data-testid="actor-lora-reference" data-state={ref ? "set" : "missing"}>
      {ref && <img className="cast-lora-ref-image" data-testid="actor-lora-reference-image" src={ref.crop_url} alt={`Reference image of LoRA ${actor.lora_id}`} />}
      <div className="cast-lora-ref-text">
        <p className={ref ? "field-note" : actor.ready === 0 ? "ref-warning" : "field-note"} data-testid="actor-lora-reference-text">
          {text}
        </p>
        <input
          ref={files}
          type="file"
          accept={ACCEPT}
          className="visually-hidden"
          data-testid="actor-lora-reference-file"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) void upload(file);
          }}
        />
        <button type="button" className="secondary small" data-testid="actor-lora-reference-upload" disabled={busy} onClick={() => files.current?.click()}>
          {ref ? "Replace with a new photo" : "Add a reference photo"}
        </button>
        <UploadNotes notes={[reduced]} problems={[problem]} testId="actor-lora-reference-reduced" />
      </div>
    </div>
  );
}

// --- LoRAs without an actor (post-S13 P3) --------------------------------------------------------------

function OrphanLoras({ loras, busy, run, onRestored }: { loras: OrphanLora[]; busy: boolean; run: TrainingPanelProps["run"]; onRestored: (actorId: string) => void }) {
  if (loras.length === 0) return null;
  return (
    <section className="cast-orphans" data-testid="orphan-loras">
      <h3>LoRAs without an actor</h3>
      <p className="field-note">Trained LoRAs found on this PC that no actor uses (for example after the cast was cleared).</p>
      <ul>
        {loras.map((l) => (
          <li key={l.lora_id} className="cast-orphan" data-testid="orphan-lora" data-lora={l.lora_id}>
            {l.reference ? (
              <img className="cast-lora-ref-image" src={l.reference.crop_url} alt={`Reference image of LoRA ${l.lora_id}`} />
            ) : (
              <span className="cast-lora-ref-image cast-orphan-empty" aria-hidden="true" />
            )}
            <span className="cast-orphan-text">
              <strong>{l.name ?? l.restore_name}</strong> <span className="field-note">LoRA {l.lora_id}</span>
              <span className="field-note" data-testid="orphan-lora-note">
                {orphanLoraText(l)}
              </span>
            </span>
            {!l.owner && (
              <button
                type="button"
                className="secondary small"
                data-testid="orphan-lora-restore"
                disabled={busy}
                onClick={async () => {
                  const next = await run(() => restoreLoraActor(l.lora_id));
                  const made = next?.actors?.find((a) => a.lora_id === l.lora_id);
                  if (made) onRestored(made.actor_id);
                }}
              >
                Restore actor
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}

// --- training (post-S13 L1b) ----------------------------------------------------------------------

interface TrainingPanelProps {
  actor: CastActor;
  view: CastView;
  busy: boolean;
  run: (change: () => Promise<CastView>) => Promise<CastView | null>;
}

function TrainingPanel({ actor, view, busy, run }: TrainingPanelProps) {
  const training = view.training;
  const running = training?.running ?? null;
  const mine = running && running.actor_id === actor.actor_id ? running : null;
  const last = !mine ? training?.last?.[actor.actor_id] ?? null : null;
  const set = actor.training_set;
  const gate = trainState(set, running, actor.actor_id, Boolean(training?.available));
  const fraction = mine ? trainingFraction(mine) : null;
  return (
    <div className="cast-training" data-testid="actor-training" data-state={mine?.state ?? last?.state ?? ""}>
      <div className="cast-training-head">
        <button
          type="button"
          className="primary small"
          data-testid="actor-train"
          disabled={busy || !gate.enabled}
          title="Train an identity LoRA from this actor's cropped, captioned photos, here on this PC"
          onClick={() => void run(() => trainActor(actor.actor_id))}
        >
          {actor.lora_id && (actor.training_result || actor.lora_id.startsWith(`${actor.actor_id}-`)) ? "Train again" : "Train LoRA"}
        </button>
        {set && (
          <span className="field-note" data-testid="actor-training-set">
            {trainingSetText(set)}
          </span>
        )}
        {mine && (
          <button type="button" className="secondary small" data-testid="actor-train-cancel" disabled={busy} onClick={() => void run(() => cancelTraining())}>
            Cancel
          </button>
        )}
      </div>
      {gate.reason && !mine && (
        <p className={set && !set.can_train ? "field-note" : "ref-warning"} data-testid="actor-train-note">
          {gate.reason}
        </p>
      )}
      {!gate.reason && set?.note && !mine && (
        <p className="ref-warning" data-testid="actor-train-note">
          {set.note}
        </p>
      )}
      {training?.backgrounds && (
        <label className="cast-backgrounds field-note" data-testid="actor-train-backgrounds">
          Photo backgrounds{" "}
          <select
            value={training.backgrounds.mode}
            data-testid="actor-train-backgrounds-mode"
            disabled={busy || Boolean(running)}
            title="What a training does with the photos' backgrounds: replaced backgrounds, or a mask that leaves them out of what the LoRA learns, keep it from learning the places the photos were taken"
            onChange={(e) => {
              const mode = e.currentTarget.value;
              void run(() => setTrainingBackgrounds(mode));
            }}
          >
            {training.backgrounds.modes.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
                {m.id === training.backgrounds?.default ? " (default)" : ""}
              </option>
            ))}
          </select>
          {training.backgrounds.mode !== "keep" && !training.backgrounds.available && (
            <span className="ref-warning" data-testid="actor-train-backgrounds-note">
              {" "}
              {training.backgrounds.note}
            </span>
          )}
        </label>
      )}
      {mine && (
        <div className="cast-training-progress" role="status" data-testid="actor-train-progress">
          <TrainingStatus job={mine} />
          {fraction !== null && (
            <span className={mine.health === "wrong" ? "cast-training-bar is-wrong" : "cast-training-bar"} aria-hidden="true">
              <span style={{ width: `${Math.round(fraction * 100)}%` }} />
            </span>
          )}
          <span className="field-note" data-testid="actor-train-paused">
            {training?.paused_note ?? "Rendering is paused while training."}
          </span>
        </div>
      )}
      {mine?.prepared && <PreparedView prepared={mine.prepared} when="now" />}
      {!mine && !actor.training_result?.prepared && last?.prepared && <PreparedView prepared={last.prepared} when="last" />}
      {last && (
        <p className={last.state === "failed" ? "field-error" : "field-note"} data-testid="actor-train-result" data-state={last.state}>
          {last.state === "done" ? "" : `${last.label}: `}
          {last.message}
        </p>
      )}
      {!mine && actor.training_result && <TrainingResultView result={actor.training_result} />}
    </div>
  );
}

/** The training's progress line; the health hint (post-S13 T2) has the tooltip, and "wrong" is styled as a warning. */
function TrainingStatus({ job }: { job: TrainingJob }) {
  const { before, health, after } = trainingProgressParts(job);
  return (
    <span data-testid="actor-train-status" data-health={health ?? undefined}>
      {before}
      {health && (
        <>
          {" · "}
          <span
            className={`cast-training-health is-${health}`}
            data-testid="actor-train-health"
            title={HEALTH_TEXT[health].title}
          >
            {HEALTH_TEXT[health].text}
          </span>
        </>
      )}
      {after && ` · ${after}`}
    </span>
  );
}

// --- the prepared training images (post-S13 C2c) -----------------------------------------------------

function PreparedView({ prepared, when }: { prepared: PreparedImages; when: "now" | "last" | "result" }) {
  const replaced = prepared.used !== "keep";
  return (
    <div className="cast-prepared" data-testid="train-prepared" data-used={prepared.used} data-mode={prepared.mode}>
      <p className={replaced || !prepared.reason ? "field-note" : "ref-warning"} data-testid="train-prepared-head">
        {preparedHeadline(prepared, when)}
      </p>
      {replaced && (
        <div className="cast-prepared-grid">
          {prepared.images.map((img) => (
            <figure
              key={img.photo_id}
              data-testid="train-prepared-image"
              data-photo={img.photo_id}
              data-guarded={img.mask ? String(img.mask.guarded) : undefined}
            >
              <img src={img.url} alt={`${img.mask ? "Loss mask of training image" : "Prepared training image"} ${img.photo_id}`} loading="lazy" />
              {(img.background ?? maskCaption(img.mask)) && <figcaption>{img.background ?? maskCaption(img.mask)}</figcaption>}
            </figure>
          ))}
        </div>
      )}
    </div>
  );
}

// --- the training result (post-S13 C2a) ------------------------------------------------------------

const CURVE_W = 320;
const CURVE_H = 96;

function TrainingResultView({ result }: { result: TrainingResult }) {
  const trend = movingAverage(result.loss, 25);
  const values = result.loss.map((p) => p[1]);
  const lo = values.length ? Math.min(...values) : 0;
  const hi = values.length ? Math.max(...values) : 1;
  const c = result.comparison;
  return (
    <details className="cast-train-result" data-testid="train-result" data-lora={result.lora_id} open>
      <summary>
        What the training learned · {result.lora_id} · {result.steps} steps
      </summary>
      {c && (
        <div className="cast-compare" data-testid="train-compare">
          <figure>
            <video src={c.without_url} data-testid="train-without" autoPlay muted loop playsInline width={c.width} height={c.height} />
            <figcaption>Without the LoRA (step {c.without_step})</figcaption>
          </figure>
          <figure>
            <video src={c.with_url} data-testid="train-with" autoPlay muted loop playsInline width={c.width} height={c.height} />
            <figcaption>With the LoRA (step {c.with_step})</figcaption>
          </figure>
          <p className="field-note cast-compare-note" data-testid="train-compare-prompt">
            Same prompt and seed {c.seed}, {c.width}×{c.height}, {c.frames} frames, rendered by the trainer on {result.model}: “{c.prompt}”
          </p>
        </div>
      )}
      <div className="cast-loss" data-testid="train-loss">
        <svg viewBox={`0 0 ${CURVE_W} ${CURVE_H}`} width={CURVE_W} height={CURVE_H} role="img" aria-label="Training loss by step">
          <path d={lossPath(result.loss, CURVE_W, CURVE_H, lo, hi)} className="cast-loss-raw" />
          <path d={lossPath(trend, CURVE_W, CURVE_H, lo, hi)} className="cast-loss-trend" />
        </svg>
        <span className="field-note">
          {lossSummary(result.loss, 25) ?? "No loss recorded."} · steps 1–{result.steps}
          {result.added_s !== null ? ` · the samples added ${Math.round(result.added_s)} s` : ""}
        </span>
      </div>
      {result.prepared && <PreparedView prepared={result.prepared} when="result" />}
      {result.samples.length > 0 && (
        <div className="cast-samples" data-testid="train-samples">
          {result.samples.map((s) => (
            <figure key={s.step} data-testid="train-sample" data-step={s.step}>
              <video src={s.url} autoPlay muted loop playsInline />
              <figcaption>Step {s.step}</figcaption>
            </figure>
          ))}
        </div>
      )}
    </details>
  );
}

// --- the reference sheet (post-S13 L1c) ------------------------------------------------------------

function SheetPanel({ actor, view, busy, run }: TrainingPanelProps) {
  const sheets = view.sheets;
  const running = sheets?.running ?? null;
  const mine = running && running.actor_id === actor.actor_id ? running : null;
  const last = !mine ? sheets?.last?.[actor.actor_id] ?? null : null;
  const gate = sheetState(sheets, Boolean(view.training?.running), actor.actor_id, actor.ready);
  const sheet = actor.sheet;
  const made = sheet?.views.some((v) => v.made) ?? false;
  const fraction = mine ? sheetFraction(mine) : null;
  const model = sheets?.model ?? null;
  // Post-S13 C2b: the photos a view can be made from (the cropped ones, newest first, as in the grid).
  const choices = newestFirst(actor.photos.filter((p) => p.crop !== null));
  const [picking, setPicking] = useState<({ kind: string } & SourcePick) | null>(null);
  const pickingView = picking ? sheet?.views.find((v) => v.kind === picking.kind) ?? null : null;
  // Post-S13 C2g: the Outfit box (offered by C2g's measurement); it starts with the sheet's own outfit.
  const offer = sheets?.outfit ?? null;
  const offered = Boolean(sheets?.available && offer?.offered);
  const [outfit, setOutfit] = useState<string>(sheet?.outfit ?? "");
  const outfitError = offered && offer ? outfitProblem(outfit, offer.max_chars) : null;
  const pickOutfitPhoto = pickingView ? pickerOffersOutfit(pickingView.outfit, offer?.photo_with_text) : true;
  return (
    <div
      className="cast-sheet"
      data-testid="actor-sheet"
      data-state={mine?.state ?? last?.state ?? ""}
      data-accepted={sheet?.accepted ? "1" : "0"}
    >
      <div className="cast-training-head">
        <button
          type="button"
          className="primary small"
          data-testid="actor-make-sheet"
          disabled={busy || !gate.enabled || outfitError !== null}
          title="Render a reference sheet of this actor from their photos, here on this PC: a face close-up and front, three-quarter, side and back views"
          onClick={() => void run(() => makeSheet(actor.actor_id, offered ? outfitToSend(outfit) : null))}
        >
          {made ? "Make the sheet again" : "Make reference sheet"}
        </button>
        {model && (
          <span className="field-note" data-testid="actor-sheet-model">
            {model.label} · {model.id}
            {model.lora ? ` + ${model.lora}` : ""}
            {model.fast ? ` · fast: ${model.fast.steps} steps` : ""}
          </span>
        )}
        {mine && (
          <button type="button" className="secondary small" data-testid="actor-sheet-cancel" disabled={busy} onClick={() => void run(() => cancelSheet())}>
            Cancel
          </button>
        )}
      </div>
      {offered && offer && (
        <label className="cast-sheet-outfit field-note" data-testid="actor-sheet-outfit">
          Outfit{" "}
          <input
            type="text"
            value={outfit}
            placeholder="(optional)"
            data-testid="actor-sheet-outfit-text"
            disabled={busy || Boolean(running)}
            title="Dress every view in this outfit, e.g. black running jacket and grey leggings; blank keeps the clothes in the photos. Name the colour, sleeves and length: anything left unnamed can differ between the views. Redo keeps each view's outfit."
            onChange={(e) => setOutfit(e.currentTarget.value)}
          />
          <span className="field-note" data-testid="actor-sheet-outfit-hint">
            Be specific: colour, sleeves, length.
          </span>
          {outfitError && (
            <span className="field-error" data-testid="actor-sheet-outfit-error">
              {" "}
              {outfitError}
            </span>
          )}
        </label>
      )}
      {sheets?.available && sheets.sources && (
        <label className="cast-backgrounds field-note" data-testid="actor-sheet-sources">
          Photos for the views{" "}
          <select
            value={sheets.sources.mode}
            data-testid="actor-sheet-sources-mode"
            disabled={busy || Boolean(running)}
            title="What the image model gets: the photos as they are, or the person cut out on a plain grey (the same photos, the same face size), so the photo's place does not come along"
            onChange={(e) => {
              const mode = e.currentTarget.value;
              void run(() => setSheetSources(mode));
            }}
          >
            {sheets.sources.modes.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
                {m.id === sheets.sources?.default ? " (default)" : ""}
              </option>
            ))}
          </select>
          {sheets.sources.mode !== "original" && !sheets.sources.available && (
            <span className="ref-warning" data-testid="actor-sheet-sources-note">
              {" "}
              {sheets.sources.note}
            </span>
          )}
        </label>
      )}
      {sheets && !sheets.available && sheets.note && (
        <p className="field-note" data-testid="actor-sheet-no-model">
          {sheets.note}
        </p>
      )}
      {sheets?.available && gate.reason && !mine && (
        <p className="field-note" data-testid="actor-sheet-note">
          {gate.reason}
        </p>
      )}
      {mine && (
        <div className="cast-training-progress" role="status" data-testid="actor-sheet-progress">
          <span data-testid="actor-sheet-status">{sheetProgressText(mine)}</span>
          {fraction !== null && (
            <span className="cast-training-bar" aria-hidden="true">
              <span style={{ width: `${Math.round(fraction * 100)}%` }} />
            </span>
          )}
          <span className="field-note" data-testid="actor-sheet-paused">
            {sheets?.paused_note ?? "Rendering is paused while the reference sheet is made."}
          </span>
        </div>
      )}
      {last && (
        <p className={last.state === "failed" ? "field-error" : "field-note"} data-testid="actor-sheet-result" data-state={last.state}>
          {last.state === "done" ? "" : `${last.label}: `}
          {last.message}
        </p>
      )}
      {made && sheet && (
        <div className="cast-sheet-views">
          {sheet.views.map((v) => (
            <figure
              key={v.kind}
              className="cast-sheet-view"
              data-testid="sheet-view"
              data-kind={v.kind}
              data-status={v.status ?? "missing"}
              data-outfit={v.outfit ?? ""}
              title={v.made ? (v.outfit ? `Outfit: ${v.outfit}` : "Outfit: as in the photos") : undefined}
            >
              {v.url ? <img src={v.url} alt={v.label} /> : <div className="cast-sheet-missing">Not made</div>}
              <figcaption>
                {v.label}
                {v.status === "accepted" ? " · used" : v.made ? " · proposed" : ""}
              </figcaption>
              {v.made && (
                <div className="cast-sheet-sources" data-testid="sheet-sources">
                  {(v.sources ?? []).map((s) => (
                    <span
                      key={`${s.role}-${s.photo_id}`}
                      className="cast-sheet-source"
                      data-testid="sheet-source"
                      data-role={s.role}
                      data-photo={s.photo_id}
                      data-low={s.low_detail ? "1" : "0"}
                      title={sourceCaption(s)}
                    >
                      {s.url ? <img src={s.url} alt={`${s.role} photo`} /> : <span className="cast-sheet-source-gone">removed</span>}
                      <span>{s.role === "outfit" ? "Outfit" : "Face"}</span>
                    </span>
                  ))}
                  {!v.sources_recorded && <span className="field-note">Photos not recorded</span>}
                  {sheetSourcesNote(v.sources_mode, v.sources_reason) && (
                    <span className="field-note" data-testid="sheet-sources-mode" data-mode={v.sources_mode}>
                      {sheetSourcesNote(v.sources_mode, v.sources_reason)}
                    </span>
                  )}
                </div>
              )}
              {v.low_detail && (
                <span className="cast-sheet-low" data-testid="sheet-low-detail">
                  {v.low_detail_note ?? "low detail source"}
                </span>
              )}
              <span className="cast-sheet-buttons">
                <button
                  type="button"
                  className="secondary small"
                  data-testid="sheet-redo"
                  disabled={busy || !gate.enabled}
                  title="Render this view again with a new seed"
                  onClick={() => void run(() => redoSheetView(actor.actor_id, v.kind))}
                >
                  {v.made ? "Redo" : "Make"}
                </button>
                <button
                  type="button"
                  className={`secondary small ${v.status === "accepted" ? "active" : ""}`}
                  data-testid="sheet-use"
                  disabled={busy || !v.made || v.status === "accepted" || mine !== null}
                  title="Use this view in the actor's reference sheet"
                  onClick={() => void run(() => useSheetView(actor.actor_id, v.kind))}
                >
                  {v.status === "accepted" ? "Used" : "Use"}
                </button>
                <button
                  type="button"
                  className={`secondary small ${picking?.kind === v.kind ? "active" : ""}`}
                  data-testid="sheet-pick"
                  disabled={busy || !gate.enabled || choices.length === 0}
                  title="Choose the photos this view is made from, then redo it"
                  onClick={() =>
                    setPicking(
                      picking?.kind === v.kind
                        ? null
                        : { kind: v.kind, ...initialPick(v.sources, choices.map((p) => p.photo_id)) },
                    )
                  }
                >
                  Photos…
                </button>
              </span>
            </figure>
          ))}
        </div>
      )}
      {picking && pickingView && (
        <div className="cast-sheet-picker" data-testid="sheet-picker" data-kind={picking.kind}>
          <p className="field-note">
            Photos for the {pickingView.label.toLowerCase()} view: the face photo gives the face, hair and skin; the outfit photo the
            clothes and build. Redo renders the view again from them.
            {!pickOutfitPhoto && " This view is dressed in its outfit text, so it is made from the face photo alone."}
          </p>
          <div className="cast-sheet-pick-row" role="group" aria-label="Face photo">
            <span>Face</span>
            {choices.map((p) => (
              <button
                key={p.photo_id}
                type="button"
                className="cast-sheet-pick"
                data-testid="pick-face"
                data-photo={p.photo_id}
                aria-pressed={picking.face === p.photo_id}
                onClick={() => setPicking({ ...picking, ...pickFace(picking, p.photo_id) })}
              >
                <img src={p.crop!.url} alt="photo" />
              </button>
            ))}
          </div>
          {pickOutfitPhoto && (
          <div className="cast-sheet-pick-row" role="group" aria-label="Outfit photo">
            <span>Outfit</span>
            <button
              type="button"
              className="cast-sheet-pick cast-sheet-pick-none"
              data-testid="pick-outfit"
              data-photo=""
              aria-pressed={picking.outfit === null}
              onClick={() => setPicking({ ...picking, ...pickOutfit(picking, null) })}
            >
              None
            </button>
            {choices
              .filter((p) => p.photo_id !== picking.face)
              .map((p) => (
                <button
                  key={p.photo_id}
                  type="button"
                  className="cast-sheet-pick"
                  data-testid="pick-outfit"
                  data-photo={p.photo_id}
                  aria-pressed={picking.outfit === p.photo_id}
                  onClick={() => setPicking({ ...picking, ...pickOutfit(picking, p.photo_id) })}
                >
                  <img src={p.crop!.url} alt="photo" />
                </button>
              ))}
          </div>
          )}
          <div className="cast-training-head">
            <button
              type="button"
              className="primary small"
              data-testid="sheet-pick-redo"
              disabled={busy || !gate.enabled || picking.face === null}
              onClick={() => {
                const chosen = picking;
                setPicking(null);
                void run(() =>
                  redoSheetView(actor.actor_id, chosen.kind, { face: chosen.face!, outfit: pickOutfitPhoto ? chosen.outfit : null }),
                );
              }}
            >
              Redo with these photos
            </button>
            <button type="button" className="secondary small" data-testid="sheet-pick-cancel" onClick={() => setPicking(null)}>
              Cancel
            </button>
          </div>
        </div>
      )}
      {made && sheet && (
        <div className="cast-training-head">
          <button
            type="button"
            className="primary small"
            data-testid="sheet-use-all"
            disabled={busy || mine !== null || !sheet.views.some((v) => v.made && v.status !== "accepted")}
            title="Use every view in the actor's reference sheet"
            onClick={() => void run(() => useAllSheetViews(actor.actor_id))}
          >
            Use all
          </button>
        </div>
      )}
      {made && sheetOutfitText(sheet) && (
        <p className="field-note" data-testid="actor-sheet-outfit-used" data-outfit={sheet?.outfit ?? ""}>
          {sheetOutfitText(sheet)}
        </p>
      )}
      {sheet?.card && (
        <figure className="cast-sheet-card" data-testid="sheet-card" data-status={sheet.card.status}>
          <img src={sheet.card.url} alt={`${actor.name}'s reference sheet`} />
          <figcaption data-testid="sheet-status">{sheetStatusText(sheet)}</figcaption>
        </figure>
      )}
      {made && sheet && !sheet.card && !mine && (
        <p className="field-note" data-testid="sheet-status">
          {sheetStatusText(sheet)}
        </p>
      )}
    </div>
  );
}

// --- one photo ------------------------------------------------------------------------------------

interface PhotoCardProps {
  photo: CastPhoto;
  trigger: string;
  detector: boolean;
  busy: boolean;
  run: (change: () => Promise<CastView>) => Promise<CastView | null>;
  loraId?: string | null; // post-S13 P3: the actor's LoRA (its reference image can be chosen from the photos)
  isReference?: boolean; // post-S13 P3: this photo is the LoRA's reference image
}

type Drag = { mode: "move" | "resize" | "draw"; startX: number; startY: number; origin: Box; moved: boolean; box: Box | null };

function PhotoCard({ photo, trigger, detector, busy, run, loraId = null, isReference = false }: PhotoCardProps) {
  const frame = useRef<HTMLDivElement>(null);
  const [draft, setDraft] = useState<Box | null>(null);
  const drag = useRef<Drag | null>(null);
  const [caption, setCaption] = useState(photo.caption ?? "");
  // Post-S13 L1b fix: a refresh (a draft arriving, the training poll) never replaces words being typed.
  const dirty = useRef(false);
  useEffect(() => setCaption((local) => syncedCaption(local, photo.caption, dirty.current)), [photo.caption]);
  const box = draft ?? photo.box;
  const orientation: Orientation = photo.orientation ?? (photo.height > photo.width ? "portrait" : "landscape");
  const hint = boxHint(photo.faces.length, photo.box !== null, detector);
  const viewChoice = viewControl(photo.framing, photo.view);

  const toPhoto = (event: ReactPointerEvent): [number, number] => {
    const rect = frame.current?.getBoundingClientRect();
    if (!rect) return [0, 0];
    const k = displayScale(photo.width, rect.width);
    return [(event.clientX - rect.left) / k, (event.clientY - rect.top) / k];
  };

  const begin = (mode: Drag["mode"], event: ReactPointerEvent) => {
    if (busy) return;
    event.preventDefault();
    event.stopPropagation();
    const [x, y] = toPhoto(event);
    const origin = box ?? { x, y, w: 0, h: 0 };
    drag.current = { mode, startX: x, startY: y, origin, moved: false, box: null };
    frame.current?.setPointerCapture(event.pointerId);
  };

  const onMove = (event: ReactPointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const [x, y] = toPhoto(event);
    const dx = x - d.startX;
    const dy = y - d.startY;
    if (Math.abs(dx) + Math.abs(dy) > 2) d.moved = true;
    if (!d.moved) return;
    // The drag's box lives in the ref (the pointerup handler may run before React re-renders); the state draws it.
    if (d.mode === "move") d.box = moveBox(d.origin, dx, dy, photo.width, photo.height);
    else if (d.mode === "resize") d.box = resizeBox(d.origin, dx, orientation, photo.width, photo.height);
    else d.box = drawnBox(d.startX, d.startY, x, y, Math.abs(dy) > Math.abs(dx) ? "portrait" : "landscape", photo.width, photo.height);
    setDraft(d.box);
  };

  const end = (event: ReactPointerEvent) => {
    const d = drag.current;
    drag.current = null;
    frame.current?.releasePointerCapture?.(event.pointerId);
    if (!d || !d.moved || !d.box) {
      setDraft(null);
      return;
    }
    const chosen = d.box;
    // A drawn box takes the bucket of the drag's shape (taller than wide: portrait); a moved or resized one keeps its own.
    const bucket = d.mode === "draw" ? orientationOf(chosen) : orientation;
    void run(() => setCastBox(photo.photo_id, { box: chosen, orientation: bucket })).finally(() => setDraft(null));
  };

  const k = 100 / photo.width; // percentages of the photo width
  const kh = 100 / photo.height;
  const pct = (b: Box) => ({ left: `${b.x * k}%`, top: `${b.y * kh}%`, width: `${b.w * k}%`, height: `${b.h * kh}%` });

  return (
    <article
      className="cast-photo"
      data-testid="cast-photo"
      data-photo-id={photo.photo_id}
      data-position={photo.position}
      data-box-origin={photo.box_origin ?? ""}
      data-view={photo.view ?? ""}
      data-faces={photo.faces.length}
    >
      <div
        className="cast-frame"
        ref={frame}
        style={{ aspectRatio: `${photo.width} / ${photo.height}`, width: `min(100%, ${Math.round((FRAME_H * photo.width) / photo.height)}px)` }}
        onPointerDown={(e) => begin("draw", e)}
        onPointerMove={onMove}
        onPointerUp={end}
        onPointerCancel={end}
      >
        <img src={photo.url} alt="" draggable={false} />
        {photo.portrait && (
          <span className="cast-portrait-badge" data-testid="cast-photo-portrait" title={`Made by LoRA ${photo.portrait.lora_id}`}>
            {portraitPhotoText(photo.portrait)}
          </span>
        )}
        {photo.faces.map((f, i) => (
          <button
            key={i}
            type="button"
            className="cast-face"
            data-testid="face-marker"
            data-index={i}
            style={pct(f)}
            title="This person"
            aria-label={`Face ${i + 1}: choose this person`}
            disabled={busy}
            onPointerDown={(e) => e.stopPropagation()}
            onClick={() => void run(() => setCastBox(photo.photo_id, { face: i, framing: "head" }))}
          />
        ))}
        {box && (
          <div className={`cast-box ${draft ? "dragging" : ""}`} data-testid="cast-box" style={pct(box)} onPointerDown={(e) => begin("move", e)}>
            <span className="cast-box-handle" data-testid="cast-box-handle" onPointerDown={(e) => begin("resize", e)} />
          </div>
        )}
      </div>
      {hint && (
        <p className="field-note cast-hint" data-testid="cast-hint">
          {hint}
        </p>
      )}
      <div className="cast-tools">
        <button
          type="button"
          className={`secondary small ${photo.framing === "head" ? "active" : ""}`}
          data-testid="cast-framing-head"
          disabled={busy || !photo.box}
          onClick={() => void run(() => setCastBox(photo.photo_id, { framing: "head" }))}
        >
          Head &amp; shoulders
        </button>
        <button
          type="button"
          className={`secondary small ${photo.framing === "body" ? "active" : ""}`}
          data-testid="cast-framing-body"
          disabled={busy || !photo.box}
          onClick={() => void run(() => setCastBox(photo.photo_id, { framing: "body" }))}
        >
          Full body
        </button>
        <button
          type="button"
          className="secondary small"
          data-testid="cast-orientation"
          disabled={busy || !photo.box || photo.framing === "body"}
          title={photo.framing === "body" ? "A full-body crop is always 448×768" : "Switch between the 768×448 and 448×768 crop"}
          onClick={() =>
            void run(() => setCastBox(photo.photo_id, { orientation: orientation === "landscape" ? "portrait" : "landscape" }))
          }
        >
          {orientation === "landscape" ? "768×448" : "448×768"}
        </button>
        <select
          className="ref-role"
          data-testid="cast-view"
          value={viewChoice.value}
          disabled={busy || !photo.box || viewChoice.locked}
          title={viewChoice.title}
          aria-label="View"
          onChange={(e) => void run(() => editCastPhoto(photo.photo_id, { view: e.target.value }))}
        >
          {viewChoice.value === "" && <option value="">View…</option>}
          {viewChoice.options.map(([kind, text]) => (
            <option key={kind} value={kind}>
              {text}
            </option>
          ))}
        </select>
        <button
          type="button"
          className="icon"
          data-testid="cast-remove-photo"
          title="Remove photo"
          aria-label="Remove photo"
          disabled={busy}
          onClick={() => void run(() => removeCastPhoto(photo.photo_id))}
        >
          ×
        </button>
      </div>
      {photo.crop && loraId && (
        <div className="cast-crop-row" data-testid="cast-photo-reference" data-reference={isReference ? "yes" : "no"}>
          {isReference ? (
            <span className="field-note">The reference image of LoRA {loraId}.</span>
          ) : (
            <button
              type="button"
              className="secondary small"
              data-testid="cast-use-as-reference"
              disabled={busy}
              title={`Save this photo with its box as the reference image of LoRA ${loraId}`}
              onClick={() => void run(() => setLoraReference(photo.actor_id, photo.photo_id))}
            >
              Use as LoRA reference
            </button>
          )}
        </div>
      )}
      {photo.crop && (
        <div className="cast-crop-row">
          <img className={`cast-crop ${photo.orientation ?? ""}`} data-testid="cast-crop" src={photo.crop.url} alt="Crop" />
          <span className="field-note">
            Crop {photo.crop.width}×{photo.crop.height}
            {photo.box_origin === "proposed" ? " · proposed" : ""}
          </span>
        </div>
      )}
      {photo.upscale_note && (
        <p className="ref-warning" data-testid="cast-upscaled">
          {photo.upscale_note}
        </p>
      )}
      {photo.portrait && (
        <p className="field-note" data-testid="cast-photo-not-trained">
          {PORTRAIT_NOT_TRAINED}
        </p>
      )}
      {photo.crop && !photo.portrait && (
        <div className="cast-caption">
          <span className="cast-caption-head">
            <span className="cast-trigger-chip" title="Prepended by the trainer">
              {trigger}
            </span>
            <span className="field-note" data-testid="cast-caption-status" data-status={photo.caption_status ?? ""}>
              {captionStatusText(photo.caption_status, photo.caption_origin)}
            </span>
            <button
              type="button"
              className="secondary small"
              data-testid="cast-redraft"
              disabled={busy || photo.caption_status === "queued" || photo.caption_status === "drafting"}
              onClick={() => void run(() => redraftCaption(photo.photo_id))}
            >
              Draft again
            </button>
          </span>
          <textarea
            className="seed-prompt cast-caption-text"
            data-testid="cast-caption"
            rows={2}
            value={caption}
            placeholder={photo.caption_status === "failed" ? "Write the caption" : "The director drafts a caption…"}
            onChange={(e) => {
              dirty.current = true;
              setCaption(e.target.value);
            }}
            onBlur={() => {
              const typed = caption;
              if (typed !== (photo.caption ?? "")) {
                void run(() => editCastPhoto(photo.photo_id, { caption: typed })).then((next) => {
                  if (next !== null) dirty.current = false;
                });
              } else {
                dirty.current = false;
              }
            }}
          />
        </div>
      )}
    </article>
  );
}
