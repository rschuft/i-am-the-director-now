// The Cast screen's actor list and one actor's card.

import { useEffect, useRef, useState } from "react";
import {
  addCastPhoto,
  type CastActor,
  type CastView,
  deleteActor,
  editActor,
  fetchCast,
  type IdentityHold,
  prepareImage,
  putLoraStrength,
  type TrainingJob,
} from "./api";
import {
  deleteActorText,
  loraStatusText,
  loraUseText,
  newestFirst,
  sceneUseText,
  SHEET_SETTING,
  SHEET_SETTING_TAB,
  sheetUseText,
  triggerHelp,
  triggerOriginText,
  triggerProblem,
  VIEW_TEXT,
} from "./castRules";
import { settingsHash } from "./settingsTabs";
import { uploadNote, UploadNotes, uploadProblem } from "./UploadNote";
import { LoraReferencePanel } from "./CastLoras";
import { PhotoCard } from "./CastPhoto";
import { SheetPanel } from "./CastSheet";
import { TrainingPanel } from "./CastTraining";
import { ACCEPT } from "./castShared";
import { StrengthInput } from "./StrengthControl";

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

// --- the actor list -------------------------------------------------------------------------------

interface ActorListProps {
  actors: CastActor[];
  training?: TrainingJob | null;
  current: string | null;
  busy: boolean;
  onSelect: (id: string) => void;
  onCreate: (name: string) => Promise<boolean>;
}

export function ActorList({ actors, training, current, busy, onSelect, onCreate }: ActorListProps) {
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

export function ActorEditor({ actor, others, view, busy, run, onDeleted, hasScene, hold }: ActorEditorProps) {
  const [name, setName] = useState(actor.name);
  const [trigger, setTrigger] = useState(actor.trigger);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [uploading, setUploading] = useState<string | null>(null);
  const [reduced, setReduced] = useState<(string | null)[]>([]); // photos reduced before they were sent
  const [problems, setProblems] = useState<(string | null)[]>([]); // files it cannot use (not sent)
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
      const prepared = await prepareImage(list[i], "cast"); // reduced to the size the app keeps
      notes.push(uploadNote(prepared, list[i], list.length > 1));
      setReduced([...notes]);
      if (prepared.error) {
        wrong.push(uploadProblem(prepared, list[i], list.length > 1)); // not sent; the others are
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
              <option value={`bound:${actor.lora_id}`}>
                Bound: {actor.lora_id} · {actor.lora_plain ? "now a video LoRA" : "not loaded"}
              </option>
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
              <span className="field-note" data-testid="cast-delete-question">
                {deleteActorText(actor.name)}
              </span>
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
      {actor.lora_strength && (
        <div className="cast-lora-strength" data-testid="actor-lora-strength-row">
          <StrengthInput
            control={actor.lora_strength}
            testId="actor-lora-strength"
            name={`LoRA ${actor.lora_id ?? ""}`}
            busy={busy}
            onSet={(key, value) =>
              void run(async () => {
                await putLoraStrength(key, value); // kept by actor: a retrained LoRA keeps it
                return fetchCast();
              })
            }
          />
        </div>
      )}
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
        <p data-testid="actor-use-lora">{loraUseText(actor.name, actor.lora_id, actor.lora_loaded, actor.can_join, actor.lora_plain ?? false)}</p>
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
        {/* The add control is the grid's first tile and new photos appear right after it (newest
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
