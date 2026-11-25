// Scene reference images (post-S13 I4): a compact panel under the direction row (never inside it), and
// the optional references of a new scene in the starting-image panel. Each reference is one image with a
// short label and a role; its slot is its position. A change applies from the next segment. Post-S13 I6: a
// subject can be bound to one identity LoRA the launch loaded (its trigger joins that person's description).
// Post-S13 L1a: a subject can be filled from a cast actor (its crops, name, views and LoRA).

import { useEffect, useRef, useState } from "react";
import {
  addActorReference,
  addReference,
  bindReferenceLora,
  editReference,
  removeReference,
  reorderReferences,
  replaceReference,
  type DraftReference,
  type LoraOption,
  type ReferenceSlotView,
  type ReferencesView,
} from "./api";
import {
  canAdd,
  draftKey,
  filledLabels,
  LABEL_HELP,
  labelProblem,
  personChip,
  personKey,
  loraOptionText,
  MAX_LABEL_CHARS,
  MAX_REFERENCES,
  moved,
  roleText,
  statusText,
  summaryText,
  statusLine,
  type ReferenceRole,
} from "./referenceRules";
import { castPickerNote } from "./castRules";
import { useCastActors } from "./castStore";

const ACCEPT = "image/png,image/jpeg,image/webp";

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

// --- the current scene's references ---------------------------------------------------------------

interface PanelProps {
  view: ReferencesView;
  onChanged: () => void; // re-read the scene state (the panel shows what the server holds)
}

export function ReferencePanel({ view, onChanged }: PanelProps) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const slots = view.slots;
  const loras = view.loras ?? [];
  const bindings = loras.length > 0 || slots.some((s) => s.lora);

  const run = async (change: () => Promise<unknown>) => {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      await change();
      onChanged();
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };

  const move = (index: number, delta: number) =>
    run(() => reorderReferences(moved(slots, index, delta).map((s) => s.ref_id)));

  return (
    <details className="references" data-testid="references">
      <summary>
        <span className="references-title">References</span>
        <span className="ref-count" data-testid="references-count">
          {slots.length}/{MAX_REFERENCES}
        </span>
        <span className="ref-summary">{summaryText(slots, view.implicit_label)}</span>
      </summary>
      <div className="ref-body">
        <p className="field-note" data-testid="references-status">
          {statusLine(view.status)}
        </p>
        <p className="field-note" data-testid="references-names">
          Names: {LABEL_HELP}
        </p>
        {bindings && view.lora_note && (
          <p className="field-note" data-testid="lora-note">
            {view.lora_note}
          </p>
        )}
        {slots.length > 0 && (
          <ol className="ref-list">
            {slots.map((slot, index) => (
              <ReferenceItem
                key={slot.ref_id}
                slot={slot}
                chip={personChip(slots, index)}
                others={slots.filter((s) => s.ref_id !== slot.ref_id)}
                first={index === 0}
                last={index === slots.length - 1}
                busy={busy}
                loras={loras}
                onMove={(delta) => move(index, delta)}
                onRun={run}
              />
            ))}
          </ol>
        )}
        {view.editable && <AddReference slots={slots} busy={busy} onAdd={(file, label, role) => run(() => addReference(file, label, role))} />}
        {view.editable && (
          <AddActor slots={slots} busy={busy} onAdd={(actorId) => run(() => addActorReference(actorId))} />
        )}
        {error && (
          <p className="field-error" data-testid="references-error">
            {error}
          </p>
        )}
      </div>
    </details>
  );
}

interface ItemProps {
  slot: ReferenceSlotView;
  chip: string | null; // post-S13 U3: "2 photos of Anna" for a person with several photos
  others: ReferenceSlotView[];
  first: boolean;
  last: boolean;
  busy: boolean;
  loras: LoraOption[];
  onMove: (delta: number) => void;
  onRun: (change: () => Promise<unknown>) => Promise<void>;
}

function ReferenceItem({ slot, chip, others, first, last, busy, loras, onMove, onRun }: ItemProps) {
  const [label, setLabel] = useState(slot.label);
  const replaceInput = useRef<HTMLInputElement>(null);
  useEffect(() => setLabel(slot.label), [slot.label]);
  // Post-S13 U3: blank is fine (the server names it again) and so is another photo's name (the same person).
  const problem = label !== slot.label ? labelProblem(label, slot.role, others) : null;
  const warning = statusText(slot.status);
  const roleOptions: ReferenceRole[] = ["subject", "background"];

  const saveLabel = () => {
    if (label === slot.label) return;
    if (problem) {
      setLabel(slot.label);
      return;
    }
    void onRun(() => editReference(slot.ref_id, { label }));
  };

  return (
    <li className={`ref-item status-${slot.status}`} data-testid="ref-item" data-slot={slot.slot} data-role={slot.role}>
      <span className="ref-thumb">
        {slot.url ? <img src={slot.url} alt="" /> : <span className="ref-missing">missing</span>}
        <span className="ref-slot" aria-label={`Slot ${slot.slot}`}>
          {slot.slot}
        </span>
      </span>
      <span className="ref-fields">
        <input
          className="ref-label"
          data-testid="ref-label"
          value={label}
          maxLength={MAX_LABEL_CHARS}
          placeholder="Name (optional)"
          title={LABEL_HELP}
          aria-label={`Label of reference ${slot.slot}`}
          onChange={(e) => setLabel(e.target.value)}
          onBlur={saveLabel}
          onKeyDown={(e) => {
            if (e.key === "Enter") (e.target as HTMLInputElement).blur();
            if (e.key === "Escape") setLabel(slot.label);
          }}
        />
        <select
          className="ref-role"
          data-testid="ref-role"
          value={slot.role}
          aria-label={`Role of reference ${slot.slot}`}
          disabled={busy}
          onChange={(e) => void onRun(() => editReference(slot.ref_id, { role: e.target.value }))}
        >
          {roleOptions.map((role) => (
            <option key={role} value={role} disabled={role !== slot.role && !canAdd(others, role, slot.label)}>
              {roleText(role)}
            </option>
          ))}
        </select>
        {slot.role === "subject" && (loras.length > 0 || slot.lora) && (
          <LoraChoice slot={slot} others={others} loras={loras} busy={busy} onRun={onRun} />
        )}
        {chip && (
          <span className="pill" data-testid="ref-person" title="The same name: one person with several photos">
            {chip}
          </span>
        )}
        {slot.actor_id && (
          <span className="pill" data-testid="ref-cast" title="Filled from the cast: the actor's photos, views and LoRA">
            cast{slot.views && slot.views.length > 0 ? ` · ${slot.views.length} views` : ""}
          </span>
        )}
        {warning && <span className="ref-warning">{warning}</span>}
        {problem && <span className="ref-warning">{problem}</span>}
      </span>
      <span className="ref-actions">
        <button type="button" className="icon" title="Move earlier" aria-label="Move earlier" disabled={busy || first} onClick={() => onMove(-1)}>
          ←
        </button>
        <button type="button" className="icon" title="Move later" aria-label="Move later" disabled={busy || last} onClick={() => onMove(1)}>
          →
        </button>
        <input
          ref={replaceInput}
          type="file"
          accept={ACCEPT}
          className="visually-hidden"
          data-testid="ref-replace-file"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) void onRun(() => replaceReference(slot.ref_id, file));
          }}
        />
        <button type="button" className="icon" title="Replace image" aria-label="Replace image" disabled={busy} onClick={() => replaceInput.current?.click()}>
          ⟳
        </button>
        <button
          type="button"
          className="icon"
          data-testid="ref-remove"
          title="Remove"
          aria-label="Remove reference"
          disabled={busy}
          onClick={() => void onRun(() => removeReference(slot.ref_id))}
        >
          ×
        </button>
      </span>
    </li>
  );
}

interface LoraChoiceProps {
  slot: ReferenceSlotView;
  others: ReferenceSlotView[];
  loras: LoraOption[];
  busy: boolean;
  onRun: (change: () => Promise<unknown>) => Promise<void>;
}

// The subject's identity LoRA (post-S13 I6): none, or one loaded LoRA not bound to another subject.
function LoraChoice({ slot, others, loras, busy, onRun }: LoraChoiceProps) {
  const binding = slot.lora ?? null;
  const unavailable = binding?.status === "unavailable";
  return (
    <>
      <span className="ref-lora-caption">Identity LoRA</span>
      <select
        className="ref-role ref-lora"
        data-testid="ref-lora"
        value={binding?.id ?? ""}
        aria-label={`Identity LoRA of reference ${slot.slot}`}
        title="Identity LoRA: its trigger joins this person's description from the next segment (director on)"
        disabled={busy}
        onChange={(e) => void onRun(() => bindReferenceLora(slot.ref_id, e.target.value || null))}
      >
        <option value="">None</option>
        {unavailable && binding && <option value={binding.id}>{binding.id} · not loaded</option>}
        {loras.map((lora) => {
          const owner = others.find((o) => o.lora?.id === lora.id && personKey(o.label) !== personKey(slot.label));
          return (
            <option key={lora.id} value={lora.id} disabled={owner !== undefined}>
              {loraOptionText(lora, owner?.label ?? null)}
            </option>
          );
        })}
      </select>
      {unavailable && binding && (
        <span className="ref-warning" data-testid="ref-lora-unavailable">
          LoRA {binding.id} is not loaded in this launch: renders continue without it and its trigger is not added.
        </span>
      )}
      {binding?.status === "bound" && !binding.trigger && (
        <span className="field-note">No trigger: the binding only labels {slot.label}.</span>
      )}
    </>
  );
}

// --- cast actors (post-S13 L1a) ---------------------------------------------------------------------

/** The cast's actors that can fill a subject now (a cropped photo, not in the set yet), read from the server. */
interface AddActorProps {
  slots: { label: string; role: ReferenceRole; actor_id?: string | null }[];
  busy: boolean;
  onAdd: (actorId: string) => Promise<void>;
}

function AddActor({ slots, busy, onAdd }: AddActorProps) {
  const cast = useCastActors(); // post-S13 C2e: the shared, current cast
  const actors = cast.filter((a) => a.ready > 0);
  const [choice, setChoice] = useState("");
  const free = actors.filter((a) => !slots.some((s) => s.actor_id === a.actor_id));
  const note = castPickerNote(cast.length, actors.length);
  if (cast.length === 0 || slots.length >= MAX_REFERENCES) return null;
  if (note) {
    return (
      <p className="field-note" data-testid="ref-add-actor-note">
        {note}
      </p>
    );
  }
  return (
    <div className="ref-add" data-testid="ref-add-actor">
      <select className="ref-role ref-lora" value={choice} aria-label="Actor from the cast" data-testid="ref-actor" onChange={(e) => setChoice(e.target.value)}>
        <option value="">Actor from the cast…</option>
        {free.map((a) => (
          <option key={a.actor_id} value={a.actor_id} disabled={!canAdd(slots, "subject")}>
            {a.name}
            {a.lora_id ? ` · LoRA ${a.lora_id}` : ""}
          </option>
        ))}
      </select>
      <button
        type="button"
        className="primary small"
        data-testid="ref-actor-submit"
        disabled={busy || !choice || !canAdd(slots, "subject")}
        onClick={async () => {
          await onAdd(choice);
          setChoice("");
        }}
      >
        Add actor
      </button>
      <span className="field-note">Fills a subject from the actor's photos and binds the actor's LoRA.</span>
    </div>
  );
}

/** The cast actors a new scene starts with (sent with the starting image, after the reference images). */
export function DraftActors({ chosen, drafts, onChange }: { chosen: string[]; drafts: DraftReference[]; onChange: (ids: string[]) => void }) {
  const cast = useCastActors(); // post-S13 C2e: the shared, current cast (an actor made meanwhile shows up)
  const actors = cast.filter((a) => a.ready > 0);
  if (cast.length === 0) return null;
  const set = [...drafts, ...chosen.map(() => ({ label: "", role: "subject" as ReferenceRole }))];
  const full = set.length >= MAX_REFERENCES || !canAdd(set, "subject");
  const note = castPickerNote(cast.length, actors.length);
  return (
    <div className="ref-add cast-draft" data-testid="seed-actors">
      <span className="ref-drafts-title">Cast</span>
      {note && (
        <span className="field-note" data-testid="seed-actors-note">
          {note}
        </span>
      )}
      {actors.map((a) => {
        const on = chosen.includes(a.actor_id);
        return (
          <button
            key={a.actor_id}
            type="button"
            className={`secondary small ${on ? "active" : ""}`}
            aria-pressed={on}
            data-testid="seed-actor"
            disabled={!on && full}
            onClick={() => onChange(on ? chosen.filter((id) => id !== a.actor_id) : [...chosen, a.actor_id])}
          >
            {a.name}
          </button>
        );
      })}
    </div>
  );
}

interface AddProps {
  slots: { label: string; role: ReferenceRole }[];
  busy: boolean;
  onAdd: (file: File, label: string, role: ReferenceRole) => Promise<void>;
}

function AddReference({ slots, busy, onAdd }: AddProps) {
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [label, setLabel] = useState("");
  const [role, setRole] = useState<ReferenceRole>(canAdd(slots, "subject") ? "subject" : "background");
  const full = slots.length >= MAX_REFERENCES;
  const problem = labelProblem(label, role, slots);
  const fits = canAdd(slots, role, label);
  const named = filledLabels([...slots, { label, role }]).at(-1) ?? "";

  if (full) return <p className="field-note">All {MAX_REFERENCES} reference slots are in use.</p>;
  return (
    <div className="ref-add" data-testid="ref-add">
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        className="visually-hidden"
        data-testid="ref-add-file"
        onChange={(e) => setFile(e.target.files?.[0] ?? null)}
      />
      <button type="button" className="secondary small" onClick={() => input.current?.click()}>
        {file ? "Change image" : "Choose image"}
      </button>
      <input
        className="ref-label"
        data-testid="ref-add-label"
        value={label}
        maxLength={MAX_LABEL_CHARS}
        placeholder={named}
        title={LABEL_HELP}
        aria-label="Label of the new reference"
        onChange={(e) => setLabel(e.target.value)}
      />
      <select className="ref-role" value={role} aria-label="Role of the new reference" onChange={(e) => setRole(e.target.value as ReferenceRole)}>
        <option value="subject">Subject</option>
        <option value="background">Background</option>
      </select>
      <button
        type="button"
        className="primary small"
        data-testid="ref-add-submit"
        disabled={busy || !file || problem !== null || !fits}
        onClick={async () => {
          if (!file) return;
          await onAdd(file, label, role);
          setFile(null);
          setLabel("");
          if (input.current) input.current.value = "";
        }}
      >
        Add
      </button>
      {file && <span className="seed-file ref-add-name">{file.name}</span>}
      {!fits && (
        <span className="ref-warning">
          {role === "background" ? "One background at most." : "Four people at most: name this photo like one of them."}
        </span>
      )}
      {problem && <span className="ref-warning">{problem}</span>}
    </div>
  );
}

// --- the references of a new scene (sent with the starting image) ----------------------------------

interface DraftProps {
  drafts: DraftReference[];
  onChange: (drafts: DraftReference[]) => void;
}

export function DraftReferences({ drafts, onChange }: DraftProps) {
  const input = useRef<HTMLInputElement>(null);
  const names = filledLabels(drafts); // post-S13 U3: what a blank name becomes
  const update = (index: number, patch: Partial<DraftReference>) =>
    onChange(drafts.map((d, i) => (i === index ? { ...d, ...patch } : d)));

  return (
    <div className="ref-drafts" data-testid="seed-references">
      <div className="ref-drafts-head">
        <span className="ref-drafts-title">References (optional)</span>
        <span className="field-note">
          Up to {MAX_REFERENCES} images that show who is in the scene (and one background). Without any, the starting
          image is reference 1. With Identity hold on (Settings) they condition every render; otherwise they describe
          the scene.
        </span>
        <span className="field-note" data-testid="seed-references-names">
          Names: {LABEL_HELP}
        </span>
      </div>
      {drafts.length > 0 && (
        <ol className="ref-list">
          {drafts.map((draft, index) => {
            const others = drafts.filter((_, j) => j !== index);
            const problem = labelProblem(draft.label, draft.role, others);
            const chip = personChip(drafts, index);
            return (
              <li key={draftKey(draft.file)} className="ref-item" data-testid="draft-item" data-slot={index + 1}>
                <span className="ref-thumb">
                  <DraftThumb file={draft.file} />
                  <span className="ref-slot">{index + 1}</span>
                </span>
                <span className="ref-fields">
                  <input
                    className="ref-label"
                    data-testid="draft-label"
                    value={draft.label}
                    maxLength={MAX_LABEL_CHARS}
                    placeholder={names[index]}
                    title={LABEL_HELP}
                    aria-label={`Label of reference ${index + 1}`}
                    onChange={(e) => update(index, { label: e.target.value })}
                  />
                  <select
                    className="ref-role"
                    value={draft.role}
                    aria-label={`Role of reference ${index + 1}`}
                    onChange={(e) => update(index, { role: e.target.value as ReferenceRole })}
                  >
                    <option value="subject">Subject</option>
                    <option value="background">Background</option>
                  </select>
                  {chip && (
                    <span className="pill" data-testid="draft-person" title="The same name: one person with several photos">
                      {chip}
                    </span>
                  )}
                  {problem && <span className="ref-warning">{problem}</span>}
                </span>
                <span className="ref-actions">
                  <button type="button" className="icon" aria-label="Move earlier" disabled={index === 0} onClick={() => onChange(moved(drafts, index, -1))}>
                    ←
                  </button>
                  <button
                    type="button"
                    className="icon"
                    aria-label="Move later"
                    disabled={index === drafts.length - 1}
                    onClick={() => onChange(moved(drafts, index, 1))}
                  >
                    →
                  </button>
                  <button type="button" className="icon" aria-label="Remove reference" onClick={() => onChange(drafts.filter((_, j) => j !== index))}>
                    ×
                  </button>
                </span>
              </li>
            );
          })}
        </ol>
      )}
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        multiple
        className="visually-hidden"
        data-testid="seed-reference-files"
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          e.target.value = "";
          const added: DraftReference[] = [];
          for (const file of files) {
            const set = [...drafts, ...added];
            const role: ReferenceRole = canAdd(set, "subject") ? "subject" : "background";
            if (set.length >= MAX_REFERENCES || !canAdd(set, role)) break;
            added.push({ file, label: "", role });
          }
          onChange([...drafts, ...added]);
        }}
      />
      {drafts.length < MAX_REFERENCES && (
        <button type="button" className="secondary small" data-testid="seed-add-reference" onClick={() => input.current?.click()}>
          Add reference image
        </button>
      )}
    </div>
  );
}

// Post-S13 U2: one object URL per draft image, made when its row mounts and revoked when the row goes (or the
// panel closes); typing a label, moving the row or changing its role keeps it.
function DraftThumb({ file }: { file: File }) {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    const made = URL.createObjectURL(file);
    setUrl(made);
    return () => URL.revokeObjectURL(made);
  }, [file]);
  return url ? <img src={url} alt="" /> : null;
}
