// Scene reference images (post-S13 I4): a compact panel under the direction row (never inside it), and
// the optional references of a new scene in the starting-image panel. Each reference is one image with a
// short label and a role; its slot is its position. A change applies from the next segment.

import { useEffect, useMemo, useRef, useState } from "react";
import {
  addReference,
  editReference,
  removeReference,
  reorderReferences,
  replaceReference,
  type DraftReference,
  type ReferenceSlotView,
  type ReferencesView,
} from "./api";
import {
  canAdd,
  labelProblem,
  MAX_LABEL_CHARS,
  MAX_REFERENCES,
  moved,
  roleText,
  statusText,
  summaryText,
  statusLine,
  type ReferenceRole,
} from "./referenceRules";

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
        {slots.length > 0 && (
          <ol className="ref-list">
            {slots.map((slot, index) => (
              <ReferenceItem
                key={slot.ref_id}
                slot={slot}
                others={slots.filter((s) => s.ref_id !== slot.ref_id)}
                first={index === 0}
                last={index === slots.length - 1}
                busy={busy}
                onMove={(delta) => move(index, delta)}
                onRun={run}
              />
            ))}
          </ol>
        )}
        {view.editable && <AddReference slots={slots} busy={busy} onAdd={(file, label, role) => run(() => addReference(file, label, role))} />}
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
  others: ReferenceSlotView[];
  first: boolean;
  last: boolean;
  busy: boolean;
  onMove: (delta: number) => void;
  onRun: (change: () => Promise<unknown>) => Promise<void>;
}

function ReferenceItem({ slot, others, first, last, busy, onMove, onRun }: ItemProps) {
  const [label, setLabel] = useState(slot.label);
  const replaceInput = useRef<HTMLInputElement>(null);
  useEffect(() => setLabel(slot.label), [slot.label]);
  const problem = label !== slot.label ? labelProblem(label, others.map((o) => o.label)) : null;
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
            <option key={role} value={role} disabled={role !== slot.role && !canAdd(others, role)}>
              {roleText(role)}
            </option>
          ))}
        </select>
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
  const problem = label ? labelProblem(label, slots.map((s) => s.label)) : null;
  const fits = canAdd(slots, role);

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
        placeholder="Label, e.g. Anna"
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
        disabled={busy || !file || !label.trim() || problem !== null || !fits}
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
      {!fits && <span className="ref-warning">{role === "background" ? "One background at most." : "Four subjects at most."}</span>}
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
  const urls = useMemo(() => drafts.map((d) => URL.createObjectURL(d.file)), [drafts]);
  useEffect(() => () => urls.forEach((u) => URL.revokeObjectURL(u)), [urls]);
  const update = (index: number, patch: Partial<DraftReference>) =>
    onChange(drafts.map((d, i) => (i === index ? { ...d, ...patch } : d)));

  return (
    <div className="ref-drafts" data-testid="seed-references">
      <div className="ref-drafts-head">
        <span className="ref-drafts-title">References (optional)</span>
        <span className="field-note">
          Up to {MAX_REFERENCES} images that show who is in the scene (and one background), each with a short label. Without
          any, the starting image is reference 1. With Identity hold on (Settings) they condition every render;
          otherwise they describe the scene.
        </span>
      </div>
      {drafts.length > 0 && (
        <ol className="ref-list">
          {drafts.map((draft, index) => {
            const others = drafts.filter((_, j) => j !== index);
            const problem = draft.label ? labelProblem(draft.label, others.map((o) => o.label)) : null;
            return (
              <li key={urls[index]} className="ref-item" data-testid="draft-item" data-slot={index + 1}>
                <span className="ref-thumb">
                  <img src={urls[index]} alt="" />
                  <span className="ref-slot">{index + 1}</span>
                </span>
                <span className="ref-fields">
                  <input
                    className="ref-label"
                    data-testid="draft-label"
                    value={draft.label}
                    maxLength={MAX_LABEL_CHARS}
                    placeholder="Label, e.g. Anna"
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
