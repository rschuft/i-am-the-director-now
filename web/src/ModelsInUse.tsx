// Settings > Models in use (post-S13 U5, the Owner's requests of 2026-11-24): every model component, the file or
// folder it comes from (relative to the clone), its source, whether the running process has it loaded, the pickers
// for slots with several candidates, LoRA on/off switches, and every refusal, fallback and "move to" note. Post-S13 L7:
// sections Video / Image / Language, each model with its parts and each part's source and path.

import { useEffect, useState } from "react";
import { ApiError, fetchModels, putModelPick, type ModelComponent, type ModelGroup, type ModelsView } from "./api";
import {
  loadedLabel,
  loraDetails,
  pickerChoices,
  pickerFallback,
  sourceLabel,
  switchLabel,
  useNotes,
  useStateLabel,
  useTitle,
} from "./modelRules";

function message(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}

export function ModelsInUseSection() {
  const [view, setView] = useState<ModelsView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let live = true;
    fetchModels()
      .then((r) => live && setView(r.models))
      .catch((err) => live && setError(message(err)))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
  }, []);

  const pick = async (key: string, choice: string | null) => {
    setSaving(true);
    setError(null);
    try {
      const r = await putModelPick(key, choice);
      setView(r.models);
    } catch (err) {
      setError(message(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="settings-section" data-testid="settings-models">
      <h3>Models in use</h3>
      {loading && <p className="field-note">Loading…</p>}
      {!loading && !view && !error && <p className="field-note">Not available in this runtime.</p>}
      {view && (
        <>
          <p className="field-note" data-testid="models-order">
            {view.order}
          </p>
          {view.moves.length > 0 && (
            <div className="models-moves" data-testid="models-moves">
              <strong>In the old folder layout (used as before):</strong>
              <ul>
                {view.moves.map((m) => (
                  <li key={m.from}>
                    <code>{m.from}</code> → move to <code>{m.to}</code>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {view.disabled.length > 0 && (
            <p className="field-note">Ignored by IATDN_DISABLE_OVERRIDES: {view.disabled.join(", ")}.</p>
          )}
          {view.groups.map((g) => (
            <ModelGroupView key={g.id} group={g} saving={saving} onPick={pick} />
          ))}
          {view.unassigned.length > 0 && (
            <p className="field-note">
              Not used: {view.unassigned.map((u) => `${u.slot}: ${u.reason ?? ""}`).join("; ")}
            </p>
          )}
        </>
      )}
      {error && <p className="field-error">{error}</p>}
    </section>
  );
}

function ModelGroupView({
  group,
  saving,
  onPick,
}: {
  group: ModelGroup;
  saving: boolean;
  onPick: (key: string, choice: string | null) => void;
}) {
  return (
    <div className="models-group" data-testid={`models-group-${group.id}`}>
      <h4>{group.title}</h4>
      {group.applies_to && <p className="field-note">A change applies at {group.applies_to}.</p>}
      {group.bundle && (
        <p className={`field-note ${group.bundle.pending ? "models-pending" : ""}`} data-testid={`models-bundle-${group.id}`}>
          {group.bundle.note}
        </p>
      )}
      <ul className="models-list">
        {group.components.map((c) => (
          <ModelRow key={c.id} c={c} saving={saving} onPick={onPick} />
        ))}
      </ul>
    </div>
  );
}

function ModelRow({
  c,
  saving,
  onPick,
}: {
  c: ModelComponent;
  saving: boolean;
  onPick: (key: string, choice: string | null) => void;
}) {
  const loaded = loadedLabel(c);
  const details = loraDetails(c);
  const fallback = c.picker ? pickerFallback(c.picker) : null;
  return (
    <li className={`models-row state-${c.state.replace(/\s+/g, "-")}`} data-testid={`model-${c.id}`}>
      <div className="models-head">
        <strong>{c.label}</strong>
        <span className="pill" data-testid={`model-${c.id}-source`}>
          {sourceLabel(c.source)}
        </span>
        {c.state !== "in use" && <span className="pill pill-edited">{c.state}</span>}
        {loaded && <span className="muted">{loaded}</span>}
      </div>
      {c.path && (
        <code className="models-path" data-testid={`model-${c.id}-path`}>
          {c.path}
        </code>
      )}
      {details && <span className="muted models-details">{details}</span>}
      {c.parts && c.parts.length > 0 && (
        <ul className="models-parts" data-testid={`model-${c.id}-parts`}>
          {c.parts.map((p) => (
            <li key={p.name} data-testid={`model-${c.id}-part-${p.name}`}>
              <span className="muted">{p.name}</span> <span className="pill">{sourceLabel(p.source)}</span>{" "}
              <code className="models-path">{p.path}</code>
            </li>
          ))}
        </ul>
      )}
      {c.picker && (
        <label className="models-picker">
          <span className="muted">Use: </span>
          <select
            data-testid={`model-${c.id}-picker`}
            value={c.picker.selected ?? ""}
            disabled={saving}
            onChange={(e) => onPick(c.picker!.key, e.target.value === "" ? null : e.target.value)}
          >
            {pickerChoices(c.picker).map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
          <span className="muted"> (applies at {c.picker.applies_to})</span>
        </label>
      )}
      {fallback && (
        <p className="field-error" data-testid={`model-${c.id}-fallback`}>
          {fallback}
        </p>
      )}
      {c.switch && (
        <button
          type="button"
          role="switch"
          aria-checked={c.switch.on}
          disabled={saving}
          className={`director-switch small ${c.switch.on ? "on" : "off"}`}
          data-testid={`model-${c.id}-switch`}
          onClick={() => onPick(c.switch!.key, c.switch!.on ? "off" : "on")}
        >
          <span className="switch-track" aria-hidden="true">
            <span className="switch-thumb" />
          </span>
          <span className="switch-label">
            {switchLabel(c)} · applies at {c.switch.applies_to}
          </span>
        </button>
      )}
      {c.uses && c.uses.length > 0 && (
        <div className="lora-uses" data-testid={`model-${c.id}-uses`}>
          <span className="muted">Use for: </span>
          {c.uses.map((u) => (
            <button
              key={u.use}
              type="button"
              role="switch"
              aria-checked={u.on}
              disabled={saving || !u.available}
              title={useTitle(u)}
              className={`use-switch ${u.on ? "on" : "off"}${u.in_use ? " in-use" : ""}`}
              data-testid={`model-${c.id}-use-${u.use}`}
              onClick={() => onPick(u.key, u.on ? "off" : "on")}
            >
              {u.label}: {useStateLabel(u)}
            </button>
          ))}
        </div>
      )}
      {c.uses && useNotes(c.uses).length > 0 && (
        <ul className="models-notes" data-testid={`model-${c.id}-use-notes`}>
          {useNotes(c.uses).map((n) => (
            <li key={n} className="field-note">
              {n}
            </li>
          ))}
        </ul>
      )}
      {c.move_to && (
        <p className="field-note" data-testid={`model-${c.id}-move`}>
          Move to <code>{c.move_to}</code>
        </p>
      )}
      {c.notes.length > 0 && (
        <ul className="models-notes" data-testid={`model-${c.id}-notes`}>
          {c.notes.map((n, i) => (
            <li key={i} className="field-note">
              {n}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}
