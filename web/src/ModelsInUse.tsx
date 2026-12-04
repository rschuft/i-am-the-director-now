// Settings > Models in use (the Owner's requests of 2026-11-24): every model component, the file or
// folder it comes from (relative to the clone), its source, whether the running process has it loaded, the pickers
// for slots with several candidates, LoRA on/off switches, and every refusal, fallback and "move to" note:
// sections Video / Image / Language, each model with its parts and each part's source and path.
// (the Owner's request of 2026-11-25: "the models section is huge and needs to be broken down a bit"): a
// sub-tab per model group the API returns (remembered in this browser; "#settings/models/<group>" links), compact rows
// (name, source, state, picker; anything that needs attention) with the rest behind a per-row "Details" disclosure,
// each model's LoRAs under it, and the group-wide notes in a collapsed "How models are chosen" (modelGroups.ts).
// (the Owner's report of 2026-11-25: "Language model and director model both list and seem to show the same
// model override"): one row per model, marked with what uses it; the files of the model in use are its part rows (each
// with its picker, loaded state and notes), never a second listing.

import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import {
  downloadOptionalModel,
  fetchModels,
  putLoraStrength,
  putModelPick,
  type ModelComponent,
  type ModelGroup,
  type ModelsView,
} from "./api";
import { errorText } from "./errorWords";
import {
  activeGroup,
  arrangeGroup,
  attentionLines,
  detailNotes,
  groupAttentionLines,
  groupHint,
  groupIds,
  groupLabel,
  groupNeedsAttention,
  hasDetails,
  loraName,
  nextGroup,
  notesWarnings,
  rememberGroup,
  rememberedGroup,
} from "./modelGroups";
import {
  loadedLabel,
  loraDetails,
  pickerChoices,
  pickerFallback,
  sourceLabel,
  switchLabel,
  usedByLabel,
  useNotes,
  useStateLabel,
  useTitle,
} from "./modelRules";
import { DOWNLOAD_DONE_EVENT, useModelsGate } from "./ModelsGate";
import { StrengthInput } from "./StrengthControl";
import { VideoChoicesView } from "./VideoChoices";

function browserStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

type OnPick = (key: string, choice: string | null) => void | Promise<boolean>;
type OnStrength = (key: string, value: number | null) => void; // W12: a LoRA's strength (null: Reset)

export function ModelsInUseSection({ group: linked = null }: { group?: string | null }) {
  const [view, setView] = useState<ModelsView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [loading, setLoading] = useState(true);
  const [wanted, setWanted] = useState<string | null>(() => linked ?? rememberedGroup(browserStorage()));
  const tabRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  useEffect(() => {
    if (linked) setWanted(linked); // a link followed while the window is open
  }, [linked]);

  useEffect(() => {
    let live = true;
    const load = () =>
      fetchModels()
        .then((r) => live && setView(r.models))
        .catch((err) => live && setError(errorText(err)))
        .finally(() => live && setLoading(false));
    void load();
    // A finished download (an optional file asked for here): its part's picker now offers it.
    const done = () => void load();
    window.addEventListener(DOWNLOAD_DONE_EVENT, done);
    return () => {
      live = false;
      window.removeEventListener(DOWNLOAD_DONE_EVENT, done);
    };
  }, []);

  const ids = groupIds(view);
  const active = activeGroup(ids, wanted);
  useEffect(() => {
    if (active) rememberGroup(browserStorage(), active);
  }, [active]);

  const pick = async (key: string, choice: string | null): Promise<boolean> => {
    setSaving(true);
    setError(null);
    try {
      const r = await putModelPick(key, choice);
      setView(r.models);
      return true;
    } catch (err) {
      setError(errorText(err));
      return false;
    } finally {
      setSaving(false);
    }
  };

  const strength = async (key: string, value: number | null) => {
    setSaving(true);
    setError(null);
    try {
      const r = await putLoraStrength(key, value);
      setView(r.models);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSaving(false);
    }
  };

  const onGroupKey = (event: KeyboardEvent<HTMLDivElement>) => {
    const next = nextGroup(ids, active, event.key);
    if (!next) return;
    event.preventDefault();
    event.stopPropagation();
    setWanted(next);
    tabRefs.current[next]?.focus();
  };

  const shown = view?.groups.find((g) => g.id === active) ?? null;
  return (
    <section className="settings-section" data-testid="settings-models">
      <h3>Models in use</h3>
      {loading && <p className="field-note">Loading…</p>}
      {!loading && !view && !error && <p className="field-note">Not available in this runtime.</p>}
      {view && (
        <>
          <ModelsWarnings view={view} />
          <div
            className="models-tabs"
            role="tablist"
            aria-label="Model groups"
            data-testid="models-groups"
            onKeyDown={onGroupKey}
          >
            {view.groups.map((g) => {
              const on = g.id === active;
              const attention = groupNeedsAttention(g);
              const hint = groupHint(g);
              return (
                <button
                  key={g.id}
                  ref={(el) => {
                    tabRefs.current[g.id] = el;
                  }}
                  type="button"
                  role="tab"
                  id={`models-tab-${g.id}`}
                  aria-selected={on}
                  aria-controls={`models-panel-${g.id}`}
                  tabIndex={on ? 0 : -1}
                  className={`models-tab ${on ? "on" : ""}`}
                  data-testid={`models-tab-${g.id}`}
                  data-group={g.id}
                  data-attention={attention ? "true" : undefined}
                  title={[hint, attention ? "something here needs your attention" : null].filter(Boolean).join(" · ") || undefined}
                  onClick={() => setWanted(g.id)}
                >
                  {groupLabel(g)}
                  {attention && (
                    <span className="models-attention" aria-hidden="true">
                      !
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          {shown && (
            <div
              className="models-panel"
              role="tabpanel"
              id={`models-panel-${shown.id}`}
              aria-labelledby={`models-tab-${shown.id}`}
              data-testid="models-panel"
              data-group={shown.id}
            >
              <ModelGroupView
                key={shown.id}
                group={shown}
                saving={saving}
                onPick={pick}
                onStrength={strength}
                notes={<ModelsNotes view={view} />}
              />
            </div>
          )}
        </>
      )}
      {error && <p className="field-error">{error}</p>}
    </section>
  );
}

/** The short warning lines above the sub-tabs (old-layout folders, unused entries): they need attention. */
function ModelsWarnings({ view }: { view: ModelsView }) {
  const warnings = notesWarnings(view);
  if (warnings.length === 0) return null;
  return (
    <div className="models-notes-top">
      {warnings.map((w) => (
        <p key={w} className="field-note models-warning" data-testid="models-warning">
          {w}
        </p>
      ))}
    </div>
  );
}

/** The group-wide lists and rules in a collapsed "How models are chosen" (W39: inside each panel; the Video tab's under
 * "More"). */
function ModelsNotes({ view }: { view: ModelsView }) {
  return (
    <div className="models-notes-top">
      <details className="models-more models-about" data-testid="models-about">
        <summary>How models are chosen</summary>
        <p className="field-note" data-testid="models-order">
          {view.order}
        </p>
        {view.disabled.length > 0 && (
          <p className="field-note" data-testid="models-disabled">
            Ignored by IATDN_DISABLE_OVERRIDES: {view.disabled.join(", ")}.
          </p>
        )}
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
        {view.unassigned.length > 0 && (
          <p className="field-note" data-testid="models-unassigned">
            Not used: {view.unassigned.map((u) => `${u.slot}: ${u.reason ?? ""}`).join("; ")}
          </p>
        )}
      </details>
    </div>
  );
}

const PICTURE_ROLE = "actor picture"; // W87: an actor's picture LoRA row (models_in_use.PICTURE_ROLE)

/** One group's panel (exported for the tab-mark invariant test: its tab is marked iff this shows something red). */
export function ModelGroupView({
  group,
  saving,
  onPick,
  onStrength,
  notes = null,
}: {
  group: ModelGroup;
  saving: boolean;
  onPick: OnPick;
  onStrength?: OnStrength;
  notes?: ReactNode; // "How models are chosen"
}) {
  const attention = groupAttentionLines(group);
  const attentionList = attention.length > 0 && (
    <ul className="models-notes models-attention-notes" data-testid={`models-group-${group.id}-attention`}>
      {attention.map((n, i) => (
        <li key={i} className="field-error">
          {n}
        </li>
      ))}
    </ul>
  );
  if (group.video) {
    // W39: the video model's choices first; everything else under "More".
    const video = group.video;
    const inChoices = (c: ModelComponent) =>
      c.role === "video" || c.id.startsWith("download:");
    const actors = group.components.filter((c) => c.role === "actor identity");
    const rest = { ...group, components: group.components.filter((c) => !inChoices(c) && c.role !== "actor identity") };
    const offer = group.components.find((c) => c.id.startsWith("download:") && c.download);
    const hidden = new Set(["transformer", "text_encoder", "video-model"]);
    return (
      <div className="models-group" data-testid={`models-group-${group.id}`}>
        {attentionList}
        <VideoChoicesView
          video={video}
          saving={saving}
          onPick={async (key, choice) => (await onPick(key, choice)) !== false}
          onStrength={onStrength}
          download={offer && <OptionalFile c={offer} />}
        />
        {actors.length > 0 && (
          <div className="models-loose" data-testid="models-video-actor-loras">
            <h4 className="models-sub-title">Actor LoRAs</h4>
            <ul className="models-loras">
              {actors.map((l) => (
                <LoraRow
                  key={l.id}
                  c={l}
                  name={loraName(l)}
                  saving={saving}
                  onPick={onPick}
                  onStrength={onStrength}
                  compact={false}
                />
              ))}
            </ul>
            {video.loras.length === 0 && ( // #76: else the model file's LoRAs above say it, once for the tab
              <p className="field-note" data-testid="models-video-actor-loras-note">
                {video.strength_note}
              </p>
            )}
          </div>
        )}
        <details className="models-more video-more" data-testid="models-video-more">
          <summary>More</summary>
          <div className="models-more-body">
            <GroupBody group={rest} saving={saving} onPick={onPick} onStrength={onStrength} hidden={hidden} withApplies={false} note={strengthNote(rest)} />
            {notes}
          </div>
        </details>
      </div>
    );
  }
  // W87: the actors' picture LoRAs under their own heading in the Image group (each with its actor's strength).
  const pictures = group.actor_pictures ? group.components.filter((c) => c.role === PICTURE_ROLE) : [];
  const body = group.actor_pictures ? { ...group, components: group.components.filter((c) => c.role !== PICTURE_ROLE) } : group;
  const note = strengthNote(group); // #76: once for the tab, after every strength field (the actors' picture LoRAs too)
  return (
    <div className="models-group" data-testid={`models-group-${group.id}`}>
      {attentionList}
      <GroupBody group={body} saving={saving} onPick={onPick} onStrength={onStrength} hidden={new Set()} withApplies note={null} />
      {group.actor_pictures && (
        <div className="models-loose" data-testid={`models-group-${group.id}-actor-pictures`}>
          <h4 className="models-sub-title">{group.actor_pictures.title}</h4>
          <p className="field-note" data-testid={`models-group-${group.id}-actor-pictures-note`}>
            {group.actor_pictures.note}
          </p>
          {pictures.length > 0 && (
            <ul className="models-loras">
              {pictures.map((l) => (
                <LoraRow
                  key={l.id}
                  c={l}
                  name={l.label}
                  saving={saving}
                  onPick={onPick}
                  onStrength={onStrength}
                  compact={false}
                />
              ))}
            </ul>
          )}
        </div>
      )}
      {note && <StrengthNote groupId={group.id} note={note} />}
      {notes}
    </div>
  );
}

function StrengthNote({ groupId, note }: { groupId: string; note: string }) {
  return (
    <p className="field-note" data-testid={`models-group-${groupId}-strength-note`}>
      {note}
    </p>
  );
}

/** W39: what a strength change means, said once per panel (the first LoRA strength's note). */
function strengthNote(group: Pick<ModelGroup, "components">): string | null {
  return group.components.find((c) => c.strength_control)?.strength_control?.note ?? null;
}

/** A group's status line, model ids, rows (each LoRA under its model) and, when given, the strength note once. */
function GroupBody({
  group,
  saving,
  onPick,
  onStrength,
  hidden,
  withApplies,
  note,
}: {
  group: ModelGroup;
  saving: boolean;
  onPick: OnPick;
  onStrength?: OnStrength;
  hidden: Set<string>; // pickers shown above (the Video tab's choices)
  withApplies: boolean;
  note: string | null; // #76: null where the caller says it once after more rows (the Image tab's actors')
}) {
  const layout = arrangeGroup(group);
  const hint = groupHint(group);
  return (
    <>
      {(hint || (withApplies && group.applies_to) || group.bundle) && (
        <p className="field-note models-group-status">
          {hint && <span>{hint.charAt(0).toUpperCase() + hint.slice(1)}. </span>}
          {withApplies && group.applies_to && <span>Changes apply from {group.applies_to}. </span>}
          {group.bundle && (
            <span className={group.bundle.pending ? "models-pending" : ""} data-testid={`models-bundle-${group.id}`}>
              {group.bundle.note}
            </span>
          )}
        </p>
      )}
      {group.bundle && (
        <details className="models-more models-bundle-ids" data-testid={`models-bundle-${group.id}-ids`}>
          <summary>Model ids</summary>
          <p className="field-note">
            Planned: {group.bundle.planned}
            {group.bundle.loaded && group.bundle.loaded !== group.bundle.planned ? ` · loaded now: ${group.bundle.loaded}` : ""}
          </p>
        </details>
      )}
      <ul className="models-list">
        {layout.rows.map((r) => (
          <ModelRow
            key={r.component.id}
            c={r.component}
            parts={r.parts}
            loras={r.loras}
            saving={saving}
            onPick={onPick}
            onStrength={onStrength}
            hidden={hidden}
          />
        ))}
      </ul>
      {layout.loose.length > 0 && (
        <div className="models-loose" data-testid={`models-group-${group.id}-loose`}>
          <h4 className="models-sub-title">LoRAs of a model not shown here</h4>
          <ul className="models-loras">
            {layout.loose.map((l) => (
              <LoraRow key={l.id} c={l} name={l.label} saving={saving} onPick={onPick} onStrength={onStrength} />
            ))}
          </ul>
        </div>
      )}
      {note && <StrengthNote groupId={group.id} note={note} />}
    </>
  );
}

function Picker({
  c,
  saving,
  onPick,
  hidden,
}: {
  c: ModelComponent;
  saving: boolean;
  onPick: OnPick;
  hidden?: Set<string>;
}) {
  if (!c.picker || hidden?.has(c.picker.key)) return null;
  const picker = c.picker;
  return (
    <label className="models-picker">
      <span className="muted">Use: </span>
      <select
        data-testid={`model-${c.id}-picker`}
        value={picker.selected ?? ""}
        disabled={saving}
        title={`A change applies at ${picker.applies_to}.`}
        onChange={(e) => void onPick(picker.key, e.target.value === "" ? null : e.target.value)}
      >
        {pickerChoices(picker).map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

/** What needs the user's attention: a pick that fell back, a refusal, a missing model. Never behind the disclosure. */
function Attention({ c }: { c: ModelComponent }) {
  const fallback = c.picker ? pickerFallback(c.picker) : null;
  const lines = attentionLines(c);
  return (
    <>
      {fallback && (
        <p className="field-error" data-testid={`model-${c.id}-fallback`}>
          {fallback}
        </p>
      )}
      {lines.length > 0 && (
        <ul className="models-notes models-attention-notes" data-testid={`model-${c.id}-attention`}>
          {lines.map((n, i) => (
            <li key={i} className="field-error">
              {n}
            </li>
          ))}
        </ul>
      )}
    </>
  );
}

/** The per-row "Details": paths, parts, the loaded file when it differs, LoRA details, notes, the move. */
function Details({ c }: { c: ModelComponent }) {
  if (!hasDetails(c)) return null;
  const details = loraDetails(c);
  const notes = detailNotes(c);
  const uses = c.uses ? useNotes(c.uses) : [];
  return (
    <details className="models-more" data-testid={`model-${c.id}-details`}>
      <summary>Details</summary>
      <div className="models-more-body">
        {c.path && (
          <code className="models-path" data-testid={`model-${c.id}-path`}>
            {c.path}
          </code>
        )}
        {c.loaded_path && (
          <span className="muted" data-testid={`model-${c.id}-loaded-now`}>
            Loaded now: <code className="models-path">{c.loaded_path}</code>
          </span>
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
        {uses.length > 0 && (
          <ul className="models-notes" data-testid={`model-${c.id}-use-notes`}>
            {uses.map((n) => (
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
        {notes.length > 0 && (
          <ul className="models-notes" data-testid={`model-${c.id}-notes`}>
            {notes.map((n, i) => (
              <li key={i} className="field-note">
                {n}
              </li>
            ))}
          </ul>
        )}
      </div>
    </details>
  );
}

function StatePills({ c }: { c: ModelComponent }) {
  const loaded = loadedLabel(c);
  const usedBy = usedByLabel(c);
  return (
    <>
      <span className="pill" data-testid={`model-${c.id}-source`}>
        {sourceLabel(c.source)}
      </span>
      <span
        className={`pill models-state ${c.state === "in use" ? "pill-in-use" : "pill-edited"}`}
        data-testid={`model-${c.id}-state`}
      >
        {c.state}
      </span>
      {usedBy && (
        <span className="pill pill-in-use models-used-by" data-testid={`model-${c.id}-used-by`}>
          {usedBy}
        </span>
      )}
      {loaded && (
        <span className="muted" data-testid={`model-${c.id}-loaded`}>
          {loaded}
        </span>
      )}
    </>
  );
}

function ModelRow({
  c,
  parts,
  loras,
  saving,
  onPick,
  onStrength,
  hidden,
}: {
  c: ModelComponent;
  parts: ModelComponent[];
  loras: ModelComponent[];
  saving: boolean;
  onPick: OnPick;
  onStrength?: OnStrength;
  hidden?: Set<string>;
}) {
  return (
    <li className={`models-row state-${c.state.replace(/\s+/g, "-")}`} data-testid={`model-${c.id}`}>
      <div className="models-head">
        <strong>{c.label}</strong>
        <StatePills c={c} />
        <Picker c={c} saving={saving} onPick={onPick} hidden={hidden} />
        <DownloadOffer c={c} />
      </div>
      <Attention c={c} />
      <Details c={c} />
      {parts.length > 0 && (
        <ul className="models-loras models-part-rows" data-testid={`model-${c.id}-part-rows`} aria-label={`Parts of ${c.label}`}>
          {parts.map((p) => (
            <PartRow key={p.id} c={p} saving={saving} onPick={onPick} hidden={hidden} />
          ))}
        </ul>
      )}
      {loras.length > 0 && (
        <ul className="models-loras" data-testid={`model-${c.id}-loras`} aria-label={`LoRAs of ${c.label}`}>
          {loras.map((l) => (
            <LoraRow key={l.id} c={l} name={loraName(l)} saving={saving} onPick={onPick} onStrength={onStrength} />
          ))}
        </ul>
      )}
    </li>
  );
}

/** A part file under its model, on one line: its part name, source, state, loaded state and picker; what
 * needs attention visible; its path, the file loaded instead and its notes behind its "Details". */
function PartRow({
  c,
  saving,
  onPick,
  hidden,
}: {
  c: ModelComponent;
  saving: boolean;
  onPick: OnPick;
  hidden?: Set<string>;
}) {
  return (
    <li className={`models-lora models-part state-${c.state.replace(/\s+/g, "-")}`} data-testid={`model-${c.id}`}>
      <div className="models-head">
        <span className="models-lora-name">{c.label}</span>
        <StatePills c={c} />
        <Picker c={c} saving={saving} onPick={onPick} hidden={hidden} />
        <DownloadOffer c={c} />
      </div>
      <Attention c={c} />
      <Details c={c} />
    </li>
  );
}

/** W39: the optional file's offer under the Model file dropdown: its name, size and Download. */
function OptionalFile({ c }: { c: ModelComponent }) {
  return (
    <div className="video-download" data-testid={`model-${c.id}`}>
      <span>{c.label}</span> <span className="muted">{c.notes[0]}</span> <DownloadOffer c={c} />
    </div>
  );
}

/** S14: Download for an optional file not downloaded yet: the one download question (its size, the free space, the
 * sign-in it needs), then the download bar; the panel reloads when it is done. */
function DownloadOffer({ c }: { c: ModelComponent }) {
  const gate = useModelsGate();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const offer = c.download;
  if (!offer) return null;
  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      await gate((download) => downloadOptionalModel(offer.model, download));
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <button type="button" className="secondary" data-testid={`model-${c.id}-download`} disabled={busy} onClick={start}>
        Download ({offer.size_text})
      </button>
      {error && (
        <span className="field-error" data-testid={`model-${c.id}-download-error`}>
          {error}
        </span>
      )}
    </>
  );
}

/** A LoRA under its model, on one line: its name, source, state, its picker, its switch or its switches per use. */
function LoraRow({
  c,
  name,
  saving,
  onPick,
  onStrength,
  compact = true,
}: {
  c: ModelComponent;
  name: string;
  saving: boolean;
  onPick: OnPick;
  onStrength?: OnStrength;
  compact?: boolean; // W39: the strength without its source word (actor rows: false, they show it)
}) {
  // W39, #76: never the strength's note in a row: its panel says it once.
  return (
    <li className={`models-lora state-${c.state.replace(/\s+/g, "-")}`} data-testid={`model-${c.id}`}>
      <div className="models-head">
        <span className="models-lora-name" title={c.label}>
          {name}
        </span>
        <StatePills c={c} />
        <Picker c={c} saving={saving} onPick={onPick} />
        {c.switch && (
          <button
            type="button"
            role="switch"
            aria-checked={c.switch.on}
            disabled={saving}
            className={`director-switch small ${c.switch.on ? "on" : "off"}`}
            data-testid={`model-${c.id}-switch`}
            title={`A change applies at ${c.switch.applies_to}.`}
            onClick={() => void onPick(c.switch!.key, c.switch!.on ? "off" : "on")}
          >
            <span className="switch-track" aria-hidden="true">
              <span className="switch-thumb" />
            </span>
            <span className="switch-label">{switchLabel(c)}</span>
          </button>
        )}
        {c.uses && c.uses.length > 0 && (
          <span className="lora-uses" data-testid={`model-${c.id}-uses`}>
            {c.uses.map((u) => (
              <button
                key={u.use}
                type="button"
                role="switch"
                aria-checked={u.on}
                disabled={saving}
                title={useTitle(u)}
                className={`use-switch ${u.on ? "on" : "off"}${u.in_use ? " in-use" : ""}`}
                data-testid={`model-${c.id}-use-${u.use}`}
                onClick={() => void onPick(u.key, u.on ? "off" : "on")}
              >
                {u.label}: {useStateLabel(u)}
              </button>
            ))}
          </span>
        )}
      </div>
      {c.strength_control && onStrength && (
        <StrengthInput
          control={c.strength_control}
          testId={`model-${c.id}-strength`}
          busy={saving}
          onSet={onStrength}
          compact={compact}
          note={false}
        />
      )}
      <Attention c={c} />
      <Details c={c} />
    </li>
  );
}
