// Scene reference images: a compact panel under the direction row (never inside it), and
// the optional references of a new scene in the starting-image panel. Each reference is one image with a
// short label and a role; its slot is its position. A change applies from the next segment.
// A subject can be filled from a cast actor (its crops, name, views and LoRA).
// R1 (the Owner's decision of 2026-11-25): the panel shows two parts of the same set: "Cast in this scene" (the
// actors, each with its LoRA read-only) and "Reference images" (loose photos, which never pick a LoRA; one bound by
// an earlier build is shown and can be removed). One slot order, one shared limit, and a picker that cannot add says
// why in plain words.
// The Owner's requests of 2026-11-27: a reference picture with several people asks which one it is for (the Cast's own
// picker: click a face or draw a box), and each subject, an actor too, has a "Face & hair" switch (only the face and
// hair are described and held, never the picture's clothes; the API's face_only). The Owner later: "I can specify
// Subject for reference images, but not Face & Hair": the same switch sits beside the role wherever a subject is
// chosen (the new scene's references and actors, and both add rows), so a subject can start with it on.
// The Owner (2026-11-27): "unchecking a cast resource might be enough to remove the user, likewise the inverse": an
// actor the Owner adds to "Cast in this scene" also adds "<Name> walks into the scene." to the direction box, and one
// he removes "<Name> leaves the scene." (directionLines.ts); nothing is sent, the line goes with his next direction.
// The Owner (2026-11-28): identity hold is switched here too (the scene's panel and the new scene's references): the
// same preference as Settings' switch (IdentityHold.tsx). And the add row shows the picture chosen (its thumbnail and
// file name, with Choose another and Cancel) before Add.

import { useEffect, useRef, useState } from "react";
import {
  addActorReference,
  addReference,
  bindReferenceLora,
  editReference,
  pickReferencePerson,
  prepareImage,
  removeReference,
  reorderReferences,
  replaceReference,
  setReferenceFaceOnly,
  type DraftReference,
  type IdentityHold,
  type ReferenceSlotView,
  type ReferencesView,
} from "./api";
import {
  actorChoices,
  actorLoraText,
  addActorReason,
  addPhotoReason,
  anglesText,
  canAdd,
  draftKey,
  filledLabels,
  FROM_START_NOTE,
  fullReason,
  LABEL_HELP,
  labelProblem,
  limitsText,
  MAX_LABEL_CHARS,
  MAX_REFERENCES,
  moved,
  movedInPart,
  parts,
  personChip,
  photoLora,
  roleChoices,
  statusText,
  summaryText,
  statusLine,
  type ReferenceRole,
} from "./referenceRules";
import { canJoin, castPickerNote, noImageNote, orientationOf, photoPending } from "./castRules";
import { FaceBoxFrame } from "./FaceBoxFrame";
import { canPick, FACE_HAIR, FACE_ONLY_HELP, faceLabel, personAttention, personText, pickerOpen, pickerTitle } from "./personRules";
import { useCastActors } from "./castStore";
import { UploadNotes, uploadNote, uploadProblem } from "./UploadNote";
import { PICKER_ACCEPT } from "./uploadSizing";
import { answerDetection } from "./api";
import { modelsOfferFrom } from "./downloadRules";
import { useModelsAsk } from "./ModelsGate";
import { IdentityHoldSwitch } from "./IdentityHold";
import { Tip } from "./Tip";

const ACCEPT = PICKER_ACCEPT; // the server's formats and the ones the page converts

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

// --- the current scene's references ---------------------------------------------------------------

interface PanelProps {
  view: ReferencesView;
  onChanged: () => void; // re-read the scene state (the panel shows what the server holds)
  onCast?: (actorId: string, name: string, joined: boolean) => void; // an actor the Owner added or removed
}

export function ReferencePanel({ view, onChanged, onCast }: PanelProps) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const slots = view.slots;
  const { cast, photos } = parts(slots);
  const bound = slots.some((slot) => slot.lora);

  const askModels = useModelsAsk();
  // True when the change was made (the server took it).
  const run = async (change: () => Promise<unknown>): Promise<boolean> => {
    if (busy) return false;
    setBusy(true);
    setError(null);
    try {
      const next = await change();
      onChanged();
      // A picture added without the face detector asks once whether to download it (no: the box is drawn by hand).
      if (modelsOfferFrom(next)?.operation === "detection") await askModels(next, (download) => answerDetection(download));
      return true;
    } catch (err) {
      setError(errorText(err));
      return false;
    } finally {
      setBusy(false);
    }
  };

  // Moving stays inside a part: a photo swaps places with the photo before / after it (the slot numbers follow).
  const move = (index: number, delta: -1 | 1) => run(() => reorderReferences(movedInPart(slots, index, delta).map((s) => s.ref_id)));
  const others = (slot: ReferenceSlotView) => slots.filter((s) => s.ref_id !== slot.ref_id);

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
        <div className="ref-hold" data-testid="ref-identity-hold">
          <IdentityHoldSwitch hold={view.identity_hold ?? null} onChanged={onChanged} testId="ref-identity-hold" note={false} />
        </div>
        <p className="field-note" data-testid="references-status">
          {statusLine(view.status)}
        </p>
        <p className="field-note" data-testid="references-limits">
          {limitsText(slots)}
        </p>
        <Tip id="references-five" />
        <Tip id="face-hair" />
        {bound && view.lora_note && (
          <p className="field-note" data-testid="lora-note">
            {view.lora_note}
          </p>
        )}
        <section className="ref-part" data-testid="ref-cast-part" aria-label="Cast in this scene">
          <h4 className="ref-part-title">Cast in this scene</h4>
          {cast.length > 0 && (
            <ol className="ref-list">
              {cast.map(({ slot, index }, n) => (
                <ActorItem
                  key={slot.ref_id}
                  slot={slot}
                  chip={personChip(slots, index)}
                  first={n === 0}
                  last={n === cast.length - 1}
                  busy={busy}
                  editable={view.editable}
                  onMove={(delta) => move(index, delta)}
                  onRun={run}
                  onRemoved={() => slot.actor_id && onCast?.(slot.actor_id, slot.label, false)}
                />
              ))}
            </ol>
          )}
          {view.editable && (
            <AddActor
              slots={slots}
              busy={busy}
              onAdd={async (actorId, name, faceOnly) => {
                if ((await run(() => addActorReference(actorId, faceOnly))) && name) onCast?.(actorId, name, true);
              }}
            />
          )}
        </section>
        <section className="ref-part" data-testid="ref-photos-part" aria-label="Reference images">
          <h4 className="ref-part-title">Reference images</h4>
          <p className="field-note" data-testid="references-names">
            {LABEL_HELP}
          </p>
          {photos.length > 0 && (
            <ol className="ref-list">
              {photos.map(({ slot, index }, n) => (
                <ReferenceItem
                  key={slot.ref_id}
                  slot={slot}
                  chip={personChip(slots, index)}
                  lora={photoLora(slots, index)}
                  others={others(slot)}
                  first={n === 0}
                  last={n === photos.length - 1}
                  busy={busy}
                  onMove={(delta) => move(index, delta)}
                  onRun={run}
                />
              ))}
            </ol>
          )}
          {view.editable && (
            <AddReference slots={slots} busy={busy} onAdd={(file, label, role, faceOnly) => run(() => addReference(file, label, role, faceOnly))} />
          )}
        </section>
        {error && (
          <p className="field-error" data-testid="references-error">
            {error}
          </p>
        )}
      </div>
    </details>
  );
}

interface MoveRemoveProps {
  slot: ReferenceSlotView;
  first: boolean;
  last: boolean;
  busy: boolean;
  onMove: (delta: -1 | 1) => void;
  onRun: (change: () => Promise<unknown>) => Promise<boolean>; // true: the change was made
}

function MoveButtons({ first, last, busy, onMove }: Omit<MoveRemoveProps, "slot" | "onRun">) {
  return (
    <>
      <button type="button" className="icon" title="Move earlier" aria-label="Move earlier" disabled={busy || first} onClick={() => onMove(-1)}>
        ←
      </button>
      <button type="button" className="icon" title="Move later" aria-label="Move later" disabled={busy || last} onClick={() => onMove(1)}>
        →
      </button>
    </>
  );
}

function RemoveButton({ slot, busy, onRun, onRemoved }: Pick<MoveRemoveProps, "slot" | "busy" | "onRun"> & { onRemoved?: () => void }) {
  return (
    <button
      type="button"
      className="icon"
      data-testid="ref-remove"
      title="Remove"
      aria-label="Remove reference"
      disabled={busy}
      onClick={async () => {
        if (await onRun(() => removeReference(slot.ref_id))) onRemoved?.();
      }}
    >
      ×
    </button>
  );
}

// A cast actor in the scene (R1): its name, crop, angles and LoRA come from the Cast, so they are shown, not edited.
function ActorItem({
  slot,
  chip,
  first,
  last,
  busy,
  editable,
  onMove,
  onRun,
  onRemoved,
}: MoveRemoveProps & { chip: string | null; editable: boolean; onRemoved: () => void }) {
  const warning = statusText(slot.status);
  return (
    <li className={`ref-item ref-actor-item status-${slot.status}`} data-testid="ref-actor-item" data-slot={slot.slot} data-role={slot.role}>
      <span className="ref-thumb">
        {slot.url ? <img src={slot.url} alt="" /> : <span className="ref-missing">missing</span>}
        <span className="ref-slot" aria-label={`Slot ${slot.slot}`}>
          {slot.slot}
        </span>
      </span>
      <span className="ref-fields">
        <span className="ref-actor-name" data-testid="ref-actor-name">
          {slot.label}
        </span>
        <span className="pill" data-testid="ref-actor-angles" title="The actor's crops by angle">
          {anglesText(slot.views)}
        </span>
        <span className="ref-actor-lora" data-testid="ref-actor-lora" title="The actor's LoRA comes with the actor (change it in the Cast)">
          {actorLoraText(slot)}
        </span>
        {chip && (
          <span className="pill" data-testid="ref-person" title="The same name: one person with several photos">
            {chip}
          </span>
        )}
        {editable && <FaceOnlySwitch slot={slot} busy={busy} onRun={onRun} />}
        <PersonLine slot={slot} actor />
        {warning && <span className="ref-warning">{warning}</span>}
      </span>
      {editable && (
        <span className="ref-actions">
          <MoveButtons first={first} last={last} busy={busy} onMove={onMove} />
          <RemoveButton slot={slot} busy={busy} onRun={onRun} onRemoved={onRemoved} />
        </span>
      )}
    </li>
  );
}

// A subject's "Face & hair" switch: the director describes only the face, hair, age and build, and identity hold
// uses only the face and hair (the picture's clothes never come into the scene). The same plain switch on a card
// (from the next segment), beside a draft's role (from the scene's start) and in the add rows (when adding).
function FaceHairSwitch({ on, disabled = false, testId, onToggle }: { on: boolean; disabled?: boolean; testId: string; onToggle: () => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      disabled={disabled}
      className={`director-switch ref-face-only ${on ? "on" : "off"}`}
      data-testid={testId}
      title={FACE_ONLY_HELP}
      onClick={onToggle}
    >
      <span className="switch-track" aria-hidden="true">
        <span className="switch-thumb" />
      </span>
      <span className="switch-label">{FACE_HAIR}</span>
    </button>
  );
}

function FaceOnlySwitch({ slot, busy, onRun }: Pick<MoveRemoveProps, "slot" | "busy" | "onRun">) {
  if (slot.role !== "subject" || !slot.person) return null;
  const on = slot.person.face_only;
  return <FaceHairSwitch on={on} disabled={busy} testId="ref-face-only" onToggle={() => void onRun(() => setReferenceFaceOnly(slot.ref_id, !on))} />;
}

// What the picture gives the scene: the hint when there is something to do, else whom it is used for.
function PersonLine({ slot, actor = false }: { slot: ReferenceSlotView; actor?: boolean }) {
  if (slot.role !== "subject") return null;
  const text = personText(slot.person, actor);
  if (!text) return null;
  const attention = personAttention(slot.person); // something to do, or Face & hair without a face
  return (
    <span className={attention ? "ref-reason" : "field-note"} data-testid="ref-person-line" role={attention ? "status" : undefined}>
      {text}
    </span>
  );
}

// The picture with a marker on each face found: click the person it is for, or draw a box around them (the Cast's
// own picker and box rules). Opens by itself while several people wait for a pick. (A button, not a nested
// <details>: the panel's own summary stays the only one.)
function PersonPicker({ slot, busy, onRun }: Pick<MoveRemoveProps, "slot" | "busy" | "onRun">) {
  const person = slot.person;
  const asks = pickerOpen(person);
  const [open, setOpen] = useState(asks); // stays as the Owner leaves it (open after a pick: the box shows)
  useEffect(() => {
    if (asks) setOpen(true); // a new picture with several people asks again
  }, [asks]);
  if (!person || !slot.url || !canPick(slot)) return null;
  const box = person.box;
  return (
    <div className="ref-picker" data-testid="ref-picker" data-open={open ? "yes" : "no"}>
      <button type="button" className="ref-picker-toggle" data-testid="ref-picker-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? "▾" : "▸"} {pickerTitle(person)}
      </button>
      {open && (
        <>
          <FaceBoxFrame
            url={slot.url}
            width={slot.width}
            height={slot.height}
            faces={person.faces}
            box={box}
            orientation={box ? orientationOf(box) : "portrait"}
            busy={busy}
            frameHeight={220}
            chosenFace={person.face}
            faceLabel={(i) => faceLabel(i, person.face)}
            onFace={(i) => void onRun(() => pickReferencePerson(slot.ref_id, { face: i }))}
            onBox={(drawn) => onRun(() => pickReferencePerson(slot.ref_id, { box: drawn }))}
          />
          <p className="field-note">Click a face, or drag on the picture to draw a box around the person.</p>
        </>
      )}
    </div>
  );
}

interface ItemProps extends MoveRemoveProps {
  chip: string | null; // "2 photos of Anna" for a person with several photos
  lora: { text: string; removable: boolean } | null; // R1: the LoRA it carries (the actor's, or an earlier binding)
  others: ReferenceSlotView[];
}

function ReferenceItem({ slot, chip, lora, others, first, last, busy, onMove, onRun }: ItemProps) {
  const [label, setLabel] = useState(slot.label);
  const replaceInput = useRef<HTMLInputElement>(null);
  const [replaceNote, setReplaceNote] = useState<string | null>(null); // the new image was reduced
  const [replaceProblem, setReplaceProblem] = useState<string | null>(null); // a file it cannot use
  useEffect(() => setLabel(slot.label), [slot.label]);
  // Blank is fine (the server names it again) and so is another photo's name (the same person).
  const problem = label !== slot.label ? labelProblem(label, slot.role, others) : null;
  const warning = statusText(slot.status);
  // R1b: a role this photo cannot change to now says why in its own option text (never a silent disabled choice).
  const roleOptions = roleChoices(others, slot.role as ReferenceRole, slot.label);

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
          {roleOptions.map((choice) => (
            <option key={choice.role} value={choice.role} disabled={choice.disabled} title={choice.reason ?? undefined}>
              {choice.text}
            </option>
          ))}
        </select>
        {lora && <PhotoLora slot={slot} lora={lora} busy={busy} onRun={onRun} />}
        {chip && (
          <span className="pill" data-testid="ref-person" title="The same name: one person with several photos">
            {chip}
          </span>
        )}
        {slot.from_start && (
          <span className="field-note" data-testid="ref-from-start" title="Found in the starting image when the scene started: remove it or change its box like any reference">
            {slot.from_start_note ?? FROM_START_NOTE}
          </span>
        )}
        <FaceOnlySwitch slot={slot} busy={busy} onRun={onRun} />
        <PersonLine slot={slot} />
        {warning && <span className="ref-warning">{warning}</span>}
        {problem && <span className="ref-warning">{problem}</span>}
      </span>
      <span className="ref-actions">
        <MoveButtons first={first} last={last} busy={busy} onMove={onMove} />
        <input
          ref={replaceInput}
          type="file"
          accept={ACCEPT}
          className="visually-hidden"
          data-testid="ref-replace-file"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (!file) return;
            setReplaceNote(null);
            setReplaceProblem(null);
            void (async () => {
              const prepared = await prepareImage(file, "reference"); // reduced when bigger
              setReplaceProblem(uploadProblem(prepared, file, false));
              if (prepared.error) return; // not sent
              setReplaceNote(uploadNote(prepared, file, false));
              await onRun(() => replaceReference(slot.ref_id, prepared.file));
            })();
          }}
        />
        <button type="button" className="icon" title="Replace image" aria-label="Replace image" disabled={busy} onClick={() => replaceInput.current?.click()}>
          ⟳
        </button>
        <RemoveButton slot={slot} busy={busy} onRun={onRun} />
      </span>
      <UploadNotes notes={[replaceNote]} problems={[replaceProblem]} testId="ref-replace-reduced" />
      <PersonPicker slot={slot} busy={busy} onRun={onRun} />
    </li>
  );
}

// The LoRA a loose photo carries (R1): read-only. A binding made before LoRAs came only with cast actors (an earlier
// scene) keeps working as it did and can be removed; a photo named like a cast actor carries that actor's LoRA.
function PhotoLora({ slot, lora, busy, onRun }: { slot: ReferenceSlotView; lora: { text: string; removable: boolean }; busy: boolean; onRun: ItemProps["onRun"] }) {
  const binding = slot.lora;
  return (
    <>
      <span className="ref-photo-lora">
        <span data-testid="ref-lora" title={lora.removable ? "Bound before LoRAs came only with cast actors" : "The cast actor's LoRA"}>
          {lora.text}
        </span>
        {lora.removable && (
          <button
            type="button"
            className="ref-lora-remove"
            data-testid="ref-lora-remove"
            aria-label={`Remove LoRA ${binding?.id ?? ""} from this photo`}
            title="Remove the LoRA from this photo (a LoRA comes with its cast actor)"
            disabled={busy}
            onClick={() => void onRun(() => bindReferenceLora(slot.ref_id, null))}
          >
            ×
          </button>
        )}
      </span>
      {binding?.status === "unavailable" && (
        <span className="ref-warning" data-testid="ref-lora-unavailable">
          LoRA {binding.id} is not loaded in this launch: renders continue without it and its trigger is not added.
        </span>
      )}
    </>
  );
}

// --- cast actors (R1: the picker of "Cast in this scene") -------------------------------

/** The cast's actors that can join the scene now (a cropped photo, not in the set yet), read from the server. */
interface AddActorProps {
  slots: { label: string; role: ReferenceRole; actor_id?: string | null }[];
  busy: boolean;
  onAdd: (actorId: string, name: string, faceOnly: boolean) => Promise<void>;
}

function AddActor({ slots, busy, onAdd }: AddActorProps) {
  const cast = useCastActors(); // the shared, current cast
  const actors = cast.filter(canJoin); // a cropped photo, or the LoRA's reference image
  const [choice, setChoice] = useState("");
  const [faceOnly, setFaceOnly] = useState(false); // added with Face & hair on
  const free = actors.filter((a) => !slots.some((s) => s.actor_id === a.actor_id));
  const { addable, blocked } = actorChoices(slots, free);
  const note = castPickerNote(photoPending(cast), actors.length);
  const missing = noImageNote(cast); // actors with a LoRA and no image say what to add
  const missingLine = missing && (
    <p className="field-note" data-testid="ref-actor-no-image">
      {missing}
    </p>
  );
  useEffect(() => {
    if (choice && !addable.some((a) => a.actor_id === choice)) setChoice("");
  }, [choice, addable]);
  if (cast.length === 0) {
    return (
      <p className="field-note" data-testid="ref-add-actor-note">
        No actors yet: make one in the Cast, then add it here.
      </p>
    );
  }
  if (note) {
    return (
      <>
        <p className="field-note" data-testid="ref-add-actor-note">
          {note}
        </p>
        {missingLine}
      </>
    );
  }
  if (free.length === 0) {
    return (
      <>
        <p className="field-note" data-testid="ref-add-actor-note">
          Every actor with a cropped photo is already in this scene.
        </p>
        {missingLine}
      </>
    );
  }
  // R1: a picker that cannot add says why (never a disabled choice without a visible reason).
  if (addable.length === 0) {
    return (
      <p className="ref-reason" data-testid="ref-actor-reason" role="status">
        {blocked[0].reason}
      </p>
    );
  }
  return (
    <div className="ref-add" data-testid="ref-add-actor">
      <select className="ref-role ref-actor-select" value={choice} aria-label="Actor from the cast" data-testid="ref-actor" onChange={(e) => setChoice(e.target.value)}>
        <option value="">Actor from the cast…</option>
        {addable.map((a) => (
          <option key={a.actor_id} value={a.actor_id}>
            {a.name}
            {a.lora_id ? ` · LoRA ${a.lora_id}` : ""}
          </option>
        ))}
      </select>
      <FaceHairSwitch on={faceOnly} testId="ref-actor-face-only" onToggle={() => setFaceOnly(!faceOnly)} />
      <button
        type="button"
        className="primary small"
        data-testid="ref-actor-submit"
        disabled={busy || !choice}
        onClick={async () => {
          await onAdd(choice, addable.find((a) => a.actor_id === choice)?.name ?? "", faceOnly);
          setChoice("");
          setFaceOnly(false);
        }}
      >
        Add actor
      </button>
      <span className="field-note">Adds the actor with its photos, angles and LoRA.</span>
      {blocked.length > 0 && (
        <span className="ref-reason" data-testid="ref-actor-reason" role="status">
          Not offered now: {blocked.map((b) => b.actor.name).join(", ")}. {blocked[0].reason}
        </span>
      )}
      {missingLine}
    </div>
  );
}


interface DraftActorsProps {
  chosen: string[];
  drafts: DraftReference[];
  onChange: (ids: string[]) => void;
  faceOnly: string[]; // the chosen actors that start with Face & hair on
  onFaceOnly: (ids: string[]) => void;
}

/** The cast actors a new scene starts with (sent with the starting image, after the reference images), each chosen
 * one with its Face & hair switch beside it. */
export function DraftActors({ chosen, drafts, onChange, faceOnly, onFaceOnly }: DraftActorsProps) {
  const cast = useCastActors(); // the shared, current cast (an actor made meanwhile shows up)
  const actors = cast.filter(canJoin); // a cropped photo, or the LoRA's reference image
  if (cast.length === 0) return null;
  const name = (id: string) => actors.find((a) => a.actor_id === id)?.name ?? "";
  const set = [...drafts, ...chosen.map((id) => ({ label: name(id), role: "subject" as ReferenceRole }))];
  // R1: an actor that cannot be picked now says why (never a disabled choice without a visible reason).
  const reasons = new Map(actors.map((a) => [a.actor_id, chosen.includes(a.actor_id) ? null : addActorReason(set, a.name)]));
  const reason = [...reasons.values()].find((r) => r !== null) ?? null;
  const note = castPickerNote(photoPending(cast), actors.length);
  const missing = noImageNote(cast);
  return (
    <div className="ref-add cast-draft" data-testid="seed-actors">
      <span className="ref-drafts-title">Cast</span>
      {note && (
        <span className="field-note" data-testid="seed-actors-note">
          {note}
        </span>
      )}
      {missing && (
        <span className="field-note" data-testid="seed-actors-no-image">
          {missing}
        </span>
      )}
      {actors.map((a) => {
        const on = chosen.includes(a.actor_id);
        const face = faceOnly.includes(a.actor_id);
        return (
          <span key={a.actor_id} className="seed-actor-item" data-testid="seed-actor-item">
            <button
              type="button"
              className={`secondary small ${on ? "active" : ""}`}
              aria-pressed={on}
              data-testid="seed-actor"
              disabled={!on && reasons.get(a.actor_id) != null}
              onClick={() => {
                onChange(on ? chosen.filter((id) => id !== a.actor_id) : [...chosen, a.actor_id]);
                if (on && face) onFaceOnly(faceOnly.filter((id) => id !== a.actor_id)); // off with the actor
              }}
            >
              {a.name}
            </button>
            {on && (
              <FaceHairSwitch
                on={face}
                testId="seed-actor-face-only"
                onToggle={() => onFaceOnly(face ? faceOnly.filter((id) => id !== a.actor_id) : [...faceOnly, a.actor_id])}
              />
            )}
          </span>
        );
      })}
      {reason && (
        <span className="ref-reason" data-testid="seed-actors-reason" role="status">
          {reason}
        </span>
      )}
    </div>
  );
}

interface AddProps {
  slots: { label: string; role: ReferenceRole }[];
  busy: boolean;
  onAdd: (file: File, label: string, role: ReferenceRole, faceOnly: boolean) => Promise<unknown>;
}

function AddReference({ slots, busy, onAdd }: AddProps) {
  const [faceOnly, setFaceOnly] = useState(false); // a subject added with Face & hair on
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null); // the picture chosen (as it will be sent), shown before Add
  const [chosenName, setChosenName] = useState(""); // its file name as chosen (a reduced copy may be a JPEG)
  const [fileNote, setFileNote] = useState<string | null>(null); // the chosen image was reduced
  const [fileProblem, setFileProblem] = useState<string | null>(null); // a file it cannot use
  const [preparing, setPreparing] = useState(false);
  const picked = useRef(0); // only the newest choice counts (an earlier one still being prepared is dropped)
  const [label, setLabel] = useState("");
  const [role, setRole] = useState<ReferenceRole>(canAdd(slots, "subject") ? "subject" : "background");
  const choose = async (chosen: File | null) => {
    const turn = ++picked.current;
    setFile(null);
    setFileNote(null);
    setFileProblem(null);
    if (!chosen) return;
    setPreparing(true);
    try {
      const prepared = await prepareImage(chosen, "reference");
      if (turn !== picked.current) return;
      setFileProblem(uploadProblem(prepared, chosen, false));
      if (prepared.error) return;
      setFile(prepared.file);
      setChosenName(chosen.name);
      setFileNote(uploadNote(prepared, chosen, false));
    } finally {
      if (turn === picked.current) setPreparing(false);
    }
  };
  // Cancel: the chosen picture, its notes and what was typed for it go; nothing was sent.
  const cancel = () => {
    picked.current++;
    setPreparing(false);
    setFile(null);
    setFileNote(null);
    setFileProblem(null);
    setLabel("");
    setFaceOnly(false);
    if (input.current) input.current.value = "";
  };
  const full = slots.length >= MAX_REFERENCES;
  const problem = labelProblem(label, role, slots);
  const reason = addPhotoReason(slots, role, label); // R1: why it cannot be added now, in plain words
  const named = filledLabels([...slots, { label, role }]).at(-1) ?? "";

  if (full) {
    return (
      <p className="ref-reason" data-testid="ref-add-reason" role="status">
        {fullReason("a photo")}
      </p>
    );
  }
  return (
    <div className="ref-add" data-testid="ref-add">
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        className="visually-hidden"
        data-testid="ref-add-file"
        onChange={(e) => {
          const chosen = e.target.files?.[0] ?? null;
          e.target.value = ""; // the same file can be chosen again after Cancel
          void choose(chosen);
        }}
      />
      {file && (
        <span className="ref-add-chosen" data-testid="ref-add-chosen">
          <span className="ref-thumb" data-testid="ref-add-thumb">
            <DraftThumb file={file} />
          </span>
          <span className="seed-file ref-add-name" data-testid="ref-add-name" title={chosenName}>
            {chosenName}
          </span>
        </span>
      )}
      {preparing && (
        <span className="field-note" data-testid="ref-add-preparing">
          Preparing the image…
        </span>
      )}
      <button type="button" className="secondary small" data-testid="ref-add-choose" onClick={() => input.current?.click()}>
        {file ? "Choose another" : "Choose image"}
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
      {role === "subject" && <FaceHairSwitch on={faceOnly} testId="ref-add-face-only" onToggle={() => setFaceOnly(!faceOnly)} />}
      <button
        type="button"
        className="primary small"
        data-testid="ref-add-submit"
        disabled={busy || preparing || !file || problem !== null || reason !== null}
        onClick={async () => {
          if (!file) return;
          await onAdd(file, label, role, role === "subject" && faceOnly);
          cancel(); // the row is empty again for the next picture
        }}
      >
        Add
      </button>
      {(file || fileProblem || preparing) && (
        <button type="button" className="secondary small" data-testid="ref-add-cancel" onClick={cancel}>
          Cancel
        </button>
      )}
      {reason && (
        <span className="ref-reason" data-testid="ref-add-reason" role="status">
          {reason}
        </span>
      )}
      {problem && <span className="ref-warning">{problem}</span>}
      <UploadNotes notes={[fileNote]} problems={[fileProblem]} testId="ref-add-reduced" />
    </div>
  );
}

// --- the references of a new scene (sent with the starting image) ----------------------------------

interface DraftProps {
  drafts: DraftReference[];
  onChange: (drafts: DraftReference[]) => void;
  hold?: IdentityHold | null; // identity hold as the page last read it (undefined: no switch here)
  onHoldChanged?: () => void; // identity hold changed (the page re-reads its state)
}

export function DraftReferences({ drafts, onChange, hold, onHoldChanged }: DraftProps) {
  const input = useRef<HTMLInputElement>(null);
  const [notes, setNotes] = useState<(string | null)[]>([]); // the images reduced before they are sent
  const [problems, setProblems] = useState<(string | null)[]>([]); // files it cannot use (left out)
  const names = filledLabels(drafts); // what a blank name becomes
  const update = (index: number, patch: Partial<DraftReference>) =>
    onChange(drafts.map((d, i) => (i === index ? { ...d, ...patch } : d)));

  return (
    <div className="ref-drafts" data-testid="seed-references">
      <div className="ref-drafts-head">
        <span className="ref-drafts-title">References (optional)</span>
        {/* W6: one short line; the rest behind "More" (the names' help only once there is a name to type). */}
        <span className="field-note">
          Who is in the scene: up to {MAX_REFERENCES} images.{" "}
          <details className="inline-more" data-testid="seed-references-more">
            <summary>More</summary>
            One may be the background; the others are people. {FACE_HAIR} on a person keeps just their face and
            hair, not their clothes. Without any reference, the starting image is reference 1. They describe the
            scene, and with identity hold on they also condition every render.
          </details>
        </span>
        {drafts.length > 0 && (
          <span className="field-note" data-testid="seed-references-names">
            {LABEL_HELP}
          </span>
        )}
      </div>
      <Tip id="references-five" />
      {hold !== undefined && (
        <div className="ref-hold" data-testid="seed-identity-hold">
          <IdentityHoldSwitch hold={hold} onChanged={() => onHoldChanged?.()} testId="seed-identity-hold" />
        </div>
      )}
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
                    onChange={(e) => update(index, { role: e.target.value as ReferenceRole, face_only: false })}
                  >
                    <option value="subject">Subject</option>
                    <option value="background">Background</option>
                  </select>
                  {draft.role === "subject" && (
                    <FaceHairSwitch on={Boolean(draft.face_only)} testId="draft-face-only" onToggle={() => update(index, { face_only: !draft.face_only })} />
                  )}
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
          void (async () => {
            const prepared = await Promise.all(added.map((d) => prepareImage(d.file, "reference")));
            setNotes(prepared.map((p, i) => uploadNote(p, added[i].file, added.length > 1)));
            setProblems(prepared.map((p, i) => uploadProblem(p, added[i].file, added.length > 1)));
            const usable = added.map((d, i) => ({ ...d, file: prepared[i].file })).filter((_, i) => !prepared[i].error);
            onChange([...drafts, ...usable]);
          })();
        }}
      />
      {drafts.length < MAX_REFERENCES ? (
        <button type="button" className="secondary small" data-testid="seed-add-reference" onClick={() => input.current?.click()}>
          Add reference image
        </button>
      ) : (
        <span className="ref-reason" data-testid="seed-references-reason" role="status">
          {fullReason("a photo")}
        </span>
      )}
      <UploadNotes notes={notes} problems={problems} testId="seed-references-reduced" />
    </div>
  );
}

// One object URL per draft image, made when its row mounts and revoked when the row goes (or the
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
