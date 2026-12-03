// An actor's LoRA reference image, and LoRAs without an actor.

import { useRef, useState } from "react";
import {
  addCastPhoto,
  type CastActor,
  deleteOrphanLora,
  type OrphanLora,
  prepareImage,
  restoreLoraActor,
  setLoraReference,
} from "./api";
import { deleteLoraText, loraReferenceText, orphanLoraText } from "./castRules";
import { uploadNote, UploadNotes, uploadProblem } from "./UploadNote";
import type { TrainingPanelProps } from "./CastTraining";
import { ACCEPT } from "./castShared";

// --- the reference image saved with the actor's LoRA ---------------------------------------

/** The LoRA's reference image: shown when there is one; asked for when there is none (an upload gets its face box as
 * usual and becomes the reference when its crop is made; or "Use as LoRA reference" on a photo). */
export function LoraReferencePanel({ actor, busy, run }: { actor: CastActor; busy: boolean; run: TrainingPanelProps["run"] }) {
  const files = useRef<HTMLInputElement>(null);
  const [reduced, setReduced] = useState<string | null>(null); // the photo was reduced before it was sent
  const [problem, setProblem] = useState<string | null>(null); // a file it cannot use (not sent)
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

// --- LoRAs without an actor --------------------------------------------------------------

export function OrphanLoras({ loras, busy, run, onRestored }: { loras: OrphanLora[]; busy: boolean; run: TrainingPanelProps["run"]; onRestored: (actorId: string) => void }) {
  if (loras.length === 0) return null;
  return (
    <section className="cast-orphans" data-testid="orphan-loras">
      <h3>LoRAs without an actor</h3>
      <p className="field-note">Trained LoRAs found on this PC that no actor uses (for example after the cast was cleared).</p>
      <ul>
        {loras.map((l) => (
          <OrphanLoraItem key={l.lora_id} l={l} busy={busy} run={run} onRestored={onRestored} />
        ))}
      </ul>
    </section>
  );
}

/** One LoRA without an actor: Restore actor (when no actor of the cast owns it) and Delete, which asks first (W23b:
 * deleted for good, never offered for Restore afterwards). */
function OrphanLoraItem({ l, busy, run, onRestored }: { l: OrphanLora; busy: boolean; run: TrainingPanelProps["run"]; onRestored: (actorId: string) => void }) {
  const [confirmDelete, setConfirmDelete] = useState(false);
  return (
    <li className="cast-orphan" data-testid="orphan-lora" data-lora={l.lora_id}>
      {l.reference ? (
        <img className="cast-lora-ref-image" src={l.reference.crop_url} alt={`Reference image of LoRA ${l.lora_id}`} />
      ) : (
        <span className="cast-lora-ref-image cast-orphan-empty" aria-hidden="true" />
      )}
      <span className="cast-orphan-text">
        <strong>{l.name ?? l.restore_name}</strong>{" "}
        <span className="field-note">{l.kind === "picture" ? "Picture LoRA" : "LoRA"} {l.lora_id}</span>
        <span className="field-note" data-testid="orphan-lora-note">
          {orphanLoraText(l)}
        </span>
        {confirmDelete && (
          <span className="field-note" data-testid="orphan-lora-delete-question">
            {deleteLoraText(l.lora_id)}
          </span>
        )}
      </span>
      {confirmDelete ? (
        <>
          <button
            type="button"
            className="secondary small danger"
            data-testid="orphan-lora-delete"
            disabled={busy}
            onClick={() => void run(() => deleteOrphanLora(l.lora_id))}
          >
            Delete LoRA {l.lora_id}
          </button>
          <button type="button" className="secondary small" onClick={() => setConfirmDelete(false)}>
            Keep
          </button>
        </>
      ) : (
        <>
          {!l.owner && (
            <button
              type="button"
              className="secondary small"
              data-testid="orphan-lora-restore"
              disabled={busy}
              onClick={async () => {
                const next = await run(() => restoreLoraActor(l.lora_id));
                const made = next?.actors?.find((a) => a.lora_id === l.lora_id || a.image_lora_id === l.lora_id);
                if (made) onRestored(made.actor_id);
              }}
            >
              Restore actor
            </button>
          )}
          <button type="button" className="secondary small" data-testid="orphan-lora-ask-delete" onClick={() => setConfirmDelete(true)}>
            Delete…
          </button>
        </>
      )}
    </li>
  );
}
