// An actor's reference sheet.

import { useState } from "react";
import { cancelSheet, type CastView, fetchCast, makeSheet, redoSheetView, setSheetSources, useAllSheetViews, useSheetView } from "./api";
import { useModelsGate } from "./ModelsGate";
import {
  initialPick,
  newestFirst,
  outfitProblem,
  outfitToSend,
  pickerOffersOutfit,
  pickFace,
  pickOutfit,
  sheetFraction,
  sheetOutfitText,
  sheetProgressText,
  sheetSourcesNote,
  sheetState,
  sheetStatusText,
  sourceCaption,
  type SourcePick,
} from "./castRules";
import type { TrainingPanelProps } from "./CastTraining";

// --- the reference sheet ------------------------------------------------------------

export function SheetPanel({ actor, view, busy, run }: TrainingPanelProps) {
  // A sheet asks for the models it needs first (the image-edit model; BiRefNet for cut-out photos): no makes none.
  const modelsGate = useModelsGate();
  const make = (send: (download: boolean | null) => Promise<CastView>) => run(async () => (await modelsGate(send)) ?? fetchCast());
  const sheets = view.sheets;
  const running = sheets?.running ?? null;
  const mine = running && running.actor_id === actor.actor_id ? running : null;
  const last = !mine ? sheets?.last?.[actor.actor_id] ?? null : null;
  const gate = sheetState(sheets, Boolean(view.training?.running), actor.actor_id, actor.ready);
  const sheet = actor.sheet;
  const made = sheet?.views.some((v) => v.made) ?? false;
  const fraction = mine ? sheetFraction(mine) : null;
  const model = sheets?.model ?? null;
  // The photos a view can be made from (the cropped ones, newest first, as in the grid).
  const choices = newestFirst(actor.photos.filter((p) => p.crop !== null));
  const [picking, setPicking] = useState<({ kind: string } & SourcePick) | null>(null);
  const pickingView = picking ? sheet?.views.find((v) => v.kind === picking.kind) ?? null : null;
  // The Outfit box (offered by C2g's measurement); it starts with the sheet's own outfit.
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
          onClick={() => void make((download) => makeSheet(actor.actor_id, offered ? outfitToSend(outfit) : null, download))}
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
            title="Dress every view in this outfit, e.g. black running jacket and grey leggings; blank keeps the photos' clothes. Name colour, sleeves and length: anything unnamed can differ between views. Redo keeps each view's outfit."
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
            title="What the image model gets: the photos as they are, or the person cut out on plain grey, so the photos' places stay out"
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
                  onClick={() => void make((download) => redoSheetView(actor.actor_id, v.kind, undefined, download))}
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
                void make((download) =>
                  redoSheetView(actor.actor_id, chosen.kind, { face: chosen.face!, outfit: pickOutfitPhoto ? chosen.outfit : null }, download),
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
