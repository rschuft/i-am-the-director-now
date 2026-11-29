// Identity hold's switch (the Owner's request of 2026-11-28: "I should be able to enable identity hold from the
// references section on the main screen"). One preference, kept by the server (PUT /api/settings/identity-hold): this
// one control sits in Settings → Identity and look, in the References of the current scene and in the References of a
// new scene. Each place is handed the server's view (Settings reads GET /api/settings when it opens; the panels read the
// page's state), shows the answer of its own change at once, and tells its owner so the page re-reads the state (the
// other places then show it too). It applies when it always did: from the next segment.
// Settings shows the whole section (the mechanism, the notes, the measured caveat); the panels show the switch and the
// same plain note (on, off, or why it cannot be used now, and the download it waits for).

import { useEffect, useState } from "react";
import { ApiError, fetchSettings, putIdentityHold, type IdentityHold } from "./api";
import { IDENTITY_HOLD_CAVEAT, choosableMechanisms, identityHoldNote } from "./referenceRules";
import { NEXT_SCENE_NOTE } from "./sceneModelRules";
import { isWaiting, WAITING_IDENTITY } from "./downloadRules";
import { DOWNLOAD_DONE_EVENT, useModelsGate } from "./ModelsGate";

function message(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}

interface IdentityHoldSwitchProps {
  hold: IdentityHold | null; // the server's view as this place last read it (null: not read yet)
  onChanged?: (hold: IdentityHold) => void; // the server took a change (its answer)
  testId?: string; // the prefix of the test ids ("identity-hold" in Settings)
  details?: boolean; // Settings: the mechanism choice and every note
  note?: boolean; // the plain note under the switch (a panel whose status line already says it leaves it out)
}

/** The identity-hold switch (and, in Settings, its section's details), the same preference everywhere. */
export function IdentityHoldSwitch({ hold: given, onChanged, testId = "identity-hold", details = false, note = true }: IdentityHoldSwitchProps) {
  const [hold, setHold] = useState<IdentityHold | null>(given); // the newest view: the one given, or our change's answer
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [waiting, setWaiting] = useState(false); // its LoRA downloads; on when it is there (no restart)
  const gate = useModelsGate();
  useEffect(() => setHold(given), [given]);
  const available = !!hold?.available;
  const on = !!hold?.enabled && available;
  const choices = choosableMechanisms(hold?.mechanisms);

  const changed = (next: IdentityHold) => {
    setHold(next);
    onChanged?.(next);
  };

  useEffect(() => {
    if (!waiting) return;
    const done = () => {
      setWaiting(false);
      void fetchSettings().then((s) => s.identity_hold && changed(s.identity_hold));
    };
    window.addEventListener(DOWNLOAD_DONE_EVENT, done);
    return () => window.removeEventListener(DOWNLOAD_DONE_EVENT, done);
  });

  // Turning it on without the mechanism's LoRA asks to download it (no: it stays off).
  const send = async (enabled: boolean, mechanism?: string) => {
    if (!hold) return;
    setSaving(true);
    setError(null);
    try {
      const result = await gate((download) => putIdentityHold(enabled, mechanism, download));
      if (result === null) return;
      if (isWaiting(result)) setWaiting(true);
      changed(result.identity_hold);
    } catch (err) {
      setError(message(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <>
      <button
        type="button"
        role="switch"
        aria-checked={on}
        disabled={!hold || saving || waiting}
        className={`director-switch ${details ? "" : "identity-hold-compact"} ${on ? "on" : "off"}`}
        data-testid={`${testId}-switch`}
        onClick={() => void send(!hold?.enabled)}
      >
        <span className="switch-track" aria-hidden="true">
          <span className="switch-thumb" />
        </span>
        <span className="switch-label">Identity hold {on ? "on" : "off"}</span>
      </button>
      {details && choices.length > 0 && hold && (
        <div className="size-choices" role="radiogroup" aria-label="Identity hold mechanism" data-testid={`${testId}-mechanisms`}>
          {choices.map((m) => {
            const checked = m.id === hold.mechanism;
            return (
              <label key={m.id} className={`size-choice ${checked ? "checked" : ""}`}>
                <input
                  type="radio"
                  name={`${testId}-mechanism`}
                  value={m.id}
                  checked={checked}
                  disabled={saving}
                  data-testid={`${testId}-mechanism-${m.id}`}
                  onChange={() => void send(hold.enabled, m.id)}
                />
                <span className="size-name">{m.label}</span>
              </label>
            );
          })}
        </div>
      )}
      {(note || waiting) && (
        <p className="field-note" data-testid={`${testId}-note`}>
          {waiting ? WAITING_IDENTITY : identityHoldNote(hold)}
        </p>
      )}
      {details && available && hold?.applies_to === "the next scene" && (
        <p className="field-note" data-testid={`${testId}-scene`}>
          {NEXT_SCENE_NOTE}
        </p>
      )}
      {details && hold?.mechanism === "ingredients" && hold.official_note && (
        <p className="field-note" data-testid={`${testId}-official`}>
          Ingredients scenes start without it, on the video model the other scenes use: {hold.official_note}.
        </p>
      )}
      {details && available && hold?.reload_note && (
        <p className="field-note" data-testid={`${testId}-reload`}>
          {hold.reload_note}
        </p>
      )}
      {details && available && (
        <p className="field-note" data-testid={`${testId}-caveat`}>
          {hold?.caveat || IDENTITY_HOLD_CAVEAT}
        </p>
      )}
      {error && <p className="field-error">{error}</p>}
    </>
  );
}
