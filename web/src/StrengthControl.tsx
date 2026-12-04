// A LoRA's strength control (W12, one number field since W12b): -10..10 with up to 3 decimals, saved on Enter or
// when the field loses focus; a refused entry shows a short message and is not saved. "Reset" removes the app's value
// so that the LoRA's file (or the default) applies again. Used in Settings > Models and on an actor's card.

import { useEffect, useState } from "react";
import type { StrengthControl } from "./apiModels";
import { formatStrength, parseStrength, resetOffered, resetTitle, strengthChanged } from "./strengthRules";

interface Props {
  control: StrengthControl;
  testId: string; // the control's data-testid prefix
  name?: string; // what it is the strength of, shown before it (an actor's card names the LoRA)
  busy: boolean;
  onSet: (key: string, value: number | null) => void;
  // W39 (Settings > Models): no source word, no note (the list says it once), Reset only when the value is not the
  // one Reset brings back.
  compact?: boolean;
  // #76: the note under the field (default: unless compact); false where the panel says it once (Settings > Models).
  note?: boolean;
}

export function StrengthInput({ control, testId, name, busy, onSet, compact = false, note = !compact }: Props) {
  const [draft, setDraft] = useState(formatStrength(control.value));
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    setDraft(formatStrength(control.value));
    setProblem(null);
  }, [control.value, control.source]);

  const commitDraft = () => {
    const parsed = parseStrength(draft, control);
    if ("error" in parsed) {
      setProblem(parsed.error);
      return;
    }
    setProblem(null);
    setDraft(formatStrength(parsed.value));
    if (strengthChanged(control, parsed.value)) onSet(control.key, parsed.value);
  };

  return (
    <div className={`lora-strength${compact ? " compact" : ""}`} data-testid={testId} data-source={control.source}>
      {name && <span className="lora-strength-name">{name}</span>}
      <label className="lora-strength-row">
        <span>Strength</span>
        <input
          type="text"
          inputMode="decimal"
          className="lora-strength-number"
          value={draft}
          disabled={busy}
          spellCheck={false}
          autoComplete="off"
          aria-label="LoRA strength"
          aria-invalid={problem !== null}
          data-testid={`${testId}-number`}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commitDraft}
          onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
        />
      </label>
      {!compact && (
        <span className="muted" data-testid={`${testId}-source`}>
          {control.source_label}
        </span>
      )}
      {(compact ? resetOffered(control) : control.source === "app") && (
        <button
          type="button"
          className="link-button"
          disabled={busy}
          title={resetTitle(control)}
          data-testid={`${testId}-reset`}
          onClick={() => onSet(control.key, null)}
        >
          Reset
        </button>
      )}
      {problem && (
        <span className="field-error" data-testid={`${testId}-problem`}>
          {problem}
        </span>
      )}
      {note && (
        <span className="field-note lora-strength-note" data-testid={`${testId}-note`}>
          {control.note}
        </span>
      )}
    </div>
  );
}
