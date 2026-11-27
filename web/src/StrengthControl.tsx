// A LoRA's strength control (W12): a slider and a number box (-2..2, step 0.05) and "Reset", which removes the
// app's value so that the LoRA's file (or the default) applies again. Used in Settings > Models and on an actor's card.

import { useEffect, useState } from "react";
import type { StrengthControl } from "./apiModels";
import { formatStrength, parseStrength, resetTitle, strengthChanged, strengthLine } from "./strengthRules";

interface Props {
  control: StrengthControl;
  testId: string; // the control's data-testid prefix
  name?: string; // what it is the strength of, shown before it (an actor's card names the LoRA)
  busy: boolean;
  onSet: (key: string, value: number | null) => void;
}

export function StrengthInput({ control, testId, name, busy, onSet }: Props) {
  const [draft, setDraft] = useState(formatStrength(control.value));
  const [slider, setSlider] = useState(control.value);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    setDraft(formatStrength(control.value));
    setSlider(control.value);
    setProblem(null);
  }, [control.value, control.source]);

  const commit = (value: number) => {
    if (strengthChanged(control, value)) onSet(control.key, value);
  };
  const commitDraft = () => {
    const parsed = parseStrength(draft, control);
    if ("error" in parsed) {
      setProblem(parsed.error);
      return;
    }
    setProblem(null);
    setDraft(formatStrength(parsed.value));
    setSlider(parsed.value);
    commit(parsed.value);
  };

  return (
    <div className="lora-strength" data-testid={testId} data-source={control.source}>
      <label className="lora-strength-row">
        {name && <span className="lora-strength-name">{name}</span>}
        <span className="muted" data-testid={`${testId}-line`}>
          {strengthLine({ ...control, value: slider })}
        </span>
        <input
          type="range"
          min={control.min}
          max={control.max}
          step={control.step}
          value={slider}
          disabled={busy}
          aria-label="LoRA strength"
          data-testid={`${testId}-slider`}
          onChange={(e) => {
            const value = Number(e.target.value);
            setSlider(value);
            setDraft(formatStrength(value));
          }}
          onPointerUp={() => commit(slider)}
          onKeyUp={() => commit(slider)}
        />
      </label>
      <input
        type="number"
        className="lora-strength-number"
        min={control.min}
        max={control.max}
        step={control.step}
        value={draft}
        disabled={busy}
        aria-label="LoRA strength (number)"
        data-testid={`${testId}-number`}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commitDraft}
        onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
      />
      {control.source === "app" && (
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
      <span className="field-note lora-strength-note" data-testid={`${testId}-note`}>
        {control.note}
      </span>
      {problem && <span className="field-error">{problem}</span>}
    </div>
  );
}
