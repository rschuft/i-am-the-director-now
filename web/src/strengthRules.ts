// A LoRA's strength control (W12; the Owner's decision of 2026-11-27: "I need the strength to be adjustable in the
// app, not with flat files."): the words it shows and how a typed value is read. Pure.

import type { StrengthControl } from "./apiModels";

/** A strength as the control shows it: two decimals ("0.80", "-1.25"). */
export function formatStrength(value: number): string {
  return value.toFixed(2);
}

/** "Strength 0.80 · from the LoRA's file" / "· set here" / "· default". */
export function strengthLine(c: StrengthControl): string {
  return `Strength ${formatStrength(c.value)} · ${c.source_label}`;
}

/** What "Reset" brings back: the LoRA's file value, else the default. */
export function resetTitle(c: StrengthControl): string {
  return c.file !== null
    ? `Back to the LoRA's file: ${formatStrength(c.file)}`
    : `Back to the default: ${formatStrength(c.default)}`;
}

export type ParsedStrength = { value: number; clamped: boolean } | { error: string };

/** A typed strength: a number, clamped into the control's range (the server clamps the same way). */
export function parseStrength(text: string, c: Pick<StrengthControl, "min" | "max">): ParsedStrength {
  const trimmed = text.trim().replace(",", ".");
  const value = trimmed === "" ? Number.NaN : Number(trimmed);
  if (!Number.isFinite(value)) return { error: `Type a number from ${c.min} to ${c.max}.` };
  const clamped = Math.min(c.max, Math.max(c.min, value));
  return { value: clamped, clamped: clamped !== value };
}

/** Whether a new value differs from the one in effect (nothing to send otherwise). */
export function strengthChanged(c: StrengthControl, value: number): boolean {
  return Math.abs(value - c.value) > 1e-9;
}
