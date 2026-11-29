// A LoRA's strength control (W12; the Owner's decision of 2026-11-27: "I need the strength to be adjustable in the
// app, not with flat files."): the words it shows and how a typed value is read. Pure.
// W12b (the Owner, 2026-11-27: "Just use an input field and default to 1.00."): one number field, -10..10, up to 3
// decimals; a typed value outside the range is refused with a message, never clamped.

import type { StrengthControl } from "./apiModels";

/** A strength as the field shows it: two decimals ("1.00", "-1.25"), three when it has a third ("0.097"). */
export function formatStrength(value: number): string {
  const thousandths = Math.round(value * 1000);
  const text = thousandths % 10 === 0 ? (thousandths / 1000).toFixed(2) : (thousandths / 1000).toFixed(3);
  return text === "-0.00" ? "0.00" : text;
}

/** What "Reset" brings back: the LoRA's file value, else the default. */
export function resetTitle(c: StrengthControl): string {
  return c.file !== null
    ? `Back to the LoRA's file: ${formatStrength(c.file)}`
    : `Back to the default: ${formatStrength(c.default)}`;
}

/** W39: whether "Reset" is offered: a value set here that differs from what Reset brings back (the LoRA's file value,
 * else the default). */
export function resetOffered(c: Pick<StrengthControl, "source" | "value" | "file" | "default">): boolean {
  return c.source === "app" && Math.abs(c.value - (c.file ?? c.default)) > 1e-9;
}

/** The message under a refused entry. */
export function strengthProblem(c: Pick<StrengthControl, "min" | "max" | "decimals">): string {
  return `Type a number from ${c.min} to ${c.max}, with up to ${c.decimals} decimals.`;
}

export type ParsedStrength = { value: number } | { error: string };

const NUMBER = /^[-+]?(\d+(\.\d*)?|\.\d+)$/;

/** A typed strength: a plain number in the control's range with up to its decimals ("0,75" reads as 0.75). Anything
 * else is refused, never clamped or rounded: the server would refuse it the same way. */
export function parseStrength(text: string, c: Pick<StrengthControl, "min" | "max" | "decimals">): ParsedStrength {
  const trimmed = text.trim().replace(",", ".");
  if (!NUMBER.test(trimmed)) return { error: strengthProblem(c) };
  const decimals = trimmed.includes(".") ? trimmed.split(".")[1].length : 0;
  const value = Number(trimmed);
  if (!Number.isFinite(value) || decimals > c.decimals || value < c.min || value > c.max) {
    return { error: strengthProblem(c) };
  }
  return { value: value === 0 ? 0 : value };
}

/** Whether a new value differs from the one in effect (nothing to send otherwise). */
export function strengthChanged(c: StrengthControl, value: number): boolean {
  return Math.abs(value - c.value) > 1e-9;
}
