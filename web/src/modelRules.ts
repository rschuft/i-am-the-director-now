// Settings > Models in use (post-S13 U5): the plain words the panel shows for each model component. Pure.
// The Owner's requests of 2026-11-24: see which model paths were used, pick among several, and fall back to the first
// found (then the shipped default) when a pick disappears.

import type { LoraUse, ModelComponent, ModelPicker } from "./api";

export const SOURCE_LABELS: Record<string, string> = {
  override: "override",
  system: "system (downloaded)",
  default: "default (downloaded)",
  image: "image model",
  lora: "LoRA",
  trained: "trained (actor)",
  none: "none",
};

export function sourceLabel(source: string): string {
  return SOURCE_LABELS[source] ?? source;
}

/** Whether the running process has this file: "loaded", "not loaded yet" (another file is loaded; post-S13 U1: its
 * path is in the row's details), "not loaded", or "" when unknown. */
export function loadedLabel(c: ModelComponent): string {
  if (c.loaded === true) return "loaded";
  if (c.loaded === false) return c.loaded_path ? "not loaded yet" : "not loaded";
  return "";
}

/** What uses a model (post-S13 S1): "used by the director", "used by reference sheets, Generate and hold stills";
 * "" when nothing does. */
export function usedByLabel(c: Pick<ModelComponent, "used_by">): string {
  const users = (c.used_by ?? []).filter((u) => u.trim() !== "");
  if (users.length === 0) return "";
  const list = users.length === 1 ? users[0] : `${users.slice(0, -1).join(", ")} and ${users[users.length - 1]}`;
  return `used by ${list}`;
}

export interface PickerChoice {
  value: string; // "" = no pick (the first found)
  label: string;
}

/** The dropdown: "First found (<name>)" for no pick, then every candidate. */
export function pickerChoices(picker: ModelPicker): PickerChoice[] {
  const first = picker.default ?? picker.options[0]?.name ?? "";
  const label = (name: string) => picker.options.find((o) => o.name === name)?.label ?? name;
  return [
    { value: "", label: `First found (${label(first)})` },
    ...picker.options.map((o) => ({ value: o.name, label: o.label })),
  ];
}

/** A pick that is not the one in effect fell back (gone or refused): say so. */
export function pickerFallback(picker: ModelPicker): string | null {
  if (picker.selected === null || picker.selected === picker.in_effect) return null;
  return picker.in_effect
    ? `Your pick ${picker.selected} is not usable: ${picker.in_effect} is used.`
    : `Your pick ${picker.selected} is not usable: the shipped default is used.`;
}

/** "Strength 0.9 · role camera-angle" style details of a LoRA. */
export function loraDetails(c: ModelComponent): string {
  const parts: string[] = [];
  if (c.role) parts.push(`role ${c.role}`);
  if (c.strength !== null && c.strength !== undefined) parts.push(`strength ${Number(c.strength.toFixed(3))}`);
  return parts.join(" · ");
}

/** The switch's label and when a change applies. */
export function switchLabel(c: ModelComponent): string {
  if (!c.switch) return "";
  const state = c.switch.on ? "on" : "off";
  const byDefault = c.switch.set ? "" : " (default)";
  return `${state}${byDefault}`;
}

// --- post-S13 L8: an image LoRA's switches per use ---------------------------------------------------------------

/** The state word of one use: "on" / "off", "(default)" when nobody switched it, "(earlier switch)" when the old
 * single switch stands for it; "n/a" when the LoRA's model cannot serve the use. */
export function useStateLabel(u: LoraUse): string {
  if (!u.available) return "n/a";
  const state = u.on ? "on" : "off";
  if (u.set) return state;
  return u.carried ? `${state} (earlier switch)` : `${state} (default)`;
}

/** The tooltip of one use's switch: why it is disabled, else its default and when a change applies. */
export function useTitle(u: LoraUse): string {
  if (!u.available) return `${u.label}: not available: ${u.reason ?? ""}`;
  const why = `default ${u.default_on ? "on" : "off"}: ${u.default_why}`;
  return `${u.label}: ${why}. A change applies at ${u.applies_to}.`;
}

/** The lines under the row: each use that cannot take the LoRA (disabled, with the reason) and each use where it is
 * on but its next job does not take it (why). */
export function useNotes(uses: LoraUse[]): string[] {
  const out: string[] = [];
  for (const u of uses) {
    if (!u.available) out.push(`${u.label}: not available: ${u.reason ?? ""}`);
    else if (u.on && !u.in_use && u.note) out.push(`${u.label}: ${u.note}`);
  }
  return out;
}
