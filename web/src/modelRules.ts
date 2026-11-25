// Settings > Models in use (post-S13 U5): the plain words the panel shows for each model component. Pure.
// The Owner's requests of 2026-11-24: see which model paths were used, pick among several, and fall back to the first
// found (then the shipped default) when a pick disappears.

import type { ModelComponent, ModelPicker } from "./api";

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

/** Whether the running process has this file: "loaded", "not loaded: <what is>", or "" when unknown. */
export function loadedLabel(c: ModelComponent): string {
  if (c.loaded === true) return "loaded";
  if (c.loaded === false) return c.loaded_path ? `not loaded yet (loaded now: ${c.loaded_path})` : "not loaded";
  return "";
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
