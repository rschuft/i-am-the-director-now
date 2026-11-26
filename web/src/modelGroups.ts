// Settings > Models, broken down (post-S13 U1, the Owner's request of 2026-11-25: "In the settings, the models section
// is huge and needs to be broken down a bit."). Pure: one view per model group the API returns (a sub-tab each, the
// last one remembered in this browser, "#settings/models/<group>" links, the arrow keys), each model's LoRAs under it,
// and what a row shows at a glance (name, source, state, picker, anything that needs the Owner's attention) versus what
// waits behind its "Details" disclosure (paths, parts, notes, moves, LoRA details). No new semantics: every word comes
// from the API's view (domain/models_in_use.py) or modelRules.ts.
// Post-S13 S1: the part files of the model in use (``part_of``) are shown under its row, listed once.

import type { ModelComponent, ModelGroup, ModelsView } from "./api";
import { loraDetails, pickerFallback, useNotes } from "./modelRules";

// --- the group sub-tabs ------------------------------------------------------------------------------------------

export const GROUP_STORAGE_KEY = "iatdn.settings.models.group";

/** A group's short tab name: its title up to the first parenthesis ("Language (the director, on the CPU)" ->
 * "Language"). */
export function groupLabel(group: Pick<ModelGroup, "title" | "id">): string {
  const cut = group.title.indexOf(" (");
  const label = (cut > 0 ? group.title.slice(0, cut) : group.title).trim();
  return label || group.id;
}

/** The rest of a group's title, for its tab's tooltip ("the director, on the CPU"); null when there is none. */
export function groupHint(group: Pick<ModelGroup, "title">): string | null {
  const match = /\((.*)\)\s*$/.exec(group.title);
  return match ? match[1] : null;
}

export function groupIds(view: Pick<ModelsView, "groups"> | null | undefined): string[] {
  return view ? view.groups.map((g) => g.id) : [];
}

/** The group this viewer last opened (null when none, or when storage cannot be read). */
export function rememberedGroup(storage: Pick<Storage, "getItem"> | null | undefined): string | null {
  try {
    const value = storage?.getItem(GROUP_STORAGE_KEY);
    return value ? value : null;
  } catch {
    return null;
  }
}

export function rememberGroup(storage: Pick<Storage, "setItem"> | null | undefined, id: string): void {
  try {
    storage?.setItem(GROUP_STORAGE_KEY, id);
  } catch {
    // a private window or blocked storage: the group is simply not remembered
  }
}

/** The group shown: the wanted one (a link's, a click's, the remembered one) when the view has it, else the first. */
export function activeGroup(ids: string[], wanted: string | null | undefined): string | null {
  if (wanted && ids.includes(wanted)) return wanted;
  return ids[0] ?? null;
}

/** The group an arrow key (or Home / End) moves to, wrapping round; null for any other key. */
export function nextGroup(ids: string[], current: string | null, key: string): string | null {
  if (ids.length === 0) return null;
  const at = Math.max(0, current === null ? 0 : ids.indexOf(current));
  if (key === "ArrowRight" || key === "ArrowDown") return ids[(at + 1) % ids.length];
  if (key === "ArrowLeft" || key === "ArrowUp") return ids[(at - 1 + ids.length) % ids.length];
  if (key === "Home") return ids[0];
  if (key === "End") return ids[ids.length - 1];
  return null;
}

// --- LoRAs under their model -------------------------------------------------------------------------------------

/** A LoRA row: an image LoRA (its per-use switches, ``lora-on:<model>:<name>``), a video LoRA (``lora:<id>``), a
 * video LoRA the app does not load (``refused:lora/...``, ``refused:trained/...``), or a LoRA role the image model has
 * none for (``image-lora:<family>:<role>``). */
export function isLora(c: ModelComponent): boolean {
  return (
    c.uses !== undefined ||
    c.role !== null ||
    c.id.startsWith("lora:") ||
    c.id.startsWith("lora-on:") ||
    c.id.startsWith("image-lora:") ||
    c.id === "refused:lora" ||
    c.id.startsWith("refused:lora/") ||
    c.id.startsWith("refused:trained/")
  );
}

/** The model folder an image LoRA is for (its switch key names it: ``lora-on:<model>:<name>``); null otherwise. */
export function loraBase(c: ModelComponent): string | null {
  if (!c.id.startsWith("lora-on:")) return null;
  const base = c.id.split(":")[1];
  return base ? base : null;
}

function folderName(path: string | null): string | null {
  if (!path) return null;
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : null;
}

/** A model (not a single file): a component with parts, listed by itself or as part rows (post-S13 S1). */
function isModel(c: ModelComponent, owners: Set<string>): boolean {
  return !isLora(c) && ((c.parts?.length ?? 0) > 0 || owners.has(c.id));
}

export interface ModelRowItem {
  component: ModelComponent;
  parts: ModelComponent[]; // post-S13 S1: its part files (each with its picker, loaded state, notes), in the API's order
  loras: ModelComponent[]; // its LoRAs, in the API's order
}

export interface GroupLayout {
  rows: ModelRowItem[]; // every component that is neither a LoRA nor a part of a model shown, in the API's order
  loose: ModelComponent[]; // LoRAs of a model this group does not show
}

/** A part file shown under its model (post-S13 S1, the Owner's report of 2026-11-25: "Language model and director
 * model both list and seem to show the same model override"): the model row the API names exists in the group. */
function partOwner(c: ModelComponent, ids: Set<string>): string | null {
  return c.part_of && ids.has(c.part_of) && c.part_of !== c.id ? c.part_of : null;
}

/** A group's rows, each part file and LoRA under its model: a part file under the model the API names (``part_of``;
 * a part whose model is not shown is a row of its own), an image LoRA under the model whose folder its key names, any
 * other LoRA under the group's model in use (a video LoRA is fused into the bundle of the video model in use; an image
 * LoRA role without a LoRA is the image model's). A LoRA whose model is not shown stays in ``loose``. */
export function arrangeGroup(group: Pick<ModelGroup, "components">): GroupLayout {
  const ids = new Set(group.components.map((c) => c.id));
  const owners = new Set(group.components.map((c) => partOwner(c, ids)).filter((o): o is string => o !== null));
  const rows: ModelRowItem[] = group.components
    .filter((c) => !isLora(c) && partOwner(c, ids) === null)
    .map((c) => ({ component: c, parts: [], loras: [] }));
  for (const c of group.components) {
    const owner = isLora(c) ? null : partOwner(c, ids);
    if (owner !== null) rows.find((r) => r.component.id === owner)?.parts.push(c);
  }
  const primary = rows.find((r) => isModel(r.component, owners) && r.component.state === "in use");
  const loose: ModelComponent[] = [];
  for (const c of group.components) {
    if (!isLora(c)) continue;
    const base = loraBase(c);
    const owner =
      base !== null ? rows.find((r) => isModel(r.component, owners) && folderName(r.component.path) === base) : primary;
    if (owner) owner.loras.push(c);
    else loose.push(c);
  }
  return { rows, loose };
}

/** A LoRA's name under its model: the label without " of <model> (<family>)", which the row above already says. */
export function loraName(c: ModelComponent): string {
  const base = loraBase(c);
  if (!base) return c.label;
  const at = c.label.indexOf(` of ${base} (`);
  if (at < 0) return c.label;
  let depth = 0;
  for (let i = at + base.length + 4; i < c.label.length; i += 1) {
    if (c.label[i] === "(") depth += 1;
    else if (c.label[i] === ")" && --depth === 0) return c.label.slice(0, at) + c.label.slice(i + 1); // "(Qwen-Image-Edit (2509 / 2511))"
  }
  return c.label;
}

// --- what a row shows at a glance, and what waits behind "Details" ------------------------------------------------

/** States that need the Owner's attention: their reason stays visible. */
export const ATTENTION_STATES = ["refused", "rejected", "fallback", "not installed"];

/** The lines a row shows without opening its details: why a refused / fallen-back / missing component is so (its
 * "not used: ..." notes, else all its notes), and an override refused for a slot whose default is used instead. A
 * picker whose pick fell back is :func:`pickerFallback` (also always visible). */
export function attentionLines(c: ModelComponent): string[] {
  const refusedOverride = c.notes.filter((n) => n.startsWith("the override is refused"));
  if (!ATTENTION_STATES.includes(c.state)) return refusedOverride;
  const notUsed = c.notes.filter((n) => n.startsWith("not used"));
  const reasons = notUsed.length > 0 ? notUsed : c.notes.filter((n) => n.trim() !== "");
  return [...reasons, ...refusedOverride.filter((n) => !reasons.includes(n))];
}

/** The notes behind the disclosure: every note not already shown at a glance. */
export function detailNotes(c: ModelComponent): string[] {
  const shown = new Set(attentionLines(c));
  return c.notes.filter((n) => n.trim() !== "" && !shown.has(n));
}

/** Whether the row needs the Owner's attention (its group's tab is marked). */
export function needsAttention(c: ModelComponent): boolean {
  return attentionLines(c).length > 0 || (c.picker !== null && pickerFallback(c.picker) !== null);
}

/** The group-wide lines that need the Owner's attention, shown red under the group's status line (post-S13 A1: the
 * video picks that could not be selected). */
export function groupAttentionLines(group: Pick<ModelGroup, "attention">): string[] {
  return (group.attention ?? []).filter((n) => n.trim() !== "");
}

/** Whether the group's tab is marked: exactly when its panel shows something red, a group-wide attention line or a row
 * that needs attention (post-S13 A1, the Owner's report of 2026-11-25: the Video tab was marked with nothing on screen
 * alerting). A pending bundle switch is information (the bold status sentence), not attention: it resolves itself at
 * the next scene start (the director's, at the next launch). */
export function groupNeedsAttention(group: ModelGroup): boolean {
  return groupAttentionLines(group).length > 0 || group.components.some(needsAttention);
}

/** Whether the row has anything behind its disclosure. */
export function hasDetails(c: ModelComponent): boolean {
  return (
    !!c.path ||
    !!c.loaded_path ||
    (c.parts?.length ?? 0) > 0 ||
    loraDetails(c) !== "" ||
    detailNotes(c).length > 0 ||
    (c.uses ? useNotes(c.uses).length > 0 : false) ||
    !!c.move_to ||
    !!c.picker
  );
}

// --- the group-wide notes ----------------------------------------------------------------------------------------

/** The short warning lines above the sub-tabs (the lists themselves wait in "How models are chosen"). */
export function notesWarnings(view: Pick<ModelsView, "moves" | "unassigned">): string[] {
  const out: string[] = [];
  const moves = view.moves.length;
  if (moves > 0) {
    out.push(
      `${moves} model folder${moves === 1 ? " is" : "s are"} in the old folder layout (used as before): ` +
        `“How models are chosen” says where to move ${moves === 1 ? "it" : "them"}.`,
    );
  }
  const unused = view.unassigned.length;
  if (unused > 0) {
    out.push(`${unused} entr${unused === 1 ? "y" : "ies"} in the overrides folder ${unused === 1 ? "is" : "are"} not used: see “How models are chosen”.`);
  }
  return out;
}
