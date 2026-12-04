// Settings > Storage (pure; W7): the plain words of each kind of file the app writes, its size and count, and the
// cleanup confirmation and its result. The server measures and decides; these only explain.
// Since the Owner's request of 2026-11-28 ("Storage might need sub tabs."): one sub-tab per kind of file (the server's
// tabs: Actors & LoRAs, Scenes & history, Logs, Caches & leftovers), each with its size, what it holds and its
// clean-ups; the last one is remembered in this browser and "#settings/storage/<tab>" links open one.

import type { StorageCategory, StorageDisk, StoragePlan, StorageReport, StorageTab } from "./api";
import { bytesText } from "./timelineRules";

export const MEASURING_TEXT = "Measuring the folders… (a large scene library takes a few seconds)";

/** "3 scenes · 1.2 GB" (a category's count in its own unit, then its size). */
export function categoryLine(c: StorageCategory): string {
  const unit = c.count === 1 && c.unit.endsWith("s") ? c.unit.slice(0, -1) : c.unit;
  return `${c.count.toLocaleString("en-US")} ${unit} · ${bytesText(c.bytes)}`;
}

/** The total of every category. */
export function totalLine(categories: StorageCategory[]): string {
  return `In all: ${bytesText(categories.reduce((sum, c) => sum + c.bytes, 0))}`;
}

// --- the sub-tabs ------------------------------------------------------------------------------------------------

export const STORAGE_TAB_KEY = "iatdn.settings.storage.tab";

/** A sub-tab's size, as its button shows it. */
export function tabSize(tab: Pick<StorageTab, "bytes">): string {
  return bytesText(tab.bytes);
}

/** The categories a sub-tab holds, in the server's order. */
export function tabCategories(categories: StorageCategory[], tab: string): StorageCategory[] {
  return categories.filter((c) => c.tab === tab);
}

/** The sub-tab shown: the wanted one (a link's, a click's, the opening one) when there is one, else the first. */
export function activeStorageTab(ids: string[], wanted: string | null | undefined): string | null {
  if (wanted && ids.includes(wanted)) return wanted;
  return ids[0] ?? null;
}

/** #44: the sub-tab Storage opens on when the user has not chosen one in this window (a link or a click): while the
 * drive is short of free space (the line says to delete scenes), the one where scenes are deleted; else the one this
 * viewer last chose. Only the user's choice is remembered, never this offer. */
export function openingStorageTab(remembered: string | null, disk: Pick<StorageDisk, "low" | "room_tab"> | null): string | null {
  return disk?.low && disk.room_tab ? disk.room_tab : remembered;
}

/** The sub-tab an arrow key (or Home / End) moves to, wrapping round; null for any other key. */
export function nextStorageTab(ids: string[], current: string | null, key: string): string | null {
  if (ids.length === 0) return null;
  const at = Math.max(0, current === null ? 0 : ids.indexOf(current));
  if (key === "ArrowRight" || key === "ArrowDown") return ids[(at + 1) % ids.length];
  if (key === "ArrowLeft" || key === "ArrowUp") return ids[(at - 1 + ids.length) % ids.length];
  if (key === "Home") return ids[0];
  if (key === "End") return ids[ids.length - 1];
  return null;
}

/** The sub-tab this viewer last opened (null when none, or when storage cannot be read). */
export function rememberedStorageTab(storage: Pick<Storage, "getItem"> | null | undefined): string | null {
  try {
    return storage?.getItem(STORAGE_TAB_KEY) || null;
  } catch {
    return null;
  }
}

export function rememberStorageTab(storage: Pick<Storage, "setItem"> | null | undefined, id: string): void {
  try {
    storage?.setItem(STORAGE_TAB_KEY, id);
  } catch {
    // a private window or blocked storage: the sub-tab is simply not remembered
  }
}

// --- the clean-ups -----------------------------------------------------------------------------------------------

export const ACTION_LABELS: Record<string, string> = {
  "training-leftovers": "Remove finished trainings' leftovers…",
  "retired-loras": "Remove retired LoRA versions…",
  "previews-caches": "Clear starting-image previews…",
  "delete-actors": "Delete all actors…",
  "delete-history": "Delete history…",
  "delete-logs": "Delete logs…",
};

/** The clean-ups that delete what the user made (actors, history, logs): their buttons look like deletes. */
export function deletes(action: string): boolean {
  return action.startsWith("delete-");
}

/** The confirmation's space line. */
export function planSpaceLine(plan: StoragePlan): string {
  if (plan.items.length === 0) return "Nothing to remove now.";
  const n = plan.items.length;
  return `Frees ${bytesText(plan.bytes)} (${n} item${n === 1 ? "" : "s"}).`;
}

/** What stays, and why. */
export function keptLines(plan: StoragePlan): string[] {
  return plan.kept.map((k) => `Kept: ${k.label} (${k.reason}).`);
}

/** The result. */
export function reportText(r: StorageReport): string {
  const what = r.removed === 0 ? "Nothing was removed." : `Removed ${r.removed} item${r.removed === 1 ? "" : "s"}, freed ${bytesText(r.freed)}.`;
  const failed = r.failed.length > 0 ? ` Could not remove: ${r.failed.join("; ")} (in use; try again later).` : "";
  const notes = (r.notes ?? []).map((n) => ` ${n}`).join("");
  return what + failed + notes;
}
