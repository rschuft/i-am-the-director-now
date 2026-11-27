// Settings > Storage (pure; W7): the plain words of each kind of file the app writes, its size and count, and the
// cleanup confirmation and its result. The server measures and decides; these only explain.

import type { StorageCategory, StoragePlan, StorageReport } from "./api";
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

/** Each cleanup's button once (on the first category it cleans), with its label. */
export function actionButtons(categories: StorageCategory[]): Map<string, string> {
  const seen = new Map<string, string>();
  for (const c of categories) {
    if (c.action && !seen.has(c.action)) seen.set(c.action, c.id);
  }
  return seen;
}

export const ACTION_LABELS: Record<string, string> = {
  "training-leftovers": "Remove leftovers…",
  "retired-loras": "Remove retired versions…",
  "previews-caches": "Clear previews and caches…",
};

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
  return what + failed;
}
