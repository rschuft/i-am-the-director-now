import { describe, expect, it } from "vitest";

import type { StorageCategory, StoragePlan } from "./api";
import { queuedNote } from "./queueRules";
import {
  ACTION_LABELS,
  activeStorageTab,
  categoryLine,
  deletes,
  keptLines,
  nextStorageTab,
  openingStorageTab,
  planSpaceLine,
  rememberedStorageTab,
  rememberStorageTab,
  reportText,
  STORAGE_TAB_KEY,
  tabCategories,
  totalLine,
} from "./storageRules";

function cat(id: string, bytes: number, count: number, unit: string, action: string | null = null, tab = "caches"): StorageCategory {
  return { id, label: id, purpose: "p", bytes, files: count, count, unit, action, note: null, tab };
}

describe("Settings > Storage (W7)", () => {
  it("says each category's count in its own unit and its size, and the total", () => {
    expect(categoryLine(cat("scenes", 3 * 1024 ** 3, 2, "scenes"))).toBe("2 scenes · 3.00 GB");
    expect(categoryLine(cat("cast", 2048, 1, "actors"))).toBe("1 actor · 2 KB");
    expect(categoryLine(cat("logs", 0, 0, "files"))).toBe("0 files · 0 bytes");
    expect(totalLine([cat("a", 1024 ** 2, 1, "files"), cat("b", 1024 ** 2, 1, "files")])).toBe("In all: 2.0 MB");
  });

  it("puts each category on its sub-tab and moves between the sub-tabs (W26)", () => {
    const all = [cat("scenes", 1, 1, "scenes", "delete-history", "history"), cat("cast", 1, 1, "actors", "delete-actors", "actors"), cat("logs", 1, 1, "files", "delete-logs", "logs")];
    expect(tabCategories(all, "actors").map((c) => c.id)).toEqual(["cast"]);
    const ids = ["actors", "history", "logs", "caches"];
    expect(activeStorageTab(ids, "logs")).toBe("logs");
    expect(activeStorageTab(ids, "gone")).toBe("actors");
    expect(activeStorageTab([], null)).toBeNull();
    // #44: while the drive is short, Storage opens where scenes are deleted; else on the remembered tab
    const short = { low: true, room_tab: "history" };
    expect(openingStorageTab("logs", short)).toBe("history");
    expect(openingStorageTab(null, short)).toBe("history");
    expect(openingStorageTab("logs", { ...short, low: false })).toBe("logs");
    expect(openingStorageTab(null, { ...short, low: false })).toBeNull();
    expect(openingStorageTab("logs", null)).toBe("logs"); // the free space could not be read
    expect(nextStorageTab(ids, "caches", "ArrowRight")).toBe("actors");
    expect(nextStorageTab(ids, "actors", "ArrowLeft")).toBe("caches");
    expect(nextStorageTab(ids, "history", "End")).toBe("caches");
    expect(nextStorageTab(ids, "history", "a")).toBeNull();
    const store = new Map<string, string>();
    const storage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) };
    expect(rememberedStorageTab(storage)).toBeNull();
    rememberStorageTab(storage, "logs");
    expect(store.get(STORAGE_TAB_KEY)).toBe("logs");
    expect(rememberedStorageTab(storage)).toBe("logs");
    const broken = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } };
    expect(rememberedStorageTab(broken)).toBeNull();
    expect(() => rememberStorageTab(broken, "logs")).not.toThrow();
  });

  it("names every clean-up in plain words and marks the deletes", () => {
    expect(ACTION_LABELS["delete-actors"]).toBe("Delete all actors…");
    expect(ACTION_LABELS["delete-history"]).toBe("Delete history…");
    expect(ACTION_LABELS["delete-logs"]).toBe("Delete logs…");
    expect(["delete-actors", "delete-history", "delete-logs"].every(deletes)).toBe(true);
    expect(deletes("previews-caches")).toBe(false);
  });

  it("lists what goes, the space freed and what stays, then the result", () => {
    const plan: StoragePlan = {
      action: "retired-loras",
      title: "Remove retired LoRA versions",
      confirm: "Remove",
      items: [{ label: "Wren's earlier LoRA wren-0001", bytes: 5 * 1024 ** 2 }],
      bytes: 5 * 1024 ** 2,
      kept: [{ label: "LoRA hand-1", reason: "not made by this app: left as it is" }],
      blocked: null,
    };
    expect(planSpaceLine(plan)).toBe("Frees 5.0 MB (1 item).");
    expect(planSpaceLine({ ...plan, items: [], bytes: 0 })).toBe("Nothing to remove now.");
    expect(keptLines(plan)).toEqual(["Kept: LoRA hand-1 (not made by this app: left as it is)."]);
    expect(reportText({ ...plan, removed: 1, freed: plan.bytes, failed: [] })).toBe("Removed 1 item, freed 5.0 MB.");
    expect(reportText({ ...plan, removed: 0, freed: 0, failed: ["x"] })).toBe("Nothing was removed. Could not remove: x (in use; try again later).");
    const note = "gpu-worker.log is being written now: it was emptied, not deleted.";
    expect(reportText({ ...plan, removed: 1, freed: plan.bytes, failed: [], notes: [note] })).toBe(`Removed 1 item, freed 5.0 MB. ${note}`);
  });
});

describe("the queue strip is the one place for queue status (W6b)", () => {
  it("marks an acknowledgement that only says the place in the queue", () => {
    expect(queuedNote(3, false)).toBe(true);
    expect(queuedNote(1, true)).toBe(true);
    expect(queuedNote(1, false)).toBe(false); // "Directing: it joins the scene as soon as it is ready." stays
    expect(queuedNote(null, false)).toBe(false);
  });
});
