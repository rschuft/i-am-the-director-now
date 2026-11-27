import { describe, expect, it } from "vitest";

import type { StorageCategory, StoragePlan } from "./api";
import { queuedNote } from "./queueRules";
import { actionButtons, categoryLine, keptLines, planSpaceLine, reportText, totalLine } from "./storageRules";

function cat(id: string, bytes: number, count: number, unit: string, action: string | null = null): StorageCategory {
  return { id, label: id, purpose: "p", bytes, files: count, count, unit, action, note: null };
}

describe("Settings > Storage (W7)", () => {
  it("says each category's count in its own unit and its size, and the total", () => {
    expect(categoryLine(cat("scenes", 3 * 1024 ** 3, 2, "scenes"))).toBe("2 scenes · 3.00 GB");
    expect(categoryLine(cat("cast", 2048, 1, "actors"))).toBe("1 actor · 2 KB");
    expect(categoryLine(cat("logs", 0, 0, "files"))).toBe("0 files · 0 bytes");
    expect(totalLine([cat("a", 1024 ** 2, 1, "files"), cat("b", 1024 ** 2, 1, "files")])).toBe("In all: 2.0 MB");
  });

  it("offers each cleanup once, on the first category it cleans", () => {
    const buttons = actionButtons([
      cat("training-leftovers", 1, 1, "trainings", "training-leftovers"),
      cat("trained-loras", 1, 1, "LoRAs"),
      cat("previews", 1, 1, "previews", "previews-caches"),
      cat("caches", 1, 1, "files", "previews-caches"),
    ]);
    expect([...buttons.entries()]).toEqual([
      ["training-leftovers", "training-leftovers"],
      ["previews-caches", "previews"],
    ]);
  });

  it("lists what goes, the space freed and what stays, then the result", () => {
    const plan: StoragePlan = {
      action: "retired-loras",
      title: "Remove retired LoRA versions",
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
