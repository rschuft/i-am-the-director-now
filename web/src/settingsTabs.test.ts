import { describe, expect, it } from "vitest";
import {
  DEFAULT_TAB,
  SETTINGS_TABS,
  TAB_STORAGE_KEY,
  nextTab,
  placeFromHash,
  rememberTab,
  rememberedTab,
  settingsHash,
  settingsPath,
  tabFromHash,
} from "./settingsTabs";

// The Settings window's tabs (the Owner's request of 2026-11-24).
describe("the Settings tabs", () => {
  it("group every section once, in plain words", () => {
    expect(SETTINGS_TABS.map((t) => t.label)).toEqual(["General", "Models", "Prompts", "Storage"]);
    const sections = SETTINGS_TABS.flatMap((t) => t.sections);
    expect(new Set(sections).size).toBe(sections.length);
    expect(sections).toEqual([
      "Render size",
      "Segment length",
      "Parts of a direction",
      "Models in use",
      "Prompts",
      "Actors & LoRAs",
      "Scenes & history",
      "Logs",
      "Caches & leftovers",
    ]);
  });

  it("remember the last tab per viewer and survive storage that throws", () => {
    const store = new Map<string, string>();
    const storage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) };
    expect(rememberedTab(storage)).toBe(DEFAULT_TAB);
    rememberTab(storage, "models");
    expect(store.get(TAB_STORAGE_KEY)).toBe("models");
    expect(rememberedTab(storage)).toBe("models");
    store.set(TAB_STORAGE_KEY, "nonsense");
    expect(rememberedTab(storage)).toBe(DEFAULT_TAB);
    const broken = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
    };
    expect(rememberedTab(broken)).toBe(DEFAULT_TAB);
    expect(() => rememberTab(broken, "prompts")).not.toThrow();
    expect(rememberedTab(null)).toBe(DEFAULT_TAB);
  });

  it("move with the arrow keys, Home and End, wrapping round", () => {
    expect(nextTab("general", "ArrowRight")).toBe("models");
    expect(nextTab("general", "ArrowLeft")).toBe("storage");
    expect(nextTab("storage", "ArrowRight")).toBe("general");
    expect(nextTab("models", "ArrowDown")).toBe("prompts");
    expect(nextTab("models", "Home")).toBe("general");
    expect(nextTab("models", "End")).toBe("storage");
    expect(nextTab("models", "Enter")).toBeNull();
  });

  it("open from a deep link and name places by their tab", () => {
    expect(tabFromHash("#settings/prompts")).toBe("prompts");
    expect(tabFromHash("#settings/identity")).toBe(""); // W49: the Identity and look tab is gone: Settings opens
    expect(tabFromHash("#settings")).toBe("");
    expect(tabFromHash("#settings/unknown")).toBe("");
    expect(tabFromHash("#scene")).toBeNull();
    expect(tabFromHash("")).toBeNull();
    expect(settingsHash("models")).toBe("#settings/models");
    // a place inside a tab (the Models tab's group)
    expect(tabFromHash("#settings/models/image")).toBe("models");
    expect(placeFromHash("#settings/models/image")).toBe("image");
    expect(placeFromHash("#settings/models")).toBeNull();
    expect(placeFromHash("#settings/models/")).toBeNull();
    expect(placeFromHash("#settings")).toBeNull();
    expect(placeFromHash("#settings/unknown/image")).toBeNull();
    expect(placeFromHash("#scene/models/image")).toBeNull();
    expect(placeFromHash("#settings/models/a%20b")).toBe("a b");
    expect(placeFromHash("#settings/models/%E0%A4%A")).toBe("%E0%A4%A"); // not decodable: as written
    expect(settingsHash("models", "director")).toBe("#settings/models/director");
    expect(placeFromHash(settingsHash("models", "a b"))).toBe("a b");
    expect(settingsPath("general", "Segment length")).toBe("Settings → General → Segment length");
    expect(settingsPath("models")).toBe("Settings → Models");
  });
});
