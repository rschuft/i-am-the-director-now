// The Settings window's tabs (addition, the Owner's request of 2026-11-24: "The settings modal could
// benefit from tab navigation for the conceptual groupings of concerns."). Pure: the tabs and what each holds, the
// remembered tab (this browser), the arrow keys, and the deep links ("#settings/<tab>") other texts point to. Since
// a link can also name a place inside a tab ("#settings/models/<group>": a model group's sub-tab).

export type SettingsTab = "general" | "identity" | "models" | "prompts" | "storage";

export interface SettingsTabInfo {
  id: SettingsTab;
  label: string;
  sections: string[]; // the sections it holds, in order (their headings)
}

export const SETTINGS_TABS: SettingsTabInfo[] = [
  { id: "general", label: "General", sections: ["Render size", "Segment length", "Parts of a direction"] },
  { id: "identity", label: "Identity and look", sections: ["Identity hold", "Hold opening look"] },
  { id: "models", label: "Models", sections: ["Models in use"] },
  { id: "prompts", label: "Prompts", sections: ["Prompts"] },
  { id: "storage", label: "Storage", sections: ["Actors & LoRAs", "Scenes & history", "Logs", "Caches & leftovers"] },
];

export const DEFAULT_TAB: SettingsTab = "general";
export const TAB_STORAGE_KEY = "iatdn.settings.tab";
const HASH_PREFIX = "#settings";

export function isTab(value: unknown): value is SettingsTab {
  return SETTINGS_TABS.some((t) => t.id === value);
}

export function tabLabel(tab: SettingsTab): string {
  return SETTINGS_TABS.find((t) => t.id === tab)?.label ?? tab;
}

/** The last tab this viewer opened (the default when none, or when storage cannot be read). */
export function rememberedTab(storage: Pick<Storage, "getItem"> | null | undefined): SettingsTab {
  try {
    const value = storage?.getItem(TAB_STORAGE_KEY);
    return isTab(value) ? value : DEFAULT_TAB;
  } catch {
    return DEFAULT_TAB;
  }
}

export function rememberTab(storage: Pick<Storage, "setItem"> | null | undefined, tab: SettingsTab): void {
  try {
    storage?.setItem(TAB_STORAGE_KEY, tab);
  } catch {
    // a private window or blocked storage: the tab is simply not remembered
  }
}

/** The tab an arrow key (or Home / End) moves to in the tab list, wrapping round; null for any other key. */
export function nextTab(current: SettingsTab, key: string): SettingsTab | null {
  const ids = SETTINGS_TABS.map((t) => t.id);
  const at = Math.max(0, ids.indexOf(current));
  if (key === "ArrowRight" || key === "ArrowDown") return ids[(at + 1) % ids.length];
  if (key === "ArrowLeft" || key === "ArrowUp") return ids[(at - 1 + ids.length) % ids.length];
  if (key === "Home") return ids[0];
  if (key === "End") return ids[ids.length - 1];
  return null;
}

/** A deep link's target: ``#settings`` (open, the remembered tab: "") or ``#settings/<tab>[/<place>]``; null: not a
 * link. */
export function tabFromHash(hash: string): SettingsTab | "" | null {
  if (hash === HASH_PREFIX || hash === `${HASH_PREFIX}/`) return "";
  if (!hash.startsWith(`${HASH_PREFIX}/`)) return null;
  const tab = hash.slice(HASH_PREFIX.length + 1).split("/")[0];
  return isTab(tab) ? tab : "";
}

/** The place inside the tab a deep link names (``#settings/models/<group>`` -> the group id); null when
 * the link names none (or no tab). */
export function placeFromHash(hash: string): string | null {
  if (!tabFromHash(hash)) return null;
  const rest = hash.slice(HASH_PREFIX.length + 1).split("/").slice(1).join("/");
  if (!rest) return null;
  try {
    return decodeURIComponent(rest);
  } catch {
    return rest;
  }
}

export function settingsHash(tab: SettingsTab, place?: string): string {
  return place ? `${HASH_PREFIX}/${tab}/${encodeURIComponent(place)}` : `${HASH_PREFIX}/${tab}`;
}

/** How texts elsewhere name a place in Settings: "Settings → Identity and look → Identity hold". */
export function settingsPath(tab: SettingsTab, section?: string): string {
  return ["Settings", tabLabel(tab), ...(section ? [section] : [])].join(" → ");
}
