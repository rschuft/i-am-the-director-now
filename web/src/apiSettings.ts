// Preferences and settings: sizes, holds, splitting, the next scene, the editable prompts and storage.

import { call, JSON_HEADERS } from "./apiCore";
import type { Profile, SceneHold, Size, SplitSetting } from "./apiState";
import type { DeleteReport } from "./apiTimeline";

// --- Settings > Storage (W7) -----------------------------------------------------------------------------------

export interface StorageCategory {
  id: string;
  label: string;
  purpose: string; // what it is for, in plain words
  bytes: number;
  files: number;
  count: number;
  unit: string; // what count counts (scenes, actors, trainings, versions, ...)
  action: string | null; // the cleanup that removes from it (null: none is offered)
  note: string | null;
  tab: string; // the sub-tab it sits on (W26)
}

/** A Storage sub-tab (W26): one kind of file, its size and its clean-ups. */
export interface StorageTab {
  id: string;
  label: string;
  holds: string; // what it holds, in plain words
  bytes: number;
  files: number;
  actions: { id: string; title: string }[];
}

export interface StoragePlan {
  action: string;
  title: string;
  confirm: string; // the confirming button's words ("Remove", "Delete history", ...)
  items: { label: string; bytes: number }[];
  bytes: number;
  kept: { label: string; reason: string }[];
  blocked: string | null;
}

export interface StorageReport extends StoragePlan {
  removed: number;
  freed: number;
  failed: string[];
  notes?: string[]; // what the report adds (a LoRA in use, a log emptied, the scene on screen ended)
  history?: DeleteReport; // Delete history: the delete of every scene (the page follows it as after any delete)
}

export function fetchStorage(): Promise<{ categories: StorageCategory[]; tabs: StorageTab[]; measured_ms: number }> {
  return call("/api/settings/storage");
}

export function fetchStoragePlan(action: string): Promise<StoragePlan> {
  return call(`/api/settings/storage/clean/${encodeURIComponent(action)}`);
}

export function runStorageClean(action: string): Promise<StorageReport> {
  return call("/api/settings/storage/clean", { method: "POST", body: JSON.stringify({ action }), headers: JSON_HEADERS });
}

export function patchPreferences(profile: Profile): Promise<unknown> {
  return call("/api/preferences", {
    method: "PATCH",
    body: JSON.stringify({ width: profile.width, height: profile.height, fps: profile.fps }),
    headers: { "Content-Type": "application/json" },
  });
}

// --- settings ----------------------------------------------------------------

export interface PromptSetting {
  id: string;
  label: string;
  description: string;
  text: string;
  sha256: string;
  default_text: string;
  default_sha256: string;
  edited: boolean;
  editable: boolean;
  max_chars: number;
  error: string | null;
  /** W22: the saved edit was written for an earlier reply form: the default is in effect, the edit is kept. */
  outdated: boolean;
  /** The kept text of an outdated edit (null: none). */
  outdated_text: string | null;
  /** The reply form's labels an edit must keep (empty: any valid text). */
  required: string[];
}

/** One identity-hold mechanism: the reference sheet (IC-LoRA Ingredients) or the MSR adapter. */
export interface HoldMechanism {
  id: "ingredients" | "msr";
  label: string;
  available: boolean;
  experimental?: boolean;
  note?: string;
}

/** Identity hold: the references condition renders through the chosen mechanism. */
export interface IdentityHold {
  enabled: boolean; // the preference
  available: boolean; // a usable reference adapter is loaded
  active: boolean; // enabled and available
  default?: boolean;
  adapter?: { id: string; sha256: string; method: string } | null;
  note?: string; // which adapter is loaded, or the plain reason there is none
  status: string;
  applies_to?: string;
  bundles?: { off: string; on: string; current: string } | null;
  reload_s?: number;
  reload_note?: string; // switching reloads the video model before the next segment
  mechanism?: "ingredients" | "msr" | null; // the mechanism in use (null: none loaded)
  mechanisms?: HoldMechanism[];
  caveat?: string | null; // the mechanism's measured limitation; null: the I5 caveat
  reference_sheet?: { id: string; sha256: string; method: string } | null;
  official_note?: string | null; // why Ingredients scenes start without it, on the other scenes' model (null: they do not)
}

/** Hold opening look: each segment's overall brightness and colour held to the scene's look. */
export interface ToneHold {
  enabled: boolean; // the preference
  default?: boolean;
  applies_to?: string;
  note?: string; // what the switch does in its current state
  caveat?: string; // the measured limitation (T1)
  direct_note?: string | null; // the direction hint with the director off (only while on)
}

export interface SettingsView {
  prompts: PromptSetting[];
  size: { next: Size; scene: Size | null; choices: Profile[]; applies_to: string };
  prompts_apply_to: string;
  identity_hold?: IdentityHold;
  tone_hold?: ToneHold | null;
  split?: SplitSetting | null;
}

/** The current scene's "Hold" switch. */
/** The GPU lane's early work: the indicator the status bar shows, the bundle the worker serves, the last action. */
export interface GpuView {
  indicator: "switching" | "loading_image_model" | "restarting" | null;
  label: string | null;
  serving: string | null;
  outstanding: { bundle: string | null; klein: boolean };
  last: Record<string, unknown> | null;
  recovery?: GpuRecovery | null; // after a GPU worker crash
}

/** After a GPU worker crash: restarting the worker, ready (the re-run renders and loads the video model itself)
 * or failed (it could not be restarted); the crashed revision and its automatic re-run; times in epoch seconds. */
export interface GpuRecovery {
  phase: "restarting" | "ready" | "failed";
  at: number;
  ready_at: number | null;
  revision: number | null;
  rerun: number | null;
}

/** The starting-image panel opened or closed, with its Hold choice (the GPU prepares the next scene). */
export function putNextScene(preparing: boolean, hold: boolean, download: boolean | null = null): Promise<{ gpu: GpuView | null }> {
  return call<{ gpu: GpuView | null }>("/api/next-scene", {
    method: "PUT",
    body: JSON.stringify(download === null ? { preparing, hold } : { preparing, hold, download }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putSceneHold(enabled: boolean, download: boolean | null = null): Promise<{ hold: SceneHold }> {
  return call<{ hold: SceneHold }>("/api/scene/hold", {
    method: "PUT",
    body: JSON.stringify(download === null ? { enabled } : { enabled, download }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putSplitDirections(enabled: boolean): Promise<{ split: SplitSetting }> {
  return call<{ split: SplitSetting }>("/api/settings/split-directions", {
    method: "PUT",
    body: JSON.stringify({ enabled }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putToneHold(enabled: boolean): Promise<{ tone_hold: ToneHold }> {
  return call<{ tone_hold: ToneHold }>("/api/settings/tone-hold", {
    method: "PUT",
    body: JSON.stringify({ enabled }),
    headers: { "Content-Type": "application/json" },
  });
}

export function putIdentityHold(
  enabled: boolean,
  mechanism?: string,
  download: boolean | null = null,
): Promise<{ identity_hold: IdentityHold }> {
  return call<{ identity_hold: IdentityHold }>("/api/settings/identity-hold", {
    method: "PUT",
    body: JSON.stringify({ enabled, ...(mechanism ? { mechanism } : {}), ...(download === null ? {} : { download }) }),
    headers: { "Content-Type": "application/json" },
  });
}

export function fetchSettings(): Promise<SettingsView> {
  return call<SettingsView>("/api/settings");
}

export function putPrompt(id: string, text: string): Promise<PromptSetting> {
  return call<PromptSetting>(`/api/settings/prompts/${encodeURIComponent(id)}`, {
    method: "PUT",
    body: JSON.stringify({ text }),
    headers: { "Content-Type": "application/json" },
  });
}

export function restorePrompt(id: string): Promise<PromptSetting> {
  return call<PromptSetting>(`/api/settings/prompts/${encodeURIComponent(id)}/restore`, {
    method: "POST",
    body: "{}",
    headers: { "Content-Type": "application/json" },
  });
}
