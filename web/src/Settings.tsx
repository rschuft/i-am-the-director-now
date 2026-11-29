// The Settings window: the render size for the next new scene, the segment length (W38: the longest segment and
// predicting the length, from the next segment), identity hold
// , hold opening look, the models in use with their pickers and the editable
// built-in prompts, each with "Restore original". Since the Owner's request of 2026-11-24 ("tab navigation for the
// conceptual groupings of concerns") its sections sit on tabs (settingsTabs.ts): General, Identity and look, Models,
// Prompts, Storage; the last tab is remembered in this browser and "#settings/<tab>" links open a tab;
// the Models tab has a sub-tab per model group ("#settings/models/<group>" links open one; ModelsInUse.tsx), and the
// Storage tab one per kind of file ("#settings/storage/<tab>"; Storage.tsx), where every scene is deleted too.
// Everything is read and written through the local API; a prompt edit applies at the next direction,
// identity hold and hold opening look at the next segment, a size at the next new scene.

import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import {
  ApiError,
  fetchSettings,
  patchPreferences,
  putPrompt,
  putSegmentLength,
  putSplitDirections,
  putToneHold,
  restorePrompt,
  type IdentityHold,
  type Profile,
  type PromptSetting,
  type SegmentLengthSetting,
  type SettingsView,
  type SplitSetting,
  type StateSnapshot,
  type StorageReport,
  type ToneHold,
} from "./api";
import { StoragePanel } from "./Storage";
import { SETTINGS_TABS, nextTab, rememberTab, rememberedTab, type SettingsTab } from "./settingsTabs";
import { ModelsInUseSection } from "./ModelsInUse";
import { segmentLengthNote, splitNote } from "./partRules";
import { outdatedNote, promptState, restoreTitle } from "./promptRules";
import { IdentityHoldSwitch } from "./IdentityHold";
import { toneHoldCaveat, toneHoldNote } from "./toneRules";
import { fetchHub, type HubStatus } from "./apiDownloads";
import { HubSection } from "./HubSignIn";
import { putTips } from "./apiStoryboard";
import { Tip, useTips } from "./Tip";

function message(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}

function sizeLabel(p: { width: number; height: number }): string {
  return `${p.width}×${p.height}`;
}

interface SettingsDialogProps {
  snapshot: StateSnapshot | null;
  onClose: () => void;
  onToneHold?: () => void; // the switch changed (the page refreshes its direction hint)
  onIdentityHold?: () => void; // identity hold changed (the page re-reads its state: the References panels follow)
  tab?: SettingsTab | null; // a deep link's tab (null: the tab this viewer last opened)
  place?: string | null; // a deep link's place inside its tab (the Models tab: a model group's id; Storage: a sub-tab)
  onCleaned?: (report: StorageReport) => void; // a Storage clean-up ran (the page follows a deleted history or cast)
}

function browserStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

export function SettingsDialog({ snapshot, onClose, onToneHold, onIdentityHold, tab: linked = null, place = null, onCleaned }: SettingsDialogProps) {
  const [settings, setSettings] = useState<SettingsView | null>(null);
  // W16c: the Hugging Face sign-in (General): signed in or not, Sign in / Sign out. Never the token.
  const [hub, setHub] = useState<HubStatus | null>(null);
  useEffect(() => {
    void fetchHub().then(setHub).catch(() => setHub(null));
  }, []);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<SettingsTab>(() => linked ?? rememberedTab(browserStorage()));
  const dialog = useRef<HTMLDivElement>(null);
  const tabRefs = useRef<Partial<Record<SettingsTab, HTMLButtonElement | null>>>({});

  useEffect(() => {
    if (linked) setTab(linked); // a link followed while the window is open
  }, [linked]);
  useEffect(() => rememberTab(browserStorage(), tab), [tab]);

  const onTabKey = (event: KeyboardEvent<HTMLDivElement>) => {
    const next = nextTab(tab, event.key);
    if (!next) return;
    event.preventDefault();
    setTab(next);
    tabRefs.current[next]?.focus();
  };

  useEffect(() => {
    let live = true;
    fetchSettings()
      .then((view) => live && setSettings(view))
      .catch((err) => live && setError(message(err)));
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    dialog.current?.focus();
    const onKey = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const replacePrompt = (updated: PromptSetting) =>
    setSettings((s) => (s ? { ...s, prompts: s.prompts.map((p) => (p.id === updated.id ? updated : p)) } : s));

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-title"
        data-testid="settings"
        tabIndex={-1}
        ref={dialog}
      >
        <div className="modal-head">
          <h2 id="settings-title">Settings</h2>
          <button type="button" className="secondary small" data-testid="settings-close" onClick={onClose}>
            Close
          </button>
        </div>
        <div className="settings-tabs" role="tablist" aria-label="Settings" data-testid="settings-tabs" onKeyDown={onTabKey}>
          {SETTINGS_TABS.map((t) => (
            <button
              key={t.id}
              ref={(el) => {
                tabRefs.current[t.id] = el;
              }}
              type="button"
              role="tab"
              id={`settings-tab-${t.id}`}
              aria-selected={tab === t.id}
              aria-controls={`settings-panel-${t.id}`}
              tabIndex={tab === t.id ? 0 : -1}
              className={`settings-tab ${tab === t.id ? "on" : ""}`}
              data-testid={`settings-tab-${t.id}`}
              title={t.sections.join(", ")}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
        {error && <p className="field-error">{error}</p>}
        <div
          className="settings-panel"
          role="tabpanel"
          id={`settings-panel-${tab}`}
          aria-labelledby={`settings-tab-${tab}`}
          data-testid="settings-panel"
          data-tab={tab}
          tabIndex={0}
        >
          {!settings && !error && tab !== "storage" && <p className="field-note">Loading…</p>}
          {settings && tab === "general" && (
            <>
              <SizeSection settings={settings} snapshot={snapshot} onChanged={(next) => setSettings({ ...settings, size: { ...settings.size, next } })} />
              {settings.segment_length && (
                <SegmentLengthSection
                  setting={settings.segment_length}
                  onChanged={(segment_length, split) =>
                    setSettings((s) => (s ? { ...s, segment_length, split: split ?? s.split } : s))
                  }
                />
              )}
              {settings.split && (
                <SplitSection split={settings.split} onChanged={(split) => setSettings({ ...settings, split })} />
              )}
              <HubSection status={hub} onChanged={setHub} />
              <TipsSection />
            </>
          )}
          {settings && tab === "identity" && (
            <>
              <IdentityHoldSection
                hold={settings.identity_hold ?? null}
                onChanged={(hold) => {
                  setSettings({ ...settings, identity_hold: hold });
                  onIdentityHold?.();
                }}
              />
              {settings.tone_hold && (
                <ToneHoldSection
                  hold={settings.tone_hold}
                  onChanged={(hold) => {
                    setSettings({ ...settings, tone_hold: hold });
                    onToneHold?.();
                  }}
                />
              )}
            </>
          )}
          {tab === "models" && (
            <>
              <div className="settings-tips" data-testid="models-tips">
                <Tip id="models-4bit" />
                <Tip id="models-switches" />
                <Tip id="models-lora-off" />
              </div>
              <ModelsInUseSection group={linked === "models" ? place : null} />
            </>
          )}
          {settings && tab === "prompts" && (
            <section className="settings-section" data-testid="settings-prompts">
              <h3>Prompts</h3>
              <p className="field-note">
                An edit applies from the next direction, never to a render already running. “Restore original”
                brings back the shipped text.
              </p>
              {settings.prompts.map((p) => (
                <PromptEditor key={p.id} prompt={p} onSaved={replacePrompt} />
              ))}
            </section>
          )}
          {tab === "storage" && <StoragePanel tab={linked === "storage" ? place : null} onCleaned={onCleaned} />}
        </div>
      </div>
    </div>
  );
}

function SizeSection({
  settings,
  snapshot,
  onChanged,
}: {
  settings: SettingsView;
  snapshot: StateSnapshot | null;
  onChanged: (next: { width: number; height: number }) => void;
}) {
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const next = settings.size.next;
  const scene = snapshot && snapshot.epoch_status !== "none" ? (snapshot.scene_size ?? settings.size.scene) : null;

  const choose = async (p: Profile) => {
    const previous = next;
    setSaving(true);
    setError(null);
    onChanged({ width: p.width, height: p.height }); // shown at once; reverted if the server refuses it
    try {
      await patchPreferences(p);
    } catch (err) {
      onChanged(previous);
      setError(message(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="settings-section" data-testid="settings-size">
      <h3>Render size</h3>
      <div className="size-choices" role="radiogroup" aria-label="Render size for the next new scene">
        {settings.size.choices.map((p) => {
          const checked = p.width === next.width && p.height === next.height;
          return (
            <label key={sizeLabel(p)} className={`size-choice ${checked ? "checked" : ""}`}>
              <input
                type="radio"
                name="render-size"
                value={sizeLabel(p)}
                checked={checked}
                disabled={saving}
                data-testid={`size-${p.width}x${p.height}`}
                onChange={() => void choose(p)}
              />
              <span className="size-name">{sizeLabel(p)}</span>
              <span className="size-time muted">
                ~{p.action_s_per_10s ?? p.action_s} s per 10 s part{p.default ? " · default" : ""}
              </span>
            </label>
          );
        })}
      </div>
      <p className="field-note">
        For the next new scene; a running scene keeps its size. Times are estimates for a 10 s part on this PC (a
        shorter part is faster, a longer one slower).
        {scene && (
          <>
            {" "}
            This scene: <strong data-testid="scene-size">{sizeLabel(scene)}</strong>.
          </>
        )}
      </p>
      <Tip id="size-speed" />
      {error && <p className="field-error">{error}</p>}
    </section>
  );
}

// W32: the switch itself is IdentityHold.tsx, the same control the References panels show.
function IdentityHoldSection({ hold, onChanged }: { hold: IdentityHold | null; onChanged: (h: IdentityHold) => void }) {
  return (
    <section className="settings-section" data-testid="settings-identity-hold">
      <h3>Identity hold</h3>
      <IdentityHoldSwitch hold={hold} onChanged={onChanged} testId="identity-hold" details />
    </section>
  );
}

/** W38: "Segment length": the longest segment (2-20 s) and whether each segment's length is predicted from its
 * prompt, both from the next segment. */
function SegmentLengthSection({
  setting,
  onChanged,
}: {
  setting: SegmentLengthSetting;
  onChanged: (s: SegmentLengthSetting, split: SplitSetting | null) => void;
}) {
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const on = setting.predict;

  const change = async (body: { longest_s?: number; predict?: boolean }) => {
    setSaving(true);
    setError(null);
    try {
      const result = await putSegmentLength(body);
      onChanged(result.segment_length, result.split);
    } catch (err) {
      setError(message(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="settings-section" data-testid="settings-segment-length">
      <h3>Segment length</h3>
      <label className="segment-longest">
        <span>Longest segment</span>{" "}
        <select
          value={setting.longest_s}
          disabled={saving}
          data-testid="longest-segment"
          aria-label="Longest segment"
          onChange={(e) => void change({ longest_s: Number(e.target.value) })}
        >
          {setting.choices_s.map((s) => (
            <option key={s} value={s}>
              {s} s{s === setting.default_longest_s ? " (default)" : ""}
            </option>
          ))}
        </select>
      </label>
      <button
        type="button"
        role="switch"
        aria-checked={on}
        disabled={saving}
        className={`director-switch ${on ? "on" : "off"}`}
        data-testid="predict-length-switch"
        onClick={() => void change({ predict: !on })}
      >
        <span className="switch-track" aria-hidden="true">
          <span className="switch-thumb" />
        </span>
        <span className="switch-label">Predict length from the prompt {on ? "on" : "off"}</span>
      </button>
      <p className="field-note" data-testid="segment-length-note">
        {segmentLengthNote(setting)} From the next segment; a segment being made keeps its length.
      </p>
      <Tip id="length-cost" />
      <Tip id="length-continuation" />
      {error && <p className="field-error">{error}</p>}
    </section>
  );
}

/** W42: "Show tips": the page's short hint lines (on by default); off hides them all. */
function TipsSection() {
  const { shown, setShown } = useTips();
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const toggle = async () => {
    setSaving(true);
    setError(null);
    try {
      setShown((await putTips(!shown)).shown);
    } catch (err) {
      setError(message(err));
    } finally {
      setSaving(false);
    }
  };
  return (
    <section className="settings-section" data-testid="settings-tips">
      <h3>Tips</h3>
      <button
        type="button"
        role="switch"
        aria-checked={shown}
        disabled={saving}
        className={`director-switch ${shown ? "on" : "off"}`}
        data-testid="tips-switch"
        onClick={() => void toggle()}
      >
        <span className="switch-track" aria-hidden="true">
          <span className="switch-thumb" />
        </span>
        <span className="switch-label">Show tips {shown ? "on" : "off"}</span>
      </button>
      <p className="field-note" data-testid="tips-note">
        Short hints under the controls on how to get the best results. Off hides them all; nothing else changes.
      </p>
      {error && <p className="field-error">{error}</p>}
    </section>
  );
}

/** "Split directions into parts": the director splits a direction into its beats, one segment each. */
function SplitSection({ split, onChanged }: { split: SplitSetting; onChanged: (s: SplitSetting) => void }) {
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const on = split.enabled;

  const toggle = async () => {
    setSaving(true);
    setError(null);
    try {
      const result = await putSplitDirections(!on);
      onChanged(result.split);
    } catch (err) {
      setError(message(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="settings-section" data-testid="settings-split">
      <h3>Parts of a direction</h3>
      <button
        type="button"
        role="switch"
        aria-checked={on}
        disabled={saving}
        className={`director-switch ${on ? "on" : "off"}`}
        data-testid="split-switch"
        onClick={() => void toggle()}
      >
        <span className="switch-track" aria-hidden="true">
          <span className="switch-thumb" />
        </span>
        <span className="switch-label">Split directions into parts {on ? "on" : "off"}</span>
      </button>
      <p className="field-note" data-testid="split-note">
        {splitNote(split)} From the next direction; with the director off, a direction is always one segment.
      </p>
      {error && <p className="field-error">{error}</p>}
    </section>
  );
}

function ToneHoldSection({ hold, onChanged }: { hold: ToneHold; onChanged: (h: ToneHold) => void }) {
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const on = hold.enabled;

  const toggle = async () => {
    setSaving(true);
    setError(null);
    try {
      const result = await putToneHold(!on);
      onChanged(result.tone_hold);
    } catch (err) {
      setError(message(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <section className="settings-section" data-testid="settings-tone-hold">
      <h3>Hold opening look</h3>
      <button
        type="button"
        role="switch"
        aria-checked={on}
        disabled={saving}
        className={`director-switch ${on ? "on" : "off"}`}
        data-testid="tone-hold-switch"
        onClick={() => void toggle()}
      >
        <span className="switch-track" aria-hidden="true">
          <span className="switch-thumb" />
        </span>
        <span className="switch-label">Hold opening look {on ? "on" : "off"}</span>
      </button>
      <p className="field-note" data-testid="tone-hold-note">
        {toneHoldNote(hold)}
      </p>
      <p className="field-note" data-testid="tone-hold-caveat">
        {toneHoldCaveat(hold)}
      </p>
      {error && <p className="field-error">{error}</p>}
    </section>
  );
}

function PromptEditor({ prompt, onSaved }: { prompt: PromptSetting; onSaved: (p: PromptSetting) => void }) {
  const [text, setText] = useState(prompt.text);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  useEffect(() => setText(prompt.text), [prompt.text]);

  const dirty = text !== prompt.text;
  const outdated = outdatedNote(prompt);
  const tooLong = text.length > prompt.max_chars;
  const empty = text.trim() === "";

  const run = async (action: () => Promise<PromptSetting>, done: string) => {
    setBusy(true);
    setError(null);
    setNote(null);
    try {
      const updated = await action();
      onSaved(updated);
      setText(updated.text);
      setNote(done);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="prompt-editor" data-testid={`prompt-${prompt.id}`} data-edited={prompt.edited}>
      <div className="prompt-head">
        <strong>{prompt.label}</strong>
        <span className={`pill ${prompt.edited ? "pill-edited" : ""}`} data-testid={`prompt-${prompt.id}-state`}>
          {promptState(prompt)}
        </span>
        <span className="muted prompt-sha" title={`SHA-256 ${prompt.sha256}`}>
          {prompt.sha256.slice(0, 12)}
        </span>
      </div>
      <p className="field-note">{prompt.description}</p>
      {outdated && (
        <div className="prompt-outdated" data-testid={`prompt-${prompt.id}-outdated`}>
          <p className="field-note">{outdated}</p>
          <details>
            <summary>Show your saved edit</summary>
            <textarea
              className="prompt-text"
              data-testid={`prompt-${prompt.id}-outdated-text`}
              value={prompt.outdated_text ?? ""}
              rows={6}
              readOnly
              aria-label={`${prompt.label}: your saved edit`}
            />
          </details>
        </div>
      )}
      <textarea
        className="prompt-text"
        data-testid={`prompt-${prompt.id}-text`}
        value={text}
        rows={6}
        spellCheck={false}
        disabled={!prompt.editable || busy}
        onChange={(e) => setText(e.target.value)}
        aria-label={prompt.label}
      />
      <div className="prompt-actions">
        <span className={`muted prompt-count ${tooLong ? "over" : ""}`}>
          {text.length} / {prompt.max_chars}
        </span>
        {error && <span className="field-error">{error}</span>}
        {prompt.error && <span className="field-error">{prompt.error}</span>}
        {note && !error && <span className="field-note">{note}</span>}
        <button
          type="button"
          className="secondary small"
          data-testid={`prompt-${prompt.id}-restore`}
          title={restoreTitle(prompt)}
          disabled={busy || (!prompt.edited && !dirty)}
          onClick={() =>
            dirty && !prompt.edited ? setText(prompt.text) : void run(() => restorePrompt(prompt.id), "Restored the original.")
          }
        >
          Restore original
        </button>
        <button
          type="button"
          className="primary small"
          data-testid={`prompt-${prompt.id}-save`}
          disabled={busy || !dirty || tooLong || empty || !prompt.editable}
          onClick={() => void run(() => putPrompt(prompt.id, text), "Saved: applies from the next direction.")}
        >
          Save
        </button>
      </div>
    </div>
  );
}
