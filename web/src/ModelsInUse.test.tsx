import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { ModelBundleLine, ModelComponent, ModelGroup } from "./api";
import { ModelGroupView } from "./ModelsInUse";
import { groupNeedsAttention } from "./modelGroups";

// Post-S13 A1 (the Owner's report of 2026-11-25: "On the settings, it has video flagged as something needing my
// attention, but nothing on the screen is alerting."): a group's tab is marked exactly when its panel shows at least one
// attention element (red: class "field-error"). The real panel is rendered to static markup, in memory.

function component(id: string, over: Partial<ModelComponent> = {}): ModelComponent {
  return {
    id,
    label: id,
    path: null,
    source: "default",
    state: "in use",
    loaded: null,
    loaded_path: null,
    notes: [],
    move_to: null,
    picker: null,
    role: null,
    strength: null,
    switch: null,
    parts: [],
    ...over,
  };
}

const model = (id: string) => component(id, { path: `.local\\models\\downloaded\\video\\${id}`, parts: [{ name: "transformer", path: "t", source: "system" }] });

const pendingSwitch: ModelBundleLine = {
  planned: "ltx25-distilled@aaaaaaaaaaaa",
  loaded: "ltx25-distilled@bbbbbbbbbbbb",
  scene: null,
  pending: true,
  note: "The GPU worker has ltx25-distilled@bbbbbbbbbbbb loaded; ltx25-distilled@aaaaaaaaaaaa is planned: the switch is pending until the next scene starts (a scene never switches models midway).",
};

function video(components: ModelComponent[], over: Partial<ModelGroup> = {}): ModelGroup {
  return { id: "video", title: "Video", applies_to: "the next scene", components, bundle: pendingSwitch, ...over };
}

function panel(group: ModelGroup): string {
  return renderToStaticMarkup(<ModelGroupView group={group} saving={false} onPick={() => undefined} />);
}

function showsAttention(html: string): boolean {
  return /class="[^"]*\bfield-error\b/.test(html);
}

const cases: [string, ModelGroup, boolean][] = [
  ["a pending video bundle switch (after a scene with an actor LoRA)", video([model("ltx-2.5"), component("transformer")]), false],
  [
    "a pending director switch",
    {
      id: "director",
      title: "Language (the director, on the CPU)",
      applies_to: "the next launch",
      components: [component("model.gguf")],
      bundle: { planned: "director@a", loaded: "director@b", scene: null, pending: true, note: "The director runs director@b; director@a is used from the next launch." },
    },
    false,
  ],
  ["nothing pending", video([component("transformer")], { bundle: { ...pendingSwitch, pending: false, loaded: pendingSwitch.planned, note: "The GPU worker has these files loaded." } }), false],
  ["a refused override beside a pending switch", video([component("video_vae", { notes: ["the override is refused: bad header; the shipped default is used"] })]), true],
  ["a model that is not installed", video([component("x", { state: "not installed", notes: ["download it"] })], { bundle: null }), true],
  [
    "a pick that fell back",
    video([component("video_vae", { picker: { key: "video_vae", options: [], selected: "gone", in_effect: "A", default: "A", applies_to: "the next scene" } })]),
    true,
  ],
  ["a refused LoRA under its model", video([model("ltx-2.5"), component("refused:lora/x", { state: "refused", notes: ["not used: bad keys"] })]), true],
  ["a refused LoRA of a model not shown", video([component("refused:trained/x", { state: "refused", notes: ["not used: no actor"] })]), true],
  ["video picks that could not be selected", video([component("transformer")], { attention: ["The new picks could not be selected yet; the next scene start tries again."] }), true],
];

describe("Settings > Models: a group's tab is marked iff its panel shows an attention element", () => {
  it.each(cases)("%s", (_name, group, expected) => {
    const html = panel(group);
    expect(showsAttention(html)).toBe(expected);
    expect(groupNeedsAttention(group)).toBe(showsAttention(html));
  });

  it("keep a pending switch's status sentence, informational, and show the picks not selected as a red line", () => {
    const pending = panel(video([component("transformer")]));
    expect(pending).toContain('data-testid="models-bundle-video"');
    expect(pending).toContain("the switch is pending until the next scene starts");
    expect(pending).toContain('class="models-pending"');
    const unselected = panel(video([component("transformer")], { attention: ["The new picks could not be selected yet; the next scene start tries again."] }));
    expect(unselected).toMatch(
      /data-testid="models-group-video-attention"><li class="field-error">The new picks could not be selected yet; the next scene start tries again\.<\/li>/,
    );
  });
});
