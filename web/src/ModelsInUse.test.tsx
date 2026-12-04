import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { ModelBundleLine, ModelComponent, ModelGroup, StrengthControl, VideoChoices } from "./api";
import { ModelGroupView } from "./ModelsInUse";
import { groupNeedsAttention } from "./modelGroups";

// (the Owner's report of 2026-11-25: "On the settings, it has video flagged as something needing my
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

const inUse = component("video-model:ltx-2.5", { path: ".local\\models\\downloaded\\video\\ltx-2.5", used_by: ["scenes"] });
const lang = component("language-model:gemma-4-E2B", {
  label: "Language model gemma-4-E2B",
  path: ".local\\models\\downloaded\\language\\gemma-4-E2B",
  used_by: ["the director"],
});

function director(parts: ModelComponent[], notes: string[] = []): ModelGroup {
  return {
    id: "director",
    title: "Language (the director, on the CPU)",
    applies_to: "the next launch",
    components: [{ ...lang, notes }, ...parts],
    bundle: { planned: "director@a", loaded: "director@a", scene: null, pending: false, note: "The director has these files loaded." },
  };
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
      bundle: { planned: "director@a", loaded: "director@b", scene: null, pending: true, note: "The director runs other model files than these; these are used from the next launch." },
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
  // The part files of the model in use are shown under its row; their attention lines stay visible.
  ["parts of the model in use, nothing wrong", video([inUse, component("transformer", { part_of: inUse.id }), component("video_vae", { part_of: inUse.id })]), false],
  [
    "a refused override on a part of the model in use",
    video([inUse, component("video_vae", { part_of: inUse.id, notes: ["the override is refused: bad header; the shipped default is used"] })]),
    true,
  ],
  [
    "a part whose pick fell back",
    video([inUse, component("video_vae", { part_of: inUse.id, picker: { key: "video_vae", options: [], selected: "gone", in_effect: "A", default: "A", applies_to: "the next scene" } })]),
    true,
  ],
  ["a refused director override on the director's model row", director([component("model.gguf", { part_of: lang.id })], ["the override is refused: ambiguous; the shipped default is used"]), true],
  ["the director's model row with its two files", director([component("model.gguf", { part_of: lang.id }), component("mmproj.gguf", { part_of: lang.id })]), false],
];

describe("Settings > Models: a group's tab is marked iff its panel shows an attention element", () => {
  it.each(cases)("%s", (_name, group, expected) => {
    const html = panel(group);
    expect(showsAttention(html)).toBe(expected);
    expect(groupNeedsAttention(group)).toBe(showsAttention(html));
  });

  it("show the director's model as one row, marked, with its model file and projector under it", () => {
    const html = panel(
      director([
        component("model.gguf", { label: "model", part_of: lang.id, loaded: true, path: ".local\\m\\model.gguf" }),
        component("mmproj.gguf", { label: "vision projector (mmproj)", part_of: lang.id, loaded: false, loaded_path: ".local\\old\\mmproj.gguf" }),
      ]),
    );
    expect(html.match(/class="models-row /g)).toHaveLength(1);
    expect(html).toContain('data-testid="model-language-model:gemma-4-E2B-used-by">used by the director</span>');
    expect(html).toMatch(/data-testid="model-language-model:gemma-4-E2B-part-rows"[^>]*>.*data-testid="model-model\.gguf".*data-testid="model-mmproj\.gguf"/s);
    expect(html).toContain('data-testid="model-mmproj.gguf-loaded">not loaded yet</span>');
    expect(html).toContain("Loaded now: ");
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

describe("an optional file not downloaded yet (S14)", () => {
  it("shows a Download with its size under the model in use", () => {
    const offer = component("download:ltx-nvfp4-transformer", {
      label: "LTX-2.5 NVFP4 transformer (4-bit, optional)",
      source: "system",
      state: "not downloaded",
      part_of: inUse.id,
      notes: ["18.7 GB to download"],
      download: { model: "ltx-nvfp4-transformer", bytes: 18721548408, size_text: "18.7 GB" },
    });
    const html = renderToStaticMarkup(
      <ModelGroupView group={video([inUse, offer])} saving={false} onPick={() => undefined} />,
    );
    expect(html).toContain('data-testid="model-download:ltx-nvfp4-transformer-download"');
    expect(html).toContain("Download (18.7 GB)");
  });
});

describe("the actors' picture LoRAs (W87)", () => {
  const strength: StrengthControl = {
    key: "actor-picture-strength:actor_0000000000000001",
    value: 1,
    app: null,
    file: null,
    default: 1,
    source: "default",
    source_label: "default",
    min: -10,
    max: 10,
    decimals: 3,
    applies_to: "the next image job",
    note: "A change applies from the next image job; a job already running keeps its strength.",
  };
  const klein = component("image-model", {
    label: "Image-edit model (starting images)",
    path: ".local\\models\\downloaded\\image\\flux2-klein-4b",
    parts: [{ name: "transformer", path: "t", source: "system" }],
  });
  const ada = component("lora:picture:ada-pic-1", {
    label: "Picture LoRA ada-pic-1 (Ada's), trigger 'adx woman'",
    source: "trained",
    role: "actor picture",
    strength: 1,
    strength_control: strength,
  });
  const bo = component("lora:picture:bo-pic-1", {
    label: "Picture LoRA bo-pic-1 (Bo's)",
    source: "trained",
    state: "not used",
    role: "actor picture",
    notes: ["not used: it was trained for a transformer of 5 blocks and width 3072; flux2-klein-4b has 1 blocks and width 8"],
    strength_control: { ...strength, key: "actor-picture-strength:actor_0000000000000002" },
  });
  const image = (components: ModelComponent[], note: string): ModelGroup => ({
    id: "image",
    title: "Image (starting images, keyframe edits)",
    applies_to: "the next image job",
    components,
    bundle: null,
    actor_pictures: { title: "Actors' picture LoRAs", note },
  });

  it("lists them under their own heading, each with its actor's strength, never under the image model", () => {
    const html = renderToStaticMarkup(
      <ModelGroupView group={image([klein, ada, bo], "An actor's picture LoRA is fused only into the pictures that actor is in.")} saving={false} onPick={() => undefined} onStrength={() => undefined} />,
    );
    expect(html).toMatch(/data-testid="models-group-image-actor-pictures"><h4 class="models-sub-title">Actors&#x27; picture LoRAs<\/h4>/);
    expect(html).toMatch(/data-testid="models-group-image-actor-pictures".*data-testid="model-lora:picture:ada-pic-1".*data-testid="model-lora:picture:bo-pic-1"/s);
    expect(html).not.toContain('data-testid="model-image-model-loras"');
    expect(html).toContain('data-testid="model-lora:picture:ada-pic-1-strength-number"');
    expect(html).toContain('data-testid="model-lora:picture:ada-pic-1-strength-source">default</span>'); // not compact
    expect(showsAttention(html)).toBe(false); // a picture LoRA another model cannot use is no red mark
    expect(groupNeedsAttention(image([klein, ada, bo], ""))).toBe(false);
  });

  it("says what a strength change does once in the Image tab, not again in each actor's row (#76)", () => {
    const style = component("lora-on:flux2-klein-4b:style", {
      label: "Other LoRA style",
      role: "other",
      strength: 1,
      strength_control: { ...strength, key: "lora-strength:flux2-klein-4b:style" },
    });
    for (const parts of [[klein, style, ada, bo], [klein, ada]]) {
      const html = renderToStaticMarkup(
        <ModelGroupView group={image(parts, "An actor's picture LoRA is fused only into the pictures that actor is in.")} saving={false} onPick={() => undefined} onStrength={() => undefined} />,
      );
      expect(html.match(/A change applies from the next image job/g)).toHaveLength(1);
      expect(html).toContain('data-testid="models-group-image-strength-note">A change applies from the next image job');
      expect(html).not.toContain('data-testid="model-lora:picture:ada-pic-1-strength-note"');
      expect(html).toContain('data-testid="model-lora:picture:ada-pic-1-strength-source">default</span>'); // its source stays
      // once, after every strength field of the panel (the actors' picture LoRAs too)
      expect(html.indexOf('data-testid="models-group-image-strength-note"')).toBeGreaterThan(
        html.indexOf('data-testid="model-lora:picture:ada-pic-1-strength-number"'),
      );
    }
  });

  it("says when no actor has one yet", () => {
    const html = panel(image([klein], "No actor has a picture LoRA yet."));
    expect(html).toContain('data-testid="models-group-image-actor-pictures-note">No actor has a picture LoRA yet.</p>');
    expect(html).not.toContain("<ul class=\"models-loras\"></ul>");
  });
});

describe("the Video tab's actor LoRAs (#76)", () => {
  const reload: StrengthControl = {
    key: "actor-strength:actor_0000000000000001",
    value: 1,
    app: null,
    file: null,
    default: 1,
    source: "default",
    source_label: "default",
    min: -10,
    max: 10,
    decimals: 3,
    applies_to: "the next segment",
    note: "Changing it reloads the video model at the next segment, so that segment starts later. A render already running keeps its strength.",
  };
  const actor = (id: string) =>
    component(`lora:${id}`, { label: `Actor LoRA ${id}`, source: "override", role: "actor identity", strength: 1, strength_control: { ...reload, key: `lora-strength:ltx-2.5:${id}` } });
  const choices = (loras: VideoChoices["loras"]): VideoChoices => ({
    model_picker: null,
    model_file: null,
    text_encoder: null,
    download: null,
    recommendation: null,
    file_notes: [],
    file_notes_label: "Notes in this file",
    file_notes_whose: "",
    loras_heading: "LoRAs with this model file",
    loras,
    strength_note: "Changing a strength reloads the video model at the next segment, so that segment starts later; a render already running keeps its strength.",
    memory: null,
    applies: "Model files and LoRA switches apply from the next scene; strengths from the next segment.",
    saved: "Saved · used from the next scene",
  });
  const plain = {
    name: "driftwood",
    whose: "your file",
    on: true,
    switch: { key: "lora-with:ltx-2.5:red.safetensors:driftwood", on: true },
    strength_control: { ...reload, key: "lora-strength:ltx-2.5:driftwood" },
  };

  it("says what a strength change does once, not again in each actor's row", () => {
    for (const loras of [[], [plain]]) {
      const group = video([inUse, actor("look"), actor("plain")], { video: choices(loras) });
      const html = renderToStaticMarkup(<ModelGroupView group={group} saving={false} onPick={() => undefined} onStrength={() => undefined} />);
      expect(html.match(/reloads the video model at the next segment/g)).toHaveLength(1);
      expect(html).not.toContain('data-testid="model-lora:look-strength-note"');
      expect(html).toContain('data-testid="model-lora:look-strength-source">default</span>'); // its source stays
      // with no LoRA of the model file, under the actor LoRAs; else under that list, above them
      expect(html.includes('data-testid="models-video-actor-loras-note"')).toBe(loras.length === 0);
      expect(html.includes('data-testid="video-loras-note"')).toBe(loras.length > 0);
    }
  });
});
