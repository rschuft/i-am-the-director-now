import { describe, expect, it } from "vitest";

import type { LoraUse, ModelComponent, ModelGroup, ModelPicker } from "./api";
import {
  GROUP_STORAGE_KEY,
  activeGroup,
  arrangeGroup,
  attentionLines,
  detailNotes,
  groupAttentionLines,
  groupHint,
  groupIds,
  groupLabel,
  groupNeedsAttention,
  hasDetails,
  isLora,
  loraBase,
  loraName,
  nextGroup,
  notesWarnings,
  rememberGroup,
  rememberedGroup,
} from "./modelGroups";

// Settings > Models broken down (post-S13 U1, the Owner's request of 2026-11-25).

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

function group(id: string, title: string, components: ModelComponent[] = []): ModelGroup {
  return { id, title, applies_to: null, components, bundle: null };
}

const use: LoraUse = {
  use: "sheets",
  label: "Reference sheets",
  key: "lora-use:qwen-image-edit-2511:qwen-angles:sheets",
  on: true,
  default_on: true,
  default_why: "its role",
  set: false,
  carried: false,
  available: true,
  reason: null,
  in_use: true,
  note: null,
  applies_to: "the next reference sheet",
};

const parts = [{ name: "transformer", path: ".local\\models\\x\\transformer", source: "system" }];

describe("the model group sub-tabs", () => {
  const groups = [
    group("video", "Video"),
    group("director", "Language (the director, on the CPU)"),
    group("image", "Image (Cast reference sheets, starting images, end-frame hold)"),
    group("helpers", "Helper models"),
  ];

  it("take their ids from the view and their names from the titles", () => {
    expect(groupIds({ groups })).toEqual(["video", "director", "image", "helpers"]);
    expect(groupIds(null)).toEqual([]);
    expect(groups.map(groupLabel)).toEqual(["Video", "Language", "Image", "Helper models"]);
    expect(groups.map(groupHint)).toEqual([
      null,
      "the director, on the CPU",
      "Cast reference sheets, starting images, end-frame hold",
      null,
    ]);
    expect(groupLabel(group("x", "   "))).toBe("x");
  });

  it("show the wanted group when the view has it, else the first", () => {
    const ids = groupIds({ groups });
    expect(activeGroup(ids, "image")).toBe("image");
    expect(activeGroup(ids, null)).toBe("video");
    expect(activeGroup(ids, "gone")).toBe("video"); // a remembered or linked group the view no longer has
    expect(activeGroup([], "image")).toBeNull();
  });

  it("remember the last group per viewer and survive storage that throws", () => {
    const store = new Map<string, string>();
    const storage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) };
    expect(rememberedGroup(storage)).toBeNull();
    rememberGroup(storage, "image");
    expect(store.get(GROUP_STORAGE_KEY)).toBe("image");
    expect(rememberedGroup(storage)).toBe("image");
    const broken = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
    };
    expect(rememberedGroup(broken)).toBeNull();
    expect(() => rememberGroup(broken, "video")).not.toThrow();
    expect(rememberedGroup(null)).toBeNull();
    expect(GROUP_STORAGE_KEY).not.toBe("iatdn.settings.tab"); // the main tab keeps its own key
  });

  it("move with the arrow keys, Home and End, wrapping round", () => {
    const ids = groupIds({ groups });
    expect(nextGroup(ids, "video", "ArrowRight")).toBe("director");
    expect(nextGroup(ids, "video", "ArrowLeft")).toBe("helpers");
    expect(nextGroup(ids, "helpers", "ArrowRight")).toBe("video");
    expect(nextGroup(ids, "director", "ArrowDown")).toBe("image");
    expect(nextGroup(ids, "director", "ArrowUp")).toBe("video");
    expect(nextGroup(ids, "image", "Home")).toBe("video");
    expect(nextGroup(ids, "video", "End")).toBe("helpers");
    expect(nextGroup(ids, "video", "Enter")).toBeNull();
    expect(nextGroup([], null, "ArrowRight")).toBeNull();
  });

  it("mark a group whose rows need attention or that has a group-wide attention line, never for a pending switch", () => {
    expect(groupNeedsAttention(group("video", "Video", [component("transformer")]))).toBe(false);
    expect(groupNeedsAttention(group("video", "Video", [component("x", { state: "refused", notes: ["bad"] })]))).toBe(true);
    // post-S13 A1 (the Owner's report of 2026-11-25): a pending bundle switch is information, not attention
    const pending = { ...group("video", "Video"), bundle: { planned: "a", loaded: "b", scene: null, pending: true, note: "pending" } };
    expect(groupNeedsAttention(pending)).toBe(false);
    expect(groupNeedsAttention({ ...pending, attention: ["The new picks could not be selected yet; the next scene start tries again."] })).toBe(true);
    expect(groupNeedsAttention({ ...pending, attention: [" "] })).toBe(false);
    expect(groupAttentionLines({ attention: ["x", ""] })).toEqual(["x"]);
    expect(groupAttentionLines({})).toEqual([]);
    const picker: ModelPicker = {
      key: "video_vae",
      options: [],
      selected: "gone",
      in_effect: "A",
      default: "A",
      applies_to: "the next scene",
    };
    expect(groupNeedsAttention(group("video", "Video", [component("video_vae", { picker })]))).toBe(true);
  });
});

describe("LoRAs under their model", () => {
  it("tell LoRA rows from model and file rows", () => {
    expect(isLora(component("lora:ingredients", { role: "Ingredients" }))).toBe(true);
    expect(isLora(component("refused:lora/ltx-2.5/x"))).toBe(true);
    expect(isLora(component("refused:trained/actor-1"))).toBe(true);
    expect(isLora(component("image-lora:qwen-image-edit:camera-angles", { source: "none", state: "none" }))).toBe(true);
    expect(isLora(component("lora-on:qwen-image-edit-2511:qwen-angles", { uses: [] }))).toBe(true);
    expect(isLora(component("video-model:ltx-2.5", { parts }))).toBe(false);
    expect(isLora(component("transformer"))).toBe(false);
    expect(isLora(component("refused:.local\\models\\overrides\\image\\broken"))).toBe(false); // a refused model
    expect(loraBase(component("lora-on:flux2-klein-4b:t2i"))).toBe("flux2-klein-4b");
    expect(loraBase(component("lora:ingredients"))).toBeNull();
  });

  it("put an image LoRA under the model its key names, other LoRAs under the model in use, the rest loose", () => {
    const qwen = component("image-model", { path: ".local\\models\\overrides\\image\\qwen-image-edit-2511", parts });
    const klein = component("stills-model", { path: ".local\\models\\downloaded\\image\\flux2-klein-4b", parts, state: "in use" });
    const angles = component("lora-on:qwen-image-edit-2511:qwen-angles", { role: "camera-angle", uses: [use] });
    const t2i = component("lora-on:flux2-klein-4b:t2i", { role: "other", uses: [use] });
    const other = component("lora-on:flux2-klein-9b:x", { role: "other", uses: [use] });
    const missing = component("image-lora:qwen-image-edit:fast-sampling", { source: "none", state: "none", notes: ["none"] });
    const refusedModel = component("refused:.local\\models\\overrides\\image\\broken", { state: "refused", notes: ["no index"] });
    const layout = arrangeGroup({ components: [qwen, missing, angles, t2i, other, klein, refusedModel] });
    expect(layout.rows.map((r) => [r.component.id, r.loras.map((l) => l.id)])).toEqual([
      ["image-model", ["image-lora:qwen-image-edit:fast-sampling", "lora-on:qwen-image-edit-2511:qwen-angles"]],
      ["stills-model", ["lora-on:flux2-klein-4b:t2i"]],
      ["refused:.local\\models\\overrides\\image\\broken", []],
    ]);
    expect(layout.loose.map((l) => l.id)).toEqual(["lora-on:flux2-klein-9b:x"]);
  });

  it("put video LoRAs under the video model in use, never under a single file or a model not in use", () => {
    const other = component("video-model:old", { parts, state: "available" });
    const inUse = component("video-model:ltx-2.5", { parts });
    const transformer = component("transformer", { path: ".local\\models\\t.safetensors" });
    const ingredients = component("lora:ingredients", { role: "Ingredients" });
    const off = component("refused:lora/ltx-2.5/style", { state: "off", role: "other" });
    const layout = arrangeGroup({ components: [inUse, other, transformer, ingredients, off] });
    expect(layout.rows.map((r) => [r.component.id, r.loras.map((l) => l.id)])).toEqual([
      ["video-model:ltx-2.5", ["lora:ingredients", "refused:lora/ltx-2.5/style"]],
      ["video-model:old", []],
      ["transformer", []],
    ]);
    expect(arrangeGroup({ components: [transformer, ingredients] }).loose.map((l) => l.id)).toEqual(["lora:ingredients"]);
  });

  it("put the part files of the model in use under it, listed once, its LoRAs after them (post-S13 S1)", () => {
    const model = component("video-model:ltx-2.5", { used_by: ["scenes"] }); // its parts are the part rows
    const other = component("video-model:remix", { parts, state: "available" });
    const transformer = component("transformer", { part_of: "video-model:ltx-2.5" });
    const vae = component("video_vae", { part_of: "video-model:ltx-2.5", source: "override" });
    const ingredients = component("lora:ingredients", { role: "Ingredients" });
    const layout = arrangeGroup({ components: [model, other, transformer, vae, ingredients] });
    expect(layout.rows.map((r) => [r.component.id, r.parts.map((p) => p.id), r.loras.map((l) => l.id)])).toEqual([
      ["video-model:ltx-2.5", ["transformer", "video_vae"], ["lora:ingredients"]],
      ["video-model:remix", [], []],
    ]);
    expect(layout.loose).toEqual([]);
  });

  it("show a part whose model the group does not show as a row of its own", () => {
    const orphan = component("transformer", { part_of: "video-model:gone" });
    const self = component("x", { part_of: "x" });
    expect(arrangeGroup({ components: [orphan, self] }).rows.map((r) => [r.component.id, r.parts.length])).toEqual([
      ["transformer", 0],
      ["x", 0],
    ]);
  });

  it("show the director's language model as one row with its model file and projector under it", () => {
    const lang = component("language-model:gemma-4-E2B", { used_by: ["the director"], path: ".local\\models\\downloaded\\language\\gemma-4-E2B" });
    const alt = component("language-model:alpha", { parts, state: "available" });
    const model = component("model.gguf", { label: "model", part_of: lang.id, loaded: true });
    const mmproj = component("mmproj.gguf", { label: "vision projector (mmproj)", part_of: lang.id, loaded: true });
    const layout = arrangeGroup({ components: [lang, alt, model, mmproj] });
    expect(layout.rows.map((r) => [r.component.id, r.parts.map((p) => p.label)])).toEqual([
      ["language-model:gemma-4-E2B", ["model", "vision projector (mmproj)"]],
      ["language-model:alpha", []],
    ]);
  });

  it("drop the model from a LoRA's name under its model (the full label stays the tooltip)", () => {
    expect(
      loraName(component("lora-on:qwen-image-edit-2511:qwen-angles", {
        label: "Camera-angle LoRA qwen-angles of qwen-image-edit-2511 (Qwen-Image-Edit (2509 / 2511))",
      })),
    ).toBe("Camera-angle LoRA qwen-angles");
    expect(
      loraName(component("lora-on:qwen-image-edit-2511:lightning", {
        label: "Fast-sampling LoRA lightning of qwen-image-edit-2511 (Qwen-Image-Edit (2509 / 2511)), 8 steps",
      })),
    ).toBe("Fast-sampling LoRA lightning, 8 steps");
    expect(loraName(component("lora:ingredients", { label: "Ingredients IC-LoRA" }))).toBe("Ingredients IC-LoRA");
    expect(loraName(component("lora-on:a:b", { label: "Other LoRA b of a (broken" }))).toBe("Other LoRA b of a (broken");
  });
});

describe("what a row shows at a glance and what waits behind Details", () => {
  it("keeps a refusal's reason visible, and the rest behind Details", () => {
    const refused = component("video-model:odd", {
      state: "refused",
      notes: ["family not known", "not used: its transformer is not an LTX one", "found in the old layout: move to x"],
    });
    expect(attentionLines(refused)).toEqual(["not used: its transformer is not an LTX one"]);
    expect(detailNotes(refused)).toEqual(["family not known", "found in the old layout: move to x"]);
  });

  it("keeps every note of a missing or fallen-back component visible when none says 'not used'", () => {
    const missing = component("duration-head", { state: "not installed", notes: ["models.lock.json pins no duration head"] });
    expect(attentionLines(missing)).toEqual(["models.lock.json pins no duration head"]);
    expect(detailNotes(missing)).toEqual([]);
    const fallback = component("video-model", { state: "fallback", notes: ["the pick is gone", ""] });
    expect(attentionLines(fallback)).toEqual(["the pick is gone"]);
  });

  it("keeps a refused override visible on a slot that still works, and ordinary notes behind Details", () => {
    const slot = component("video_vae", {
      notes: ["the picked b-vae.safetensors is not there any more", "the override is refused: wrong shape; the shipped default is used"],
    });
    expect(attentionLines(slot)).toEqual(["the override is refused: wrong shape; the shipped default is used"]);
    expect(detailNotes(slot)).toEqual(["the picked b-vae.safetensors is not there any more"]);
    expect(attentionLines(component("lora:x", { state: "off", notes: ["switched off by default"] }))).toEqual([]);
    expect(attentionLines(component("refused:x", { state: "replaced", notes: ["another folder's is used"] }))).toEqual([]);
  });

  it("offers a Details disclosure only when there is something in it", () => {
    expect(hasDetails(component("x"))).toBe(false);
    expect(hasDetails(component("x", { path: ".local\\x" }))).toBe(true);
    expect(hasDetails(component("x", { parts }))).toBe(true);
    expect(hasDetails(component("x", { notes: ["a note"] }))).toBe(true);
    expect(hasDetails(component("x", { state: "not installed", notes: ["why"] }))).toBe(false); // the reason is visible
    expect(hasDetails(component("x", { move_to: ".local\\y" }))).toBe(true);
    expect(hasDetails(component("x", { role: "camera-angle", strength: 0.9 }))).toBe(true);
    expect(hasDetails(component("x", { uses: [{ ...use, available: false, reason: "klein only" }] }))).toBe(true);
    expect(hasDetails(component("x", { loaded: false, loaded_path: ".local\\other" }))).toBe(true);
  });
});

describe("the group-wide notes", () => {
  it("leave a short warning line for old-layout folders and unused entries, nothing when there are none", () => {
    expect(notesWarnings({ moves: [], unassigned: [] })).toEqual([]);
    expect(notesWarnings({ moves: [{ from: "a", to: "b" }], unassigned: [{ slot: "x", reason: "unknown" }] })).toEqual([
      "1 model folder is in the old folder layout (used as before): “How models are chosen” says where to move it.",
      "1 entry in the overrides folder is not used: see “How models are chosen”.",
    ]);
    expect(
      notesWarnings({ moves: [{ from: "a", to: "b" }, { from: "c", to: "d" }], unassigned: [{ slot: "x", reason: null }, { slot: "y", reason: null }] }),
    ).toEqual([
      "2 model folders are in the old folder layout (used as before): “How models are chosen” says where to move them.",
      "2 entries in the overrides folder are not used: see “How models are chosen”.",
    ]);
  });
});
