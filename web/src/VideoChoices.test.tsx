import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { StrengthControl, VideoChoices } from "./api";
import { resetOffered } from "./strengthRules";
import { VideoChoicesView } from "./VideoChoices";

// Post-S13 W39 (the Owner, 2026-11-29: "It was confusing to pick the version of the video model that I wanted and to
// turn off the two LoRA that fight with it."): the Video tab's choices rendered in memory.

const strength = (over: Partial<StrengthControl> = {}): StrengthControl => ({
  key: "lora-strength:ltx-2.5:x",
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
  note: "Changing it reloads the video model at the next segment.",
  ...over,
});

const label = (name: string, whose: string, words: string) => `${name} · ${whose} · ${words} · 17.0 GB`;

function choices(over: Partial<VideoChoices> = {}): VideoChoices {
  return {
    model_picker: null,
    model_file: {
      key: "transformer",
      options: [
        { name: "red.safetensors", label: label("red", "your file", "INT8 with 4-bit codes") },
        { name: "stub.safetensors", label: label("stub", "your file", "NVFP4 4-bit + INT8") },
        { name: "bf16.safetensors", label: label("LTX-2.5 distilled", "official", "BF16") },
      ],
      selected: null,
      in_effect: "red.safetensors",
      automatic: `Automatic: ${label("red", "your file", "INT8 with 4-bit codes")}`,
      fallback: null,
      applies_to: "the next scene",
    },
    text_encoder: null,
    download: null,
    recommendation: null,
    file_notes: [{ key: "notes", text: "Merged two LoRAs." }],
    file_notes_label: "Notes in this file",
    file_notes_whose: "The file's creator wrote these words into it; shown as written.",
    loras_heading: "LoRAs with this model file",
    loras: ["driftwood", "sunbeam-2-base"].map((name, i) => ({
      name,
      whose: "your file",
      on: i === 0,
      switch: { key: `lora-with:ltx-2.5:red.safetensors:${name}`, on: i === 0 },
      strength_control: strength({ key: `lora-strength:ltx-2.5:${name}` }),
    })),
    strength_note: "Changing a strength reloads the video model at the next segment.",
    memory: null,
    applies: "Model files and LoRA switches apply from the next scene; strengths from the next segment.",
    saved: "Saved · used from the next scene",
    ...over,
  };
}

const render = (v: VideoChoices) =>
  renderToStaticMarkup(<VideoChoicesView video={v} saving={false} onPick={async () => true} onStrength={() => {}} />);

describe("the Video tab's choices", () => {
  it("offers one Model file dropdown, Automatic first, with the labels the API gives", () => {
    const html = render(choices());
    const options = [...html.matchAll(/<option[^>]*>([^<]*)<\/option>/g)].map((m) => m[1]);
    expect(options[0]).toBe("Automatic: red · your file · INT8 with 4-bit codes · 17.0 GB");
    expect(options.slice(1)).toEqual([
      "red · your file · INT8 with 4-bit codes · 17.0 GB",
      "stub · your file · NVFP4 4-bit + INT8 · 17.0 GB",
      "LTX-2.5 distilled · official · BF16 · 17.0 GB",
    ]);
    expect(html).toContain("Model file");
    expect(html).not.toContain("Saved");
    expect(html).not.toContain("video-text-encoder");
  });

  it("lists the LoRAs in the given order with a switch each and the strength note once", () => {
    const html = render(choices());
    expect(html.indexOf("video-lora-driftwood")).toBeLessThan(html.indexOf("video-lora-sunbeam-2-base"));
    expect(html.match(/role="switch"/g)).toHaveLength(2);
    expect(html).toContain('aria-checked="true"');
    expect(html).toContain('aria-checked="false"');
    expect(html.match(/Changing a strength reloads/g)).toHaveLength(1);
    expect(html).not.toContain("Changing it reloads"); // the per-field note is not repeated
    expect(html).not.toContain("(default)");
    expect(html).not.toContain(">default<"); // compact fields: no source word
  });

  it("shows the file's own notes collapsed, the memory line and a fallen-back pick", () => {
    const html = render(
      choices({
        memory: "With a 4-bit model file, LoRAs that are on use extra main memory while rendering (about 12.6 GB for these).",
        model_file: { ...choices().model_file!, selected: "gone.safetensors", fallback: "Your pick gone.safetensors is not usable now: red is used." },
      }),
    );
    expect(html).toMatch(/<details[^>]*data-testid="video-file-notes"/);
    expect(html).toContain("Merged two LoRAs.");
    expect(html).toContain("about 12.6 GB for these");
    expect(html).toContain('class="field-error" data-testid="video-model-file-fallback"');
    expect(render(choices({ file_notes: [] }))).not.toContain("video-file-notes");
  });
});

describe("the 4-bit file recommended on a PC with too little memory", () => {
  const text = "This PC has 32 GB of memory. The 4-bit video model needs 24 GB available to load, instead of 30 GB.";
  const view = (v: VideoChoices) =>
    renderToStaticMarkup(
      <VideoChoicesView video={v} saving={false} onPick={async () => true} download={<button type="button">Download (18.7 GB)</button>} />,
    );

  it("shows nothing without a recommendation, and the download where it always was", () => {
    const html = view(choices());
    expect(html).not.toContain("video-recommendation");
    expect(html.match(/Download \(18\.7 GB\)/g)).toHaveLength(1);
  });

  it("holds the download when the file is not there yet, and only there", () => {
    const html = view(choices({ recommendation: { text, pick: null } }));
    expect(html).toContain(text);
    expect(html.match(/Download \(18\.7 GB\)/g)).toHaveLength(1);
    expect(html.indexOf("Download (18.7 GB)")).toBeGreaterThan(html.indexOf('data-testid="video-recommendation"'));
    expect(html).not.toContain("video-recommendation-pick");
  });

  it("offers the pick when a 4-bit file is there", () => {
    const pick = { key: "transformer", choice: "nvfp4.safetensors", label: "Use LTX-2.5 distilled NVFP4" };
    const html = view(choices({ recommendation: { text, pick } }));
    expect(html).toMatch(/data-testid="video-recommendation-pick">Use LTX-2\.5 distilled NVFP4</);
  });
});

describe("Reset in a compact strength field", () => {
  it("is offered only for a value set here that differs from what Reset brings back", () => {
    expect(resetOffered(strength())).toBe(false);
    expect(resetOffered(strength({ source: "app", value: 1, app: 1 }))).toBe(false);
    expect(resetOffered(strength({ source: "app", value: 0.8, app: 0.8 }))).toBe(true);
    expect(resetOffered(strength({ source: "app", value: 0.8, app: 0.8, file: 0.8 }))).toBe(false);
  });
});
