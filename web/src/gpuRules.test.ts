import { describe, expect, it } from "vitest";

import type { GpuView } from "./api";
import { gpuIndicator } from "./gpuRules";

const idle: GpuView = { indicator: null, label: null, serving: "ltx25-distilled@0123456789ab", outstanding: { klein: false }, last: null };

describe("GPU lane indicator", () => {
  it("shows an early image-model load, nothing when idle", () => {
    expect(gpuIndicator(idle)).toBeNull();
    expect(gpuIndicator(null)).toBeNull();
    expect(gpuIndicator(undefined)).toBeNull();
    expect(gpuIndicator({ ...idle, indicator: "unloading_video_model", label: null })).toEqual({
      kind: "unloading_video_model",
      text: "Unloading the video model for the end picture; it loads again for the next segment…",
    });
    expect(gpuIndicator({ ...idle, indicator: "loading_image_model", label: null })).toEqual({
      kind: "loading_image_model",
      text: "The image model is making an end picture…",
    });
  });

  it("no longer knows the early switch to the next scene's model (W37: only Ingredients scenes needed it)", () => {
    expect(gpuIndicator({ ...idle, indicator: "switching" as GpuView["indicator"], label: "Switching…" })).toBeNull();
  });

  it("ignores an indicator it does not know, and there is no warm-up indicator any more", () => {
    expect(gpuIndicator({ ...idle, indicator: "something_else" as GpuView["indicator"] })).toBeNull();
    expect(gpuIndicator({ ...idle, indicator: "warming_up" as GpuView["indicator"], label: "Warming up the video model…" })).toBeNull();
  });
});
