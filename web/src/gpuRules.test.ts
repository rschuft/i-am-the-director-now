import { describe, expect, it } from "vitest";

import type { GpuView } from "./api";
import { gpuIndicator, nextSceneIntent } from "./gpuRules";

const idle: GpuView = { indicator: null, label: null, serving: "ltx25-distilled@0123456789ab", outstanding: { bundle: null, klein: false }, last: null };

describe("GPU lane indicator", () => {
  it("shows an early switch and an early image-model load, nothing when idle", () => {
    expect(gpuIndicator(idle)).toBeNull();
    expect(gpuIndicator(null)).toBeNull();
    expect(gpuIndicator(undefined)).toBeNull();
    expect(gpuIndicator({ ...idle, indicator: "switching", label: "Switching the video model for the next scene…" })).toEqual({
      kind: "switching",
      text: "Switching the video model for the next scene…",
    });
    expect(gpuIndicator({ ...idle, indicator: "switching", label: null })?.text).toBe(
      "Switching the video model for the next scene…",
    );
    expect(gpuIndicator({ ...idle, indicator: "loading_image_model", label: null })?.kind).toBe("loading_image_model");
  });

  it("ignores an indicator it does not know, and there is no warm-up indicator any more", () => {
    expect(gpuIndicator({ ...idle, indicator: "something_else" as GpuView["indicator"] })).toBeNull();
    expect(gpuIndicator({ ...idle, indicator: "warming_up" as GpuView["indicator"], label: "Warming up the video model…" })).toBeNull();
  });

  it("sends the panel's Hold choice only while it is open", () => {
    expect(nextSceneIntent(true, true)).toEqual({ preparing: true, hold: true });
    expect(nextSceneIntent(true, false)).toEqual({ preparing: true, hold: false });
    expect(nextSceneIntent(false, true)).toEqual({ preparing: false, hold: false });
  });
});
