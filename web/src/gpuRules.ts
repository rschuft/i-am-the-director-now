// What the GPU lane does ahead of the next render (pure; post-S13 W1).
//
// Right after a GPU worker starts (the app's launch, a model switch, a restart) it warms itself: it fills what a first
// render would otherwise fill, so that render runs at warm speed. A scene's next bundle (Ingredients for the next
// scene, or the starting-image panel opened) is switched to early while the GPU is idle, and the image model is loaded
// early when a Hold switch turns on. The status bar shows one quiet indicator while any of it runs; a direction sent
// meanwhile is never refused: the warm-up yields to it.

import type { GpuView } from "./api";

export type GpuIndicatorKind = "warming_up" | "switching" | "loading_image_model";

const TEXT: Record<GpuIndicatorKind, string> = {
  warming_up: "Warming up the video model…",
  switching: "Switching the video model for the next scene…",
  loading_image_model: "Loading the image model to preserve styling…",
};

export const INDICATOR_TITLE =
  "The GPU is getting ready ahead of the next render. You can direct as usual: a render sent now goes first.";

/** The status bar's indicator for the GPU lane's early work, or null when there is none. */
export function gpuIndicator(gpu: GpuView | null | undefined): { kind: GpuIndicatorKind; text: string } | null {
  const kind = gpu?.indicator;
  if (!kind || !(kind in TEXT)) return null;
  return { kind: kind as GpuIndicatorKind, text: gpu?.label || TEXT[kind as GpuIndicatorKind] };
}

/** The request the starting-image panel sends when it opens, changes its Hold choice or closes. */
export function nextSceneIntent(open: boolean, hold: boolean): { preparing: boolean; hold: boolean } {
  return { preparing: open, hold: open && hold };
}
