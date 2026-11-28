// What the GPU lane does ahead of the next render (pure).
//
// Nothing loads the video model ahead of need (post-S13 W18): a worker's first render loads it, and the scene's
// progress says so. A scene's next bundle (Ingredients for the next scene, or the starting-image panel opened) is
// switched to early while the GPU is idle and a worker runs, and the image model is loaded early beside a running
// worker when a Hold switch turns on. The status bar shows one quiet indicator while any of it runs.

import type { GpuView } from "./api";

export type GpuIndicatorKind = "switching" | "loading_image_model";

const TEXT: Record<GpuIndicatorKind, string> = {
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
