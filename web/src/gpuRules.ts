// What the GPU lane does ahead of the next render (pure).
//
// Nothing loads the video model ahead of need (post-S13 W18): a worker's first render loads it, and the scene's
// progress says so. The image model is loaded early beside a running worker when a keyframe edit opens (W41). The status
// bar shows one quiet indicator while it runs. (W37 removed the early switch to the next scene's bundle, which only
// Ingredients scenes needed.)

import type { GpuView } from "./api";

export type GpuIndicatorKind = "loading_image_model" | "unloading_video_model";

const TEXT: Record<GpuIndicatorKind, string> = {
  loading_image_model: "The image model is making an end picture…",
  unloading_video_model: "Unloading the video model for the end picture; it loads again for the next segment…",
};

export const INDICATOR_TITLE =
  "The GPU is getting ready ahead of the next render. You can direct as usual: a render sent now goes first.";

/** The status bar's indicator for the GPU lane's early work, or null when there is none. */
export function gpuIndicator(gpu: GpuView | null | undefined): { kind: GpuIndicatorKind; text: string } | null {
  const kind = gpu?.indicator;
  if (!kind || !(kind in TEXT)) return null;
  return { kind: kind as GpuIndicatorKind, text: gpu?.label || TEXT[kind as GpuIndicatorKind] };
}

