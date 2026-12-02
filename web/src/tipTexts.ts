// Tips (post-S13 W42): short, plain hints where they help, each written from what was measured (pure).
//
// The Owner, 2026-11-29: "also include hints/suggestions in the UI where appropriate so the user knows how to best use
// the tool." A tip is a muted line (or a tooltip) that never blocks or gates anything; Settings > General "Show tips"
// (on by default) hides them all. Each tip names the slice whose measurement it states.

export type TipId =
  | "direction-action"
  | "keyframe-movement"
  | "keyframe-last-moment"
  | "keyframe-face"
  | "keyframe-preview"
  | "storyboard-keyframes-first"
  | "storyboard-one-movement"
  | "storyboard-length"
  | "face-hair"
  | "references-five"
  | "length-cost"
  | "length-continuation"
  | "models-4bit"
  | "models-switches"
  | "models-lora-off"
  | "size-speed";

export interface Tip {
  text: string;
  where: string; // where the page shows it (the inventory); each entry's comment names what it states
}

export const TIPS: Record<TipId, Tip> = {
  "direction-action": {
    text: "Describe what is seen happening, in order, in a few simple steps. The director keeps the camera still unless your words or Camera… ask for a move.",
    where: "Direction bar, with the director on",
    // Basis: config/director.system.default.md "The prompt": the action in 1 to 3 short steps, and the camera holds
    // still unless the user's words ask (tests/unit/test_director_led.py::test_the_guidance_says_what_the_gates_enforced)
  },
  "keyframe-movement": {
    text: "Say in your words how the people move to reach the end picture: with little movement in the words, the video stays put and the picture fades in at the end.",
    where: "End picture slot, once an end picture is set (direction bar, new scene, a storyboard beat's More)",
    // Basis: W41b: the dissolve followed the prompt; movement-rich words walked onto the keyframe
  },
  "keyframe-last-moment": {
    text: "The end picture is the segment's last moment: the video ends exactly on it.",
    where: "End picture menu (the four ways to set it)",
    // Basis: W41: the guide pins the render's last frame (frames-1, strength 1.0)
  },
  "keyframe-face": {
    text: "If the face matters, ask the edit for a closer framing: the image model keeps a small face less faithfully.",
    where: "End picture: Edit with the image model",
    // Basis: W41b: a full-body edit kept 0.29 of the face (63 px high), a closer one 0.59 (87 px)
  },
  "keyframe-preview": {
    text: "A frame picked from a video-model preview ends most naturally: it already has the scene's look and movement.",
    where: "End picture: Pick a frame",
    // Basis: W41: the preview-frame keyframe ended without a dissolve
  },
  "storyboard-keyframes-first": {
    text: "Write each beat and check its end picture (seconds each); Make the video then sends the beats you have seen to the video model, in order.",
    where: "Storyboard panel, under its title",
    // Basis: The Owner's plan (W41, W42); W44: pictures in seconds, video once
  },
  "storyboard-one-movement": {
    text: "One clear movement per beat: each beat becomes one segment, and its end picture shows where the movement ends.",
    where: "Storyboard panel, the first beat's box",
    // Basis: W42: a beat is never split; W41b: one movement the words describe
  },
  "storyboard-length": {
    text: "A beat lasts as long as its action needs, up to the longest segment (Settings > General).",
    where: "Storyboard panel, a beat's More",
    // Basis: W38: lengths are predicted from the prompt, capped by the longest-segment setting
  },
  "face-hair": {
    text: "Face & hair takes only the face and hair from a picture; the clothes come from the scene.",
    where: "References panel and the new scene's references",
    // Basis: W17 / W30: Face & hair has the director describe only the face and hair (the clothing rule)
  },
  "references-five": {
    text: "Up to five pictures. For a face, turn on Face & hair so the clothes come from the scene.",
    where: "References panel and the new scene's references",
    // Basis: I4: at most five references; W30 / W34: Face & hair
  },
  "length-cost": {
    text: "Longer segments take more than proportionally longer to make, and may need more GPU memory.",
    where: "Settings > General > Segment length",
    // Basis: W38: render time grows faster than the length. Memory: "may", as W64's 20 s did not raise the peak at
    // 768x448 on a 12 GiB cap (the words' encoding did), and lengths were not compared at larger sizes
  },
  "length-continuation": {
    text: "A segment that continues the one before is at most 19 s: it carries 1 s of the one before.",
    where: "Settings > General > Segment length",
    // Basis: W38c: continuations cap at 456 published frames
  },
  "models-4bit": {
    text: "A 4-bit model file saves memory, but each LoRA then costs extra memory.",
    where: "Settings > Models",
    // Basis: S14 / W39: NVFP4 files run LoRAs as run-time hooks
  },
  "models-switches": {
    text: "LoRA switches belong to one model file: another file has its own switches.",
    where: "Settings > Models",
    // Basis: W39: switches are kept per model file
  },
  "models-lora-off": {
    text: "If scenes go wrong after you add a LoRA, try switching it off.",
    where: "Settings > Models",
    // Basis: W38c: plain LoRAs changed the opening; clean with them off
  },
  "size-speed": {
    text: "Larger sizes are slower and need more GPU memory; the estimate beside each size says about how long a segment takes.",
    where: "Settings > General > Render size",
    // Basis: D5d: the measured render times per size. Memory: W64's 20 s openings took 8.62 GiB of the card at 768x448
    // and 15.78 at 1536x896
  },
};

export function tipText(id: TipId): string {
  return TIPS[id].text;
}

/** The tips a place shows (none while tips are hidden). */
export function shownTips(ids: TipId[], shown: boolean): string[] {
  return shown ? ids.map(tipText) : [];
}
