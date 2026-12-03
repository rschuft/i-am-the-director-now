// W87 (#26): Train trains the video LoRA, then the picture LoRA: the progress line names the part and what comes next,
// the button names what it starts, "Train the picture LoRA" shows for an actor with a video LoRA, one line per LoRA.
import { describe, expect, it } from "vitest";
import {
  nextPartText,
  PART_LABEL,
  partResultLines,
  pictureTrainState,
  trainButtonText,
  trainingProgressParts,
  trainingProgressText,
} from "./castRules";

const job = {
  state: "training",
  label: "Training",
  step: 300,
  total: 1500,
  loss: 0.41,
  health: "normal" as const,
  eta_s: 744,
  running: true,
};

describe("the parts of an actor's training", () => {
  it("names the part on the progress line and says what the press trains next", () => {
    expect(trainingProgressText({ ...job, part: "video", then: "picture" })).toBe(
      "Video LoRA: Training · step 300 of 1500 · Learning normally · about 12 min left. The picture LoRA trains next.",
    );
    expect(trainingProgressText({ ...job, step: 40, total: 1000, part: "picture", then: null, eta_s: 61 })).toBe(
      "Picture LoRA: Training · step 40 of 1000 · Learning normally · about 1 min left",
    );
    expect(trainingProgressParts({ ...job, part: "picture" }).before).toBe("Picture LoRA: Training · step 300 of 1500");
    expect(nextPartText({ then: "picture" })).toBe("The picture LoRA trains next.");
    expect(nextPartText({ then: null })).toBe("");
    expect(nextPartText({})).toBe("");
    // A job without a part (an earlier build, or a runtime without the picture LoRA) reads as before.
    expect(trainingProgressText(job)).toBe("Training · step 300 of 1500 · Learning normally · about 12 min left");
    expect(PART_LABEL).toEqual({ video: "Video LoRA", picture: "Picture LoRA" });
  });

  it("names on Train's button what it starts", () => {
    expect(trainButtonText(false, true)).toBe("Train LoRAs");
    expect(trainButtonText(true, true)).toBe("Train LoRAs again");
    expect(trainButtonText(false, false)).toBe("Train LoRA");
    expect(trainButtonText(true, false)).toBe("Train again");
  });

  it("offers Train the picture LoRA for an actor with a video LoRA, under Train's own gate", () => {
    const open = { enabled: true, reason: null };
    const shut = { enabled: false, reason: "Another actor's LoRA is training; one runs at a time." };
    expect(pictureTrainState(open, true, true)).toEqual({ shown: true, enabled: true });
    expect(pictureTrainState(shut, true, true)).toEqual({ shown: true, enabled: false });
    expect(pictureTrainState(open, false, true)).toEqual({ shown: false, enabled: false });
    expect(pictureTrainState(open, true, false)).toEqual({ shown: false, enabled: false });
  });

  it("shows one line per LoRA afterwards", () => {
    const video = { state: "done", label: "Done", message: "Bound: ada-1a2b. Scenes with Ada use it from the next segment." };
    const picture = {
      state: "failed",
      label: "Failed",
      message: "Training failed while loading the model: made up. The video LoRA is kept.",
    };
    expect(partResultLines(video, picture, true)).toEqual([
      { part: "video", state: "done", text: "Video LoRA: Bound: ada-1a2b. Scenes with Ada use it from the next segment." },
      {
        part: "picture",
        state: "failed",
        text: "Picture LoRA: Failed: Training failed while loading the model: made up. The video LoRA is kept.",
      },
    ]);
    expect(partResultLines(video, null, false)).toEqual([
      { part: "video", state: "done", text: "Bound: ada-1a2b. Scenes with Ada use it from the next segment." },
    ]);
    expect(partResultLines(null, undefined, true)).toEqual([]);
  });
});
