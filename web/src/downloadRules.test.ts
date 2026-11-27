// The question and the download before a training whose models are not on disk (training/downloads.py).
import { describe, expect, it } from "vitest";
import { trainState } from "./castRules";
import {
  decimalSize,
  declineLabel,
  downloadFraction,
  downloadProgressText,
  downloadPurpose,
  modelsOfferFrom,
  neededModelText,
} from "./downloadRules";

const OFFER = {
  models: [
    { label: "LTX-2.5 dev transformer", size_text: "42.0 GB", drive: "D:", free_bytes: 120_300_000_000 },
    { label: "BiRefNet background removal", size_text: "444 MB", drive: "D:", free_bytes: 120_300_000_000 },
  ],
  enough_space: true,
  text: "Training needs 2 models that aren't downloaded yet: …",
  space_text: null,
};

describe("the models a training needs", () => {
  it("writes sizes as the server's question does", () => {
    expect(decimalSize(1_812_400_000_000)).toBe("1.8 TB");
    expect(decimalSize(42_018_190_584)).toBe("42.0 GB");
    expect(decimalSize(444_473_596)).toBe("444 MB");
    expect(decimalSize(0)).toBe("0 MB");
    expect(decimalSize(null)).toBe("0 MB");
  });

  it("lists each model with its size and the free space of its drive", () => {
    expect(neededModelText(OFFER.models[0])).toBe("LTX-2.5 dev transformer · 42.0 GB · D: has 120.3 GB free");
  });

  it("finds the question in a refused Train's body, and nothing else", () => {
    expect(modelsOfferFrom({ detail: "x", models_needed: OFFER })).toBe(OFFER);
    expect(modelsOfferFrom({ detail: "a LoRA is training already" })).toBeNull();
    expect(modelsOfferFrom({ models_needed: { text: "no models" } })).toBeNull();
    expect(modelsOfferFrom(null)).toBeNull();
    expect(modelsOfferFrom("text")).toBeNull();
  });

  it("shows the download's bytes, percent and model where the training status appears", () => {
    const d = { running: true, state: "downloading", model: "LTX-2.5 dev transformer", index: 1, count: 2, done_bytes: 12_345_000_000, total_bytes: 42_462_664_180 };
    expect(downloadProgressText(d)).toBe("Downloading LTX-2.5 dev transformer (1 of 2) · 12.3 of 42.5 GB · 29%");
    expect(downloadFraction(d)).toBeCloseTo(0.2907, 3);
    expect(downloadProgressText({ ...d, count: 1, done_bytes: 200_000_000, total_bytes: 444_473_596, model: "BiRefNet background removal" })).toBe(
      "Downloading BiRefNet background removal · 200 MB of 444 MB · 44%",
    );
    expect(downloadProgressText({ ...d, state: "verifying" })).toBe("Verifying LTX-2.5 dev transformer (1 of 2)");
    expect(downloadFraction({ ...d, running: false })).toBeNull();
    expect(downloadFraction({ ...d, total_bytes: 0 })).toBeNull();
  });

  it("disables Train for every actor while a download runs, saying why to the others", () => {
    const ready = { can_train: true, note: null };
    const download = { running: true, actor_id: "a" };
    expect(trainState(ready, null, "a", true, download)).toEqual({ enabled: false, reason: null });
    expect(trainState(ready, null, "b", true, download)).toEqual({
      enabled: false,
      reason: "The models for another actor's training are downloading; one download runs at a time.",
    });
    expect(trainState(ready, null, "b", true, { running: false, actor_id: "a" })).toEqual({ enabled: true, reason: null });
    expect(trainState(ready, null, "b", true, null)).toEqual({ enabled: true, reason: null });
    // Another operation's download (the app's one download): Train waits for it too.
    expect(trainState(ready, null, "a", true, { running: true, operation: "length" })).toEqual({
      enabled: false,
      reason: "A model download is running; one download runs at a time.",
    });
  });
});

describe("W17: the director's model and the training environment", () => {
  it("asks for the director with Cancel (the operation does not run without it) and names it in the bar", () => {
    expect(declineLabel({ operation: "director", models: [], enough_space: true, text: "", space_text: null })).toBe("Cancel");
    expect(downloadPurpose({ running: true, state: "downloading", subject: "The director" })).toBe("For the director");
  });
  it("shows the environment's estimated size as the server words it", () => {
    const env = { label: "Training environment (Python packages and the LTX-2 trainer)", size_text: "about 80 MB", drive: "D:", free_bytes: 120_300_000_000 };
    expect(neededModelText(env)).toBe("Training environment (Python packages and the LTX-2 trainer) · about 80 MB · D: has 120.3 GB free");
  });
});
