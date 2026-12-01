import { describe, expect, it } from "vitest";
import {
  aspectOf,
  boxHint,
  captionProgressText,
  captionStatusText,
  clampBox,
  triggerOriginText,
  drawnBox,
  durationText,
  moveBox,
  orientationOf,
  rebucket,
  resizeBox,
  syncedCaption,
  trainingCaption,
  trainingFraction,
  trainingProgressParts,
  trainingProgressText,
  HEALTH_TEXT,
  trainState,
  castPickerNote,
  loraStatusText,
  loraUseText,
  sceneUseText,
  triggerHelp,
  triggerProblem,
  uncoverBy,
  upscaled,
  viewControl,
  deleteActorText,
  deleteLoraText,
} from "./castRules";

describe("where and how an actor is used next", () => {
  it("points to the starting image's Cast row when no scene runs", () => {
    expect(sceneUseText("Ada", 3, false)).toBe(
      "To use Ada: close the Cast, choose the starting image, pick Ada under Cast below it, then Start scene.",
    );
  });

  it("points to References when a scene runs, and to New scene for a new one", () => {
    const text = sceneUseText("Ada", 3, true);
    expect(text).toContain("open References below the direction bar");
    expect(text).toContain('choose Ada under "Actor from the cast" and press Add actor');
    expect(text).toContain("For a new scene: press New scene, then pick Ada under Cast.");
  });

  it("says what a scene needs first without a cropped photo", () => {
    expect(sceneUseText("Ada", 0, true)).toBe("Ada can join a scene once a photo is cropped (choose its box above).");
    expect(castPickerNote(1, 0)).toMatch(/no cropped photo yet/);
    expect(castPickerNote(3, 0)).toMatch(/None of the 3 actors/);
    expect(castPickerNote(2, 1)).toBeNull();
    expect(castPickerNote(0, 0)).toBeNull();
  });

  it("says what is used of the LoRA", () => {
    expect(loraUseText("Ada", null, null)).toMatch(/^LoRA: none, so scenes with Ada use the photos only/);
    expect(loraUseText("Ada", "ada-1", true)).toMatch(/^LoRA ada-1: loaded, so the segments Ada is in use it, and only those/);
    expect(loraUseText("Ada", "ada-1", false)).toMatch(/bound but not loaded in this launch.*restart the app/);
  });
});

describe("the actor's LoRA line shows the state, not a do-nothing choice", () => {
  it("says how to get a LoRA when there is none", () => {
    expect(loraStatusText("none", null, false)).toBe(
      "No LoRA yet: Train LoRA below trains one from these photos and binds it here when it finishes",
    );
  });

  it("shows a training of this actor as a state", () => {
    expect(loraStatusText("none", null, true)).toBe("Training now: the new LoRA is bound to this actor when it finishes");
    expect(loraStatusText("bound ada-1", "ada-1", true)).toBe(
      "bound ada-1 · a new LoRA is training now and replaces it when it finishes",
    );
  });

  it("keeps the bound LoRA's own status", () => {
    expect(loraStatusText("bound ada-1 (not loaded now)", "ada-1", false)).toBe("bound ada-1 (not loaded now)");
  });
});

describe("the trigger word says what it is", () => {
  it("explains the made-up letters and that the app adds it", () => {
    const help = triggerHelp("Ryan");
    expect(help).toMatch(/^A made-up word the LoRA learns to mean Ryan/);
    expect(help).toContain("not an acronym");
    expect(help).toContain("The app adds it for you");
    expect(help).toContain("in front of every training caption");
    expect(help).toContain("after Ryan in the director's prompts");
    expect(help).toContain("type it yourself only with the director off.");
  });
});

describe("the View dropdown and the framing buttons are one choice", () => {
  it("shows a full-body crop as Full body and offers nothing else", () => {
    const body = viewControl("body", "three_quarter");
    expect(body.value).toBe("full");
    expect(body.options).toEqual([["full", "Full body"]]);
    expect(body.locked).toBe(true);
    expect(body.title).toMatch(/Head & shoulders/);
  });

  it("offers a head-and-shoulders crop its angles only", () => {
    const head = viewControl("head", "profile");
    expect(head.value).toBe("profile");
    expect(head.options.map(([k]) => k)).toEqual(["face", "three_quarter", "profile"]);
    expect(head.locked).toBe(false);
    expect(viewControl("head", "full").value).toBe("");
    expect(viewControl(null, null).value).toBe("");
  });
});

describe("the dialog's error line and the control the user used", () => {
  const line = { top: 700, bottom: 740 }; // at the bottom of a dialog from 16 to 740
  it("scrolls by just what it would cover, with a small gap, and only then", () => {
    expect(uncoverBy({ top: 650, bottom: 690 }, line, 16)).toBe(0); // above it
    expect(uncoverBy({ top: 650, bottom: 700 }, line, 16)).toBe(0); // touching it
    expect(uncoverBy({ top: 680, bottom: 710 }, line, 16)).toBe(18); // partly under it
    expect(uncoverBy({ top: 705, bottom: 735 }, line, 16)).toBe(43); // all of it under it
    expect(uncoverBy({ top: 745, bottom: 780 }, line, 16)).toBe(0); // out of sight: the dialog stays where it is
  });

  it("never scrolls the control's own top out of view", () => {
    expect(uncoverBy({ top: 20, bottom: 735 }, line, 16)).toBe(4);
    expect(uncoverBy({ top: 10, bottom: 735 }, line, 16)).toBe(0);
  });
});

describe("cast boxes", () => {
  it("keeps a box inside the photo, shrinking it around its centre", () => {
    expect(clampBox({ x: -50, y: 10, w: 200, h: 100 }, 1000, 800)).toEqual({ x: 0, y: 10, w: 200, h: 100 });
    expect(clampBox({ x: 0, y: 0, w: 2000, h: 1000 }, 1000, 800)).toEqual({ x: 0, y: 250, w: 1000, h: 500 });
  });

  it("moves inside the photo", () => {
    expect(moveBox({ x: 900, y: 0, w: 100, h: 60 }, 50, -20, 1000, 800)).toEqual({ x: 900, y: 0, w: 100, h: 60 });
    expect(moveBox({ x: 10, y: 10, w: 100, h: 60 }, 5, 5, 1000, 800)).toEqual({ x: 15, y: 15, w: 100, h: 60 });
  });

  it("resizes with the bucket aspect locked and never past the photo", () => {
    const grown = resizeBox({ x: 0, y: 0, w: 768, h: 448 }, 100, "landscape", 2000, 2000);
    expect(grown.w / grown.h).toBeCloseTo(aspectOf("landscape"), 1);
    const capped = resizeBox({ x: 500, y: 0, w: 448, h: 768 }, 5000, "portrait", 1000, 1000);
    expect(capped.x + capped.w).toBeLessThanOrEqual(1000);
    expect(capped.h).toBeLessThanOrEqual(1000);
    const tiny = resizeBox({ x: 0, y: 0, w: 100, h: 58 }, -500, "landscape", 1000, 1000);
    expect(Math.min(tiny.w, tiny.h)).toBeGreaterThanOrEqual(63);
  });

  it("draws from either corner at the bucket aspect", () => {
    const box = drawnBox(500, 500, 300, 100, "portrait", 2000, 2000);
    expect(orientationOf(box)).toBe("portrait");
    expect(box.x + box.w).toBe(500);
    expect(box.w / box.h).toBeCloseTo(aspectOf("portrait"), 1);
  });

  it("switches the bucket around the same centre", () => {
    const box = rebucket({ x: 100, y: 100, w: 768, h: 448 }, "portrait", 3000, 3000);
    expect(orientationOf(box)).toBe("portrait");
    expect(Math.abs(box.x + box.w / 2 - 484)).toBeLessThanOrEqual(1);
  });

  it("flags a region under 448 px on its short side", () => {
    expect(upscaled({ x: 0, y: 0, w: 600, h: 350 })).toBe(true);
    expect(upscaled({ x: 0, y: 0, w: 768, h: 448 })).toBe(false);
  });
});

describe("cast texts", () => {
  it("prepends the trigger as the trainer will", () => {
    expect(trainingCaption("annakzq", "A woman with short hair.")).toBe("annakzq A woman with short hair.");
    expect(trainingCaption("annakzq", "  ")).toBeNull();
  });

  it("checks triggers", () => {
    expect(triggerProblem("annakzq", [])).toBeNull();
    expect(triggerProblem("Anna kzq", [])).not.toBeNull();
    expect(triggerProblem("ann", [])).not.toBeNull();
    expect(triggerProblem("benqq1", ["BENQQ1"])).toMatch(/already/);
  });

  it("says what the user has to do, and only that", () => {
    expect(boxHint(1, true, true)).toBeNull();
    expect(boxHint(2, false, true)).toMatch(/click/);
    expect(boxHint(0, false, true)).toMatch(/draw/i);
    expect(boxHint(0, false, false)).toMatch(/draw/i);
  });

  it("reports caption progress", () => {
    expect(captionProgressText({ pending: 0, batch: 0, done: 0 })).toBeNull();
    expect(captionProgressText({ pending: 2, batch: 5, done: 3 })).toBe("Drafting captions: 3 of 5 done");
    expect(captionStatusText("drafting", null)).toBe("Drafting…");
    expect(captionStatusText(null, "edited")).toBe("Edited");
  });

  it("says a restored actor's trigger is its LoRA's own, not an edit (W4)", () => {
    expect(triggerOriginText("lora")).toBe("the LoRA's own");
    expect(triggerOriginText("edited")).toBe("edited");
    expect(triggerOriginText("generated")).toBe("generated");
  });
});

// --- training and the caption fix --------------------------------------------------

describe("deleting an actor (W23)", () => {
  it("asks in plain words and says the trained LoRA goes for good", () => {
    const text = deleteActorText("Wren");
    expect(text.startsWith("Delete Wren?")).toBe(true);
    expect(text).toContain("any LoRA the app trained for them are deleted from this PC");
    expect(text).toContain("cannot be undone");
    expect(text).not.toMatch(/restore/i);
  });
  it("asks the same way for a LoRA without an actor (W23b)", () => {
    expect(deleteLoraText("wren-0001")).toBe("Delete LoRA wren-0001? Its files are deleted from this PC. This cannot be undone.");
  });
  it("says an actor's old LoRA is a video LoRA now, not that it is not loaded (W23b)", () => {
    const text = loraUseText("Ash", "sunbeam", false, true, true);
    expect(text).toBe("LoRA sunbeam: now a video LoRA used in every render; set its strength in Settings → Models.");
    expect(text).not.toMatch(/not loaded/);
  });
});

describe("actor LoRA training", () => {
  const job = {
    state: "training",
    label: "Training",
    step: 300,
    total: 1500,
    loss: 0.41234,
    health: "normal" as const,
    eta_s: 744,
    running: true,
  };

  it("says what the job does, with steps, the health hint and the time left (no loss number)", () => {
    expect(trainingProgressText(job)).toBe("Training · step 300 of 1500 · Learning normally · about 12 min left");
    expect(trainingProgressText({ ...job, step: 40, health: "early" })).toBe(
      "Training · step 40 of 1500 · Early stage training · about 12 min left",
    );
    expect(trainingProgressText({ ...job, health: "wrong" })).toBe(
      "Training · step 300 of 1500 · Something's wrong, consider stopping · about 12 min left",
    );
    expect(trainingProgressText({ ...job, health: null })).toBe("Training · step 300 of 1500 · about 12 min left");
    expect(trainingProgressText({ ...job, health: undefined, eta_s: null })).toBe("Training · step 300 of 1500");
    for (const health of ["early", "normal", "wrong"] as const) {
      expect(trainingProgressText({ ...job, health })).not.toMatch(/loss|0\.41/);
      expect(HEALTH_TEXT[health].title).toMatch(/^[A-Z][^.]*\.$/); // one plain sentence, no number
      expect(HEALTH_TEXT[health].title).not.toMatch(/[0-9]/);
    }
    expect(trainingProgressParts({ ...job, health: "wrong" })).toEqual({
      before: "Training · step 300 of 1500",
      health: "wrong",
      after: "about 12 min left",
    });
    // The hint belongs to the training steps only; an unknown state from a newer server shows nothing.
    expect(trainingProgressParts({ ...job, state: "exporting", label: "Saving the LoRA", health: "normal" }).health).toBeNull();
    expect(trainingProgressParts({ ...job, health: "great" as never }).health).toBeNull();
    expect(trainingProgressText({ ...job, state: "loading", label: "Loading the model", step: 16, total: 48, eta_s: null })).toBe(
      "Loading the model · block 16 of 48",
    );
    expect(trainingProgressText({ ...job, state: "preprocessing", label: "Encoding the photos", step: null })).toBe("Encoding the photos");
  });

  it("shows a bar only while training steps run", () => {
    expect(trainingFraction(job)).toBeCloseTo(0.2);
    expect(trainingFraction({ ...job, state: "loading" })).toBeNull();
    expect(trainingFraction({ ...job, running: false })).toBeNull();
  });

  it("writes durations plainly", () => {
    expect(durationText(null)).toBeNull();
    expect(durationText(42)).toBe("42 s");
    expect(durationText(744)).toBe("12 min");
    expect(durationText(3900)).toBe("1 h 05 min");
  });

  it("enables Train only with enough photos and no other training", () => {
    const ready = { can_train: true, note: null };
    expect(trainState(ready, null, "a", true)).toEqual({ enabled: true, reason: null });
    expect(trainState({ can_train: false, note: "Add photos: 3 of the 8 needed are cropped and captioned." }, null, "a", true)).toEqual({
      enabled: false,
      reason: "Add photos: 3 of the 8 needed are cropped and captioned.",
    });
    expect(trainState(ready, { actor_id: "b" }, "a", true).enabled).toBe(false);
    expect(trainState(ready, { actor_id: "a" }, "a", true)).toEqual({ enabled: false, reason: null });
    expect(trainState(ready, null, "a", false).enabled).toBe(false);
    const picture = "Rendering is paused while the starting image is made.";
    expect(trainState(ready, null, "a", true, null, picture)).toEqual({ enabled: false, reason: `${picture} Wait for it to finish first.` });
    expect(trainState(ready, { actor_id: "a" }, "a", true, null, picture).reason).toBeNull(); // its own training
    expect(trainState({ can_train: false, note: "Add photos." }, null, "a", true, null, picture).reason).toBe("Add photos.");
  });
});

describe("caption field (fix)", () => {
  it("never replaces words being typed by a refreshed caption", () => {
    expect(syncedCaption("my own words", "a drafted caption", true)).toBe("my own words");
    expect(syncedCaption("", "a drafted caption", false)).toBe("a drafted caption");
    expect(syncedCaption("old", null, false)).toBe("");
  });
});
