import { describe, expect, it } from "vitest";
import { canStart, caveatFor, inputKey, jobLine, makeLabel, modeChoices, nextAttempt, resultFor, shouldPoll, type StartJobView, type StartResultView, type StartView } from "./startRules";

// Post-S13 S1: three ways to begin a scene (Fill, Fit, Generate).
const result = (over: Partial<StartResultView> = {}): StartResultView => ({
  job_id: "start_0000000000000001",
  mode: "fit",
  url: "/api/seed/start-image/start_0000000000000001/image.png",
  size: [768, 448],
  attempt: 0,
  seed: 20261124,
  model: { id: "flux2-klein-4b", family: "flux2-klein" },
  prompt: "image 1 is a photograph",
  text: null,
  actors: [],
  box: { x: 256, y: 0, w: 256, h: 448 },
  exact: false,
  notes: [],
  sha256: "ab",
  ...over,
});

const view = (over: Partial<StartView> = {}): StartView => ({
  modes: [
    { id: "fill", label: "Fill", available: true, note: null, model: null, notes: [] },
    { id: "fit", label: "Fit", available: true, note: null, model: { id: "flux2-klein-4b", family: "flux2-klein", label: "FLUX.2 [klein]" }, notes: [] },
    { id: "generate", label: "Generate", available: false, note: "Making a picture from words needs FLUX.2 [klein] 4B", model: null, notes: [] },
  ],
  running: null,
  last: null,
  result: null,
  paused_note: null,
  max_actors: 4,
  max_text_chars: 1000,
  ...over,
});

const job = (over: Partial<StartJobView> = {}): StartJobView => ({
  job_id: "start_0000000000000002",
  mode: "generate",
  state: "rendering",
  label: "Making the picture",
  attempt: 0,
  seed: 1,
  step: 2,
  steps: 4,
  fraction: 0.5,
  message: null,
  model: null,
  running: true,
  rendering_paused: true,
  cut_done: null,
  cut_total: null,
  ...over,
});

describe("the starting image's three ways to begin (post-S13 S1)", () => {
  it("offers Fill always and the others only with a model, saying why not", () => {
    const choices = modeChoices(view());
    expect(choices.map((c) => [c.id, c.disabled])).toEqual([["fill", false], ["fit", false], ["generate", true]]);
    expect(choices[2].title).toContain("needs FLUX.2 [klein] 4B");
    expect(choices[1].title).toContain("flux2-klein-4b");
    expect(modeChoices(null).map((c) => c.disabled)).toEqual([false, true, true]); // not loaded yet
  });

  it("shows a result only for its mode and the input it was made from", () => {
    const file = new File(["x"], "tall.png", { lastModified: 5 });
    const key = inputKey("fit", file, "", []);
    const made = { start_0000000000000001: key };
    expect(resultFor(view({ result: result() }), "fit", made, key)?.job_id).toBe("start_0000000000000001");
    expect(resultFor(view({ result: result() }), "generate", made, key)).toBeNull();
    const other = inputKey("fit", new File(["xy"], "wide.png", { lastModified: 5 }), "", []);
    expect(resultFor(view({ result: result() }), "fit", made, other)).toBeNull(); // another photo: make it again
    expect(inputKey("generate", null, " a  red barn ", ["actor_1"])).toBe(inputKey("generate", null, "a red barn", ["actor_1"]));
    expect(inputKey("generate", null, "a red barn", [])).not.toBe(inputKey("generate", null, "a red barn", ["actor_1"]));
  });

  it("names the buttons and counts the attempts for a new seed", () => {
    expect(makeLabel("fit", null)).toBe("Fill the sides");
    expect(makeLabel("fit", result())).toBe("Fill again");
    expect(makeLabel("generate", null)).toBe("Generate");
    expect(makeLabel("generate", result({ mode: "generate" }))).toBe("Generate again");
    expect(nextAttempt(null)).toBe(0);
    expect(nextAttempt(result({ attempt: 2 }))).toBe(3);
  });

  it("starts the scene only from a finished picture (or a chosen photo for Fill)", () => {
    const file = new File(["x"], "a.png");
    expect(canStart("fill", file, null, false)).toBe(true);
    expect(canStart("fill", null, null, false)).toBe(false);
    expect(canStart("fit", file, null, false)).toBe(false);
    expect(canStart("fit", file, result(), false)).toBe(true);
    expect(canStart("generate", null, result({ mode: "generate" }), true)).toBe(false); // a job runs
  });

  it("marks what did not pass its measured test", () => {
    const v = view({ actors_caveat: "Experimental with actors" });
    v.modes[1].caveat = "Experimental: seams";
    expect(caveatFor(v, "fit", 0)).toBe("Experimental: seams");
    expect(caveatFor(v, "generate", 0)).toBeNull();
    expect(caveatFor(v, "generate", 1)).toBe("Experimental with actors");
    expect(caveatFor(null, "fit", 0)).toBeNull();
  });

  it("says what the job does and polls while it runs", () => {
    expect(jobLine(job())).toBe("Making the picture · step 2 of 4");
    expect(jobLine(job({ state: "cutting", label: "Cutting out the actors' photos", cut_done: 1, cut_total: 2 }))).toBe(
      "Cutting out the actors' photos (1 of 2)",
    );
    expect(jobLine(job({ state: "pausing", label: "Pausing rendering" }))).toBe("Pausing rendering…");
    expect(jobLine(job({ state: "failed", running: false, message: "The starting image failed" }))).toBe("The starting image failed");
    expect(jobLine(null)).toBeNull();
    expect(shouldPoll(view({ running: job() }))).toBe(true);
    expect(shouldPoll(view())).toBe(false);
  });
});
