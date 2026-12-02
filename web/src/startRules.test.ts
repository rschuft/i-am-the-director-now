import { describe, expect, it } from "vitest";
import {
  canStart,
  caveatFor,
  fitModeChoices,
  fitModeOf,
  GREEN_OUTPAINT_HELP,
  inputKey,
  jobLine,
  generatedResult,
  keptResult,
  makeLabel,
  modeChoices,
  nextAttempt,
  resultFor,
  shouldPoll,
  shownResult,
  type StartJobView,
  type StartResultView,
  type StartView,
} from "./startRules";

// Three ways to begin a scene (Fill, Fit, Generate).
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
    { id: "fit", label: "Fit", available: true, note: null, model: null, notes: [] },
    { id: "generate", label: "Generate", available: false, note: "Making a picture from words needs FLUX.2 [klein] 4B", model: null, notes: [] },
  ],
  fit_modes: [
    { id: "blurred", label: "Blurred sides", available: true, note: null, model: null, notes: [], caveat: null },
    {
      id: "outpaint",
      label: "Outpaint (experimental)",
      available: true,
      note: null,
      model: { id: "flux2-klein-4b", family: "flux2-klein", label: "FLUX.2 [klein]" },
      notes: [],
      caveat: "Experimental: seams. Blurred sides is the reliable option.",
    },
  ],
  fit_mode: "blurred",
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

describe("the starting image's three ways to begin", () => {
  it("offers Fill always and the others only with a model, saying why not", () => {
    const choices = modeChoices(view());
    expect(choices.map((c) => [c.id, c.disabled])).toEqual([["fill", false], ["fit", false], ["generate", true]]);
    expect(choices[2].title).toContain("needs FLUX.2 [klein] 4B");
    expect(choices[1].title).toContain("blurred copy"); // Fit needs no model by default
    expect(modeChoices(null).map((c) => c.disabled)).toEqual([false, true, true]); // not loaded yet
  });

  it("offers Fit's blurred sides always and outpaint only with a model, marked experimental", () => {
    expect(fitModeOf(view())).toBe("blurred");
    expect(fitModeOf(view({ fit_mode: "outpaint" }))).toBe("outpaint");
    expect(fitModeOf(null)).toBe("blurred"); // the default before the server answered
    const choices = fitModeChoices(view());
    expect(choices.map((c) => [c.id, c.label, c.disabled])).toEqual([
      ["blurred", "Blurred sides", false],
      ["outpaint", "Outpaint (experimental)", false],
    ]);
    expect(choices[1].title).toContain("flux2-klein-4b");
    const none = view();
    none.fit_modes![1] = { ...none.fit_modes![1], available: false, note: "No image model is installed", model: null };
    expect(fitModeChoices(none)[1]).toMatchObject({ disabled: true, title: "No image model is installed" });
    expect(fitModeChoices(null).map((c) => c.disabled)).toEqual([false, true]);
    // W16: not installed but downloadable: it can be picked, and making the picture asks to download it first.
    none.fit_modes![1] = { ...none.fit_modes![1], download: true };
    expect(fitModeChoices(none)[1]).toMatchObject({ disabled: false });
    expect(fitModeChoices(none)[1].title).toContain("asks to download it first");
    const generate = view();
    generate.modes = generate.modes.map((m) => (m.id === "generate" ? { ...m, available: false, note: "No image model", download: true } : m));
    expect(modeChoices(generate)[2]).toMatchObject({ id: "generate", disabled: false });
    expect(modeChoices(generate)[2].title).toContain("asks to download it first");
  });

  it("on the green path, Fit uses the server's mode (outpaint by default) labelled without the experimental mark", () => {
    const green = view({ fit_mode: "outpaint" });
    green.fit_modes![1] = {
      ...green.fit_modes![1],
      label: "Outpaint",
      green: true,
      caveat: "If the sides look wrong, try Blurred sides.",
    };
    expect(fitModeOf(green)).toBe("outpaint"); // the server's default on the green path
    expect(fitModeOf({ ...green, fit_mode: "blurred" })).toBe("blurred"); // the user's stored choice wins
    const choices = fitModeChoices(green);
    expect(choices.map((c) => [c.id, c.label, c.disabled])).toEqual([
      ["blurred", "Blurred sides", false],
      ["outpaint", "Outpaint", false],
    ]);
    expect(choices[1].title).toBe(`${GREEN_OUTPAINT_HELP} (flux2-klein-4b)`);
    expect(choices[1].title).not.toContain("experimental");
    expect(caveatFor(green, "fit", 0, fitModeOf(green))).toBe("If the sides look wrong, try Blurred sides.");
    expect(makeLabel("fit", null, fitModeOf(green))).toBe("Fill the sides");
    // the earlier path keeps its experimental label, help and caveat
    expect(fitModeChoices(view())[1].title).toContain("Outpaint (experimental)");
    expect(fitModeChoices(null)[1].label).toBe("Outpaint"); // before the server answered (disabled)
  });

  it("keeps a Fit result per Fit mode: switching the mode needs its own picture", () => {
    const file = new File(["x"], "tall.png", { lastModified: 5 });
    const blurred = inputKey("fit", file, "", [], "blurred");
    expect(inputKey("fit", file, "", [])).toBe(blurred); // the default
    expect(inputKey("fit", file, "", [], "outpaint")).not.toBe(blurred);
    const made = { start_0000000000000001: blurred };
    expect(resultFor(view({ result: result({ fit_mode: "blurred" }) }), "fit", made, blurred)?.job_id).toBe("start_0000000000000001");
    expect(resultFor(view({ result: result({ fit_mode: "blurred" }) }), "fit", made, inputKey("fit", file, "", [], "outpaint"))).toBeNull();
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
    expect(makeLabel("fit", null, "outpaint")).toBe("Fill the sides");
    expect(makeLabel("fit", result(), "outpaint")).toBe("Fill again");
    expect(makeLabel("fit", null)).toBe("Blur the sides"); // blurred is the default
    expect(makeLabel("fit", result({ fit_mode: "blurred", seed: null, model: null }), "blurred")).toBeNull(); // no "again"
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
    expect(caveatFor(v, "fit", 0)).toBeNull(); // blurred sides: no mark
    expect(caveatFor(v, "fit", 0, "outpaint")).toBe("Experimental: seams. Blurred sides is the reliable option.");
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

// W86 (ruling C4): the kept starting picture the server keeps (the next new scene's storyboard start).
describe("the kept starting picture", () => {
  const start = (record: Record<string, unknown> | null, job = "start_0000000000000009") => ({
    id: "k_000000000001",
    url: "/api/keyframes/k_000000000001/keyframe.png?v=1",
    sha256: "cd",
    width: 768,
    height: 448,
    made: record ? { start_record: record, job_id: job } : { framing: { reason: "faces" } },
  });
  const generated = { mode: "generate", text: "A red barn in snow.", actors: [{ actor_id: "actor_1" }], seed: 7, attempt: 2, model: { id: "m", family: "f" } };

  it("reads a Fit or Generate picture with its words, actors and attempt; an upload's cut is no kept picture", () => {
    const kept = keptResult(start(generated));
    expect(kept).toMatchObject({ kept: "k_000000000001", job_id: "start_0000000000000009", mode: "generate", text: "A red barn in snow.", actors: ["actor_1"], attempt: 2, seed: 7 });
    expect(nextAttempt(kept)).toBe(3);
    expect(makeLabel("generate", kept)).toBe("Generate again");
    expect(keptResult(start(null))).toBeNull();
    expect(keptResult(null)).toBeNull();
  });

  it("shows the kept picture for its own mode: the one this page asked for while its input is the same, one from before unless a new photo was chosen", () => {
    const kept = keptResult(start({ mode: "fit", fit_mode: "blurred", attempt: 0 }));
    expect(shownResult(view(), kept, "fit", {}, "", false)).toBe(kept); // after a restart, or from another tab
    expect(shownResult(view(), kept, "fit", {}, "fit:x", true)).toBeNull(); // a new photo was chosen: it is not that one's
    expect(shownResult(view(), kept, "generate", {}, "", false)).toBeNull(); // another mode
    expect(shownResult(view(), kept, "fill", {}, "", false)).toBeNull();
    const mine = { start_0000000000000009: "fit:a" };
    expect(shownResult(view(), kept, "fit", mine, "fit:a", true)).toBe(kept); // made here for this photo
    expect(shownResult(view(), kept, "fit", mine, "fit:b", true)).toBeNull();
    const own = result({ job_id: "start_0000000000000002" });
    expect(shownResult(view({ result: own }), kept, "fit", { start_0000000000000002: "fit:a" }, "fit:a", true)).toBe(own);
  });
});

describe("a Generate picture kept in an end-picture place (W86)", () => {
  const picture = {
    id: "k_0123456789abcdef",
    source: "generate" as const,
    source_label: "Generated",
    sha256: "ab",
    width: 768,
    height: 448,
    url: "/media/k.png",
    made: { text: "she stands by the window", seed: 7, attempt: 1, model: { id: "klein", family: "flux" }, actors: ["a_1"] } as never,
  };

  it("shows as the panel's made picture, from its record; the job that made it decides when it shows", () => {
    const shown = generatedResult(picture, null);
    expect(shown).toMatchObject({ job_id: "", kept: picture.id, mode: "generate", url: picture.url, size: [768, 448], seed: 7, attempt: 1 });
    expect(shown.text).toBe("she stands by the window");
    expect(shown.actors).toEqual(["a_1"]);
    expect(shown.model).toEqual({ id: "klein", family: "flux" });
    const job = { job_id: "start_0000000000000009" } as never;
    expect(generatedResult(picture, job).job_id).toBe("start_0000000000000009");
  });
});
