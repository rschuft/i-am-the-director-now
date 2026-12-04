import { describe, expect, it } from "vitest";
import type { GpuRecovery, QueueView, RevisionView, StateSnapshot } from "./api";
import { canRetry, elapsedText, interruptedNote, previewError, recoveryStatus, revisionError } from "./crashRules";
import { TRY_AGAIN } from "./errorWords";
import { initialModel, type Model, statusFor } from "./model";
import { progressFor } from "./progress";
import { failedOpening } from "./screenRules";
import { beatLine } from "./storyboardRules";
import type { BeatView, StoryboardView } from "./apiStoryboard";

function rec(n: number, status: string, patch: Partial<RevisionView> = {}): RevisionView {
  return {
    revision: n, epoch: 1, kind: "continuation", status, instruction: `direction ${n}`, resolved_prompt: null,
    direction_mode: null, director_failure: null, error: null, media: null, ...patch,
  };
}

function queue(patch: Partial<QueueView> = {}): QueueView {
  return { max: 8, count: 0, full: false, waiting: [], held: null, cleared: null, ...patch };
}

function snap(revisions: RevisionView[], patch: Partial<StateSnapshot> = {}): StateSnapshot {
  return {
    stream: "s", seq: 1, epoch: 1, mode: "literal_anchor", epoch_status: "ready", preview: null, segments: [],
    current: null, rendering: { active: null, pending_revision: null, director_busy: false }, revisions,
    preferences: { width: 768, height: 448, fps: 24 }, profiles: [], last_error: null, queue: queue(), ...patch,
  } as StateSnapshot;
}

function recovery(patch: Partial<GpuRecovery>): GpuRecovery {
  return { phase: "restarting", at: 1000, ready_at: null, revision: 17, rerun: 19, ...patch };
}

describe("crash wording", () => {
  it("shows what the app says of an error, never the error itself", () => {
    const error = "WorkerCrashed: GPU worker failed during e0006-r000017-action (worker exited, exit 15 (0x0000000F))";
    const said = rec(5, "failed", { error, error_text: "The video worker stopped unexpectedly." });
    expect([revisionError(said, true), revisionError(said, false)]).toEqual(Array(2).fill("The video worker stopped unexpectedly."));
    for (const error_text of [null, undefined, "", "."]) {
      const technical = rec(5, "failed", { error: "KeyError: 'frames'", error_text });
      expect(revisionError(technical, true)).toBe(`It could not be made. ${TRY_AGAIN}`);
      expect(revisionError(technical, false)).toBe("It could not be made."); // nothing can be tried again there
      expect(revisionError({ ...technical, queue: { retried_by: 8 } }, true)).toBe("It could not be made.");
    }
  });

  it("the header follows the restart: restarting, then the re-run renders (and loads the model) as usual", () => {
    expect(recoveryStatus(recovery({}))).toEqual({
      label: "The video worker stopped unexpectedly. Restarting it…",
      tone: "busy",
      detail: "Your direction will run again.",
    });
    expect(recoveryStatus(recovery({ phase: "ready", ready_at: 1010 }))).toBeNull(); // the re-run's render shows its own progress
    expect(recoveryStatus(recovery({ phase: "failed" }))?.tone).toBe("error");
    expect(recoveryStatus(null)).toBeNull();
    expect(elapsedText(1_000, 24_900)).toBe("23 s");
  });

  it("names a cut-off direction and the re-run that replaced it", () => {
    expect(interruptedNote(rec(5, "failed", { queue: { interrupted: "crash", rerun_by: 7 } }))).toBe(
      "The video worker stopped unexpectedly while this was being made; it ran again as #7.",
    );
    expect(interruptedNote(rec(5, "failed", { queue: { interrupted: "restart" } }))).toBe(
      "The app stopped while this was being made; it will run again.",
    );
    expect(interruptedNote(rec(5, "failed"))).toBeNull();
  });

  it("says once what became of a cut-off direction that did not run again (#42)", () => {
    // Stop (or a new scene, a delete) took back the re-run that waited: it will not run again.
    expect(interruptedNote(rec(5, "failed", { queue: { interrupted: "restart", cleared: "stop" } }))).toBe(
      "The app stopped while this was being made; it was cleared from the queue (Stop) and not made again.",
    );
    expect(interruptedNote(rec(5, "failed", { queue: { interrupted: "restart", cleared: "new_scene" } }))).toBe(
      "The app stopped while this was being made; it was cleared from the queue (a new scene started) and not made again.",
    );
    // Retried before it ran again by itself: the queue's note names the retry, this one only the cut.
    expect(interruptedNote(rec(5, "failed", { queue: { interrupted: "restart", retried_by: 9 } }))).toBe(
      "The app stopped while this was being made.",
    );
  });
});

describe("a render that ran out of the card's memory", () => {
  const OOM = "WorkerJobError: OOM: CUDA out of memory. Tried to allocate 2.00 GiB";
  const CLOSE = "The GPU ran out of memory. Close other programs that use the GPU and try again.";
  const SEGMENT = `${CLOSE} A lower Longest segment, or a smaller Render size for a new scene, may also help (Settings > General).`;
  const OPENING =
    `${CLOSE} In Settings > General, a lower Longest segment may also help. So may a smaller Render size, if you ` +
    "choose the image again: Start again keeps this scene's size.";
  const redo = (mode: "latest" | "body") => ({ mode, slot: 5, position: 1 }) as unknown as RevisionView["redo"];
  const WORDS = { error: OOM, error_text: "The GPU ran out of memory.", out_of_memory: true };
  const failed = (patch: Partial<RevisionView> = {}) => rec(5, "failed", { ...WORDS, ...patch });

  it("says what may help with a segment, and the status line says it too", () => {
    expect(revisionError(failed(), true)).toBe(SEGMENT);
    expect(revisionError(failed({ redo: redo("latest") }), true)).toBe(SEGMENT);
    const model: Model = { ...initialModel, connection: "live", snapshot: snap([failed()]) };
    expect(statusFor(model)).toEqual({ label: "The last direction failed", tone: "error", detail: SEGMENT });
  });

  it("says for an opening that Start again keeps the scene's size", () => {
    const opening = failed({ kind: "seeded_opening" });
    expect(revisionError(opening, true)).toBe(OPENING);
    expect(failedOpening(snap([opening], { epoch_status: "failed" }))).toEqual({ revision: 5, reason: OPENING });
    expect(revisionError(failed({ kind: "seeded_opening", redo: redo("latest") }), true)).toBe(SEGMENT); // a redo of it
  });

  it("names neither setting for a redo of an earlier segment, whose length and size are fixed", () => {
    expect(revisionError(failed({ redo: redo("body") }), true)).toBe(CLOSE);
  });

  it("keeps the short words where nothing can be tried again: an earlier scene, a direction already retried", () => {
    expect(revisionError(failed(), false)).toBe("The GPU ran out of memory.");
    expect(revisionError(failed({ queue: { retried_by: 8 } }), true)).toBe("The GPU ran out of memory.");
  });

  it("says it on a storyboard's card and for a preview; every other error there is what the app says", () => {
    const beat = (note: string | null, opening = false, out_of_memory = false) => ({ state: "failed", note, opening, out_of_memory }) as unknown as BeatView;
    const view = { scope: "scene", beats: [], render_all: [], can_render: true, pictures_available: null, video_estimate: null } as unknown as StoryboardView;
    const card = (text: string) => text.replace(" and try again", ""); // the card's Try again makes its end picture
    // The next step after it depends on the queue and History (storyboardRules.test.ts).
    expect(beatLine(beat(WORDS.error_text, false, true), view)?.text).toContain(`The video failed. ${card(SEGMENT)} `);
    expect(beatLine(beat(WORDS.error_text, true, true), view)?.text).toContain(`The video failed. ${card(OPENING)} `);
    expect(beatLine(beat("boom"), view)?.text).toContain("The video failed: boom. ");
    expect(beatLine(beat(null), view)?.text).toBe("The video failed. Write the first beat first. Then make the video again.");
    expect(previewError({ error: WORDS.error_text, out_of_memory: true })).toBe(SEGMENT);
    expect(previewError({ error: "The preview could not be made.", out_of_memory: false })).toBe("The preview could not be made.");
    expect(previewError({ error: null })).toBeNull();
  });

  it("never shows a video hint for the image model's failures", () => {
    const picture = { state: "failed", error: "the graphics card ran out of memory while the image model was working", after: null };
    const beat = { state: "draft", text: "She waves.", picture } as unknown as BeatView;
    const view = { pictures_available: null, video_estimate: null } as unknown as StoryboardView;
    expect(beatLine(beat, view)?.text).toBe(
      "The end picture failed: the graphics card ran out of memory while the image model was working.",
    );
    const nothing = { ...beat, picture: { ...picture, error: "." } } as unknown as BeatView;
    expect(beatLine(nothing, view)?.text).toBe(`The end picture failed. ${TRY_AGAIN}`);
  });
});

describe("Retry", () => {
  it("is offered on the direction holding the queue, or on any failed direction while nothing waits", () => {
    const failed = rec(5, "failed", { error: "boom" });
    expect(canRetry(failed, snap([failed]))).toBe(true);
    const waiting = queue({ count: 1, waiting: [{ revision: 6, place: 1, instruction: "x", status: "queued", direct: false, part: null, redo: null }] });
    expect(canRetry(failed, snap([failed], { queue: waiting }))).toBe(false);
    const held = queue({ ...waiting, held: { revision: 5, instruction: "direction 5", interrupted: false } });
    expect(canRetry(failed, snap([failed], { queue: held }))).toBe(true);
    expect(canRetry(rec(4, "failed"), snap([rec(4, "failed")], { queue: held }))).toBe(false);
    expect(canRetry(rec(5, "failed", { queue: { retried_by: 8 } }), snap([]))).toBe(false);
    expect(canRetry(rec(5, "failed", { queue: { interrupted: "crash", rerun_by: 8 } }), snap([]))).toBe(false);
    expect(canRetry(rec(5, "published"), snap([]))).toBe(false);
    expect(canRetry(rec(5, "failed", { epoch: 0 }), snap([]))).toBe(false); // an earlier scene
  });
});

describe("the loading phase", () => {
  it("shows a cold model load inside the render as its own phase", () => {
    const active = { revision: 3, stage: "render", kind: "continuation", progress: { render: "action", phase: "loading", step: null, steps: null } };
    const view = progressFor(snap([rec(3, "rendering", { direct: true })], { rendering: { active, pending_revision: null, director_busy: false } }));
    expect(view).toMatchObject({ title: "Action · loading the video model…", loading: true, counted: false });
  });

  it("says the video model loads when the render has to start the worker first", () => {
    const active = { revision: 3, stage: "render", kind: "continuation", progress: { render: "action", phase: "loading_model", step: null, steps: null } };
    const view = progressFor(snap([rec(3, "rendering", { direct: true })], { rendering: { active, pending_revision: null, director_busy: false } }));
    expect(view).toMatchObject({ title: "Action · loading the video model…", loading: true, phase: "starting", counted: false });
  });

  it("shows the restart after a crash, then nothing of its own once the worker runs", () => {
    const ready = progressFor(
      snap([rec(19, "queued", { direct: true })], { gpu: { indicator: null, label: null, serving: null, outstanding: { klein: false }, last: null, recovery: recovery({ phase: "ready", ready_at: 1010 }) } }),
    );
    expect(ready).toBeNull(); // the re-run's own render reports its progress (and its loading phase)
    const restarting = progressFor(
      snap([rec(19, "queued", { direct: true })], { gpu: { indicator: "restarting", label: null, serving: null, outstanding: { klein: false }, last: null, recovery: recovery({}) } }),
    );
    expect(restarting).toMatchObject({ revision: 19, title: "Action · restarting the video worker…" });
    expect(restarting?.loading).toBeUndefined();
  });
});
