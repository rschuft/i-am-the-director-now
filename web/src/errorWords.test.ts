import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, call, NO_ANSWER, NOT_ACCEPTED, NOT_DONE } from "./apiCore";
import { errorText, failed, PAGE_FAILED, PageError, plainError, TRY_AGAIN } from "./errorWords";

const CUT = [null, undefined, "", " ", "\n\n", ".", "…", "...", " : ", "RuntimeError:", "RuntimeError: ", "WorkerJobError: INTERNAL:", "OSError: \n"];

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("an error's words", () => {
  it.each(CUT)("are never an empty sentence or only punctuation: %j", (text) => {
    expect(plainError(text)).toBeNull();
    expect(failed("The end picture failed", text, TRY_AGAIN)).toBe(`The end picture failed. ${TRY_AGAIN}`);
    expect(failed("The video failed", text, "")).toBe("The video failed.");
  });

  it("are one sentence, the first line's", () => {
    expect(plainError("the disk is full")).toBe("The disk is full.");
    expect(plainError("\n The disk is full!\nand more")).toBe("The disk is full!");
    expect(plainError("x".repeat(300))).toHaveLength(200);
  });

  it("come after what failed, with one full stop", () => {
    expect(failed("The export failed", "the disk is full", TRY_AGAIN)).toBe("The export failed: the disk is full.");
    expect(failed("The export failed", "The disk is full. Free some space.", TRY_AGAIN)).toBe(
      "The export failed: The disk is full. Free some space.",
    );
  });
});

describe("an error caught in the page", () => {
  function answers(status: number, body: string): void {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status })));
    vi.spyOn(console, "error").mockImplementation(() => undefined);
  }
  const caught = () => call("/api/x").then(() => "no error", errorText);

  it("says the app's own words", async () => {
    answers(409, JSON.stringify({ detail: "a segment is being made; start this when it is published" }));
    expect(await caught()).toBe("a segment is being made; start this when it is published");
  });

  it("never shows a status code, a validation message or the server's own error page", async () => {
    answers(500, "Internal Server Error");
    expect(await caught()).toBe(NOT_DONE);
    answers(422, JSON.stringify({ detail: [{ msg: "Input should be a valid integer", loc: ["body", "frame"] }] }));
    expect(await caught()).toBe(NOT_ACCEPTED);
    answers(409, JSON.stringify({ detail: "." }));
    expect(await caught()).toBe(PAGE_FAILED);
  });

  it("says that the app did not answer, not what the browser calls it", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    expect(await caught()).toBe(NO_ANSWER);
    await expect(call("/api/x")).rejects.toMatchObject({ status: 0 });
  });

  it("shows the page's own words, and never a defect's message (the console has it)", () => {
    const log = vi.spyOn(console, "error").mockImplementation(() => undefined);
    expect(errorText(new PageError("That picture cannot be used."))).toBe("That picture cannot be used.");
    expect(errorText(new ApiError(409, "the app is stopping"))).toBe("the app is stopping");
    expect(log).not.toHaveBeenCalled();
    const defect = new TypeError("Cannot read properties of undefined (reading 'beats')");
    expect(errorText(defect)).toBe(PAGE_FAILED);
    expect(errorText("boom")).toBe(PAGE_FAILED);
    expect(log.mock.calls).toEqual([[defect], ["boom"]]);
  });
});
