import { afterEach, describe, expect, it, vi } from "vitest";
import { postKeyframeEdit, putKeyframePrepare, type SceneToBe } from "./apiKeyframes";
import { makePicture } from "./apiStoryboard";

// #28: a picture for the next new scene (its opening's edit, its storyboard's picture, their early load) is sent with
// the actors chosen in the seed panel; none chosen sends the request of before.

const ADA = "actor_0000000000000001";
const BO = "actor_0000000000000002";

/** Stubs fetch; the requests sent so far, when called. */
function recorder(): () => { url: string; init: RequestInit }[] {
  const fetch = vi.fn(async (_input: RequestInfo | URL, _init?: RequestInit) =>
    new Response("{}", { status: 200, headers: { "Content-Type": "application/json" } }),
  );
  vi.stubGlobal("fetch", fetch);
  return () => fetch.mock.calls.map((c) => ({ url: String(c[0]), init: c[1] ?? {} }));
}

const opening = (cast?: string[]): SceneToBe => ({ file: null, frame: null, startImage: "start_0123456789abcdef", ...(cast ? { cast } : {}) });

afterEach(() => vi.unstubAllGlobals());

describe("the seed panel's cast with a picture for the next new scene", () => {
  it("goes with an opening's edit as a JSON list, and not at all when none is chosen", async () => {
    const calls = recorder();
    await postKeyframeEdit("start", "she stands up", null, opening([ADA, BO]));
    await postKeyframeEdit("start", "she stands up", null, opening([]));
    await postKeyframeEdit("start", "she stands up", null, opening());
    await postKeyframeEdit("last", "she waves", null, null);
    const forms = calls().map((c) => c.init.body as FormData);
    expect(forms[0].get("cast")).toBe(JSON.stringify([ADA, BO]));
    expect(forms[0].get("opening")).toBe("true");
    expect(forms.slice(1).map((f) => f.has("cast"))).toEqual([false, false, false]);
  });

  it("goes with the next new scene's storyboard picture only", async () => {
    const calls = recorder();
    await makePicture("new", "b_0123456789", false, null, null, false, [ADA]);
    await makePicture("new", "b_0123456789", false, null, null, false, []);
    await makePicture("scene", "b_0123456789", false, null, null, false, [ADA]);
    const bodies = calls().map((c) => JSON.parse(String(c.init.body)));
    expect(bodies[0]).toEqual({ scope: "new", direct: false, cast: [ADA] });
    expect(bodies[1]).toEqual({ scope: "new", direct: false });
    expect(bodies[2]).toEqual({ scope: "scene", direct: false });
  });

  it("goes with the early load of an opening's edit, an empty list too (the edit then takes none)", async () => {
    const calls = recorder();
    await putKeyframePrepare(true, [ADA]);
    await putKeyframePrepare(true, []);
    await putKeyframePrepare(true);
    await putKeyframePrepare(false, [ADA]);
    expect(calls().map((c) => JSON.parse(String(c.init.body)))).toEqual([
      { opening: true, cast: [ADA] },
      { opening: true, cast: [] },
      { opening: true },
      { opening: false },
    ]);
  });
});
