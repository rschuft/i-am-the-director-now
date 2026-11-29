import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, RESTARTED_RELOAD, RESTARTED_TRY_AGAIN, TOKEN_REFUSED, call, refreshLaunchToken } from "./apiCore";

// W43: after an app restart the open page's token cookie is the old launch's; a refused request fetches the page
// once (for the new cookie) and says in plain words to send it again.

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

const REFUSED = { detail: "missing or invalid request token; reload the app page", code: TOKEN_REFUSED };

afterEach(() => vi.unstubAllGlobals());

describe("a request refused for the launch token", () => {
  it("fetches the page once, not cached, and asks to send it again", async () => {
    const fetch = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) =>
      String(input) === "/" ? new Response("<!doctype html>", { status: 200 }) : json(403, REFUSED),
    );
    vi.stubGlobal("fetch", fetch);
    const error = await call("/api/directions", { method: "POST", body: "{}" }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(403);
    expect((error as ApiError).message).toBe(RESTARTED_TRY_AGAIN);
    expect(fetch.mock.calls.map((c) => String(c[0]))).toEqual(["/api/directions", "/"]);
    expect(fetch.mock.calls[1][1]).toEqual({ credentials: "same-origin", cache: "no-store" });
  });

  it("says to reload when the page cannot be fetched", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      if (String(input) === "/") throw new TypeError("Failed to fetch");
      return json(403, REFUSED);
    }));
    await expect(call("/api/settings/model-pick", { method: "PUT", body: "{}" })).rejects.toThrow(RESTARTED_RELOAD);
  });

  it("leaves every other refusal as it was, with no page fetch", async () => {
    const fetch = vi.fn(async () => json(403, { detail: "cross-origin request refused" }));
    vi.stubGlobal("fetch", fetch);
    await expect(call("/api/directions", { method: "POST", body: "{}" })).rejects.toThrow("cross-origin request refused");
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("shares one page fetch among calls made at the same time", async () => {
    let answer: (r: Response) => void = () => undefined;
    const fetch = vi.fn(() => new Promise<Response>((resolve) => (answer = resolve)));
    vi.stubGlobal("fetch", fetch);
    const both = Promise.all([refreshLaunchToken(), refreshLaunchToken()]);
    answer(new Response("<!doctype html>", { status: 200 }));
    expect(await both).toEqual([true, true]);
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
