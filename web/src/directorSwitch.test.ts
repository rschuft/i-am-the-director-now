import { afterEach, describe, expect, it, vi } from "vitest";
import { DIRECTOR_KEY, directorNote, parsedDirectorRules, resolveDirector, storedChoice, type DirectorRules } from "./directorSwitch";

// W59 (ADR 0030): the user's choice always wins; without one the server's default applies; before the server answered
// the switch is not known. What the server serves: server/page_rules.py (tests/unit/test_page_rules.py).
const LARGE: DirectorRules = { default_on: true, off_note: null, on_note: null };
const SMALL: DirectorRules = { default_on: false, off_note: "Off because this PC is small.", on_note: "It takes memory." };

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

/** A fresh page whose storage holds ``stored`` (null: nothing; "blocked": every access throws). */
async function page(stored: string | null | "blocked") {
  const kept = new Map<string, string>(stored === null || stored === "blocked" ? [] : [[DIRECTOR_KEY, stored]]);
  const refuse = () => {
    throw new Error("site data is blocked");
  };
  const localStorage =
    stored === "blocked"
      ? { getItem: refuse, setItem: refuse }
      : { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => void kept.set(k, v) };
  vi.stubGlobal("window", { localStorage });
  vi.resetModules();
  return { kept, switches: await import("./directorSwitch") };
}

describe("the director switch", () => {
  it("takes every stored value over each default, and the default only without a choice", () => {
    for (const rules of [LARGE, SMALL]) {
      expect(resolveDirector(storedChoice("on"), rules)).toBe(true);
      expect(resolveDirector(storedChoice("off"), rules)).toBe(false);
      for (const none of [null, "", "ON", "true"]) {
        expect(resolveDirector(storedChoice(none), rules)).toBe(rules.default_on);
      }
    }
  });

  it("is not known before the server answered, unless the user chose", () => {
    expect(resolveDirector(null, null)).toBeNull();
    expect(resolveDirector(true, null)).toBe(true);
    expect(resolveDirector(false, null)).toBe(false);
  });

  it("explains itself on a small PC only: off by default, or on; never the user's own off", () => {
    expect(directorNote(null, SMALL)).toBe(SMALL.off_note);
    expect(directorNote(true, SMALL)).toBe(SMALL.on_note);
    expect(directorNote(false, SMALL)).toBeNull();
    for (const choice of [null, true, false]) {
      expect(directorNote(choice, LARGE)).toBeNull();
      expect(directorNote(choice, null)).toBeNull();
    }
  });

  it("reads an answer without a well-formed director as the usual default, on", () => {
    expect(parsedDirectorRules({ director: SMALL })).toEqual(SMALL);
    for (const body of [null, {}, { director: null }, { director: { default_on: "no" } }]) {
      expect(parsedDirectorRules(body)).toEqual(LARGE);
    }
    expect(parsedDirectorRules({ director: { default_on: false, off_note: 3 } }).off_note).toBeNull();
  });
});

describe("the page's one director state", () => {
  it("never stores the default, stores a click, and keeps the click over the default", async () => {
    const { kept, switches } = await page(null);
    expect(switches.directorNow()).toBeNull();
    switches.applyDirectorRules({ director: SMALL });
    expect(switches.directorNow()).toBe(false);
    expect([...kept]).toEqual([]);
    switches.chooseDirector(true);
    expect(switches.directorNow()).toBe(true);
    expect([...kept]).toEqual([[DIRECTOR_KEY, "on"]]);
    switches.applyDirectorRules({ director: SMALL });
    expect(switches.directorNow()).toBe(true);
    switches.chooseDirector(false);
    expect([...kept]).toEqual([[DIRECTOR_KEY, "off"]]);
  });

  it("knows a stored choice before the server answers, and the answer does not change it", async () => {
    for (const [stored, on, rules] of [["on", true, SMALL], ["off", false, LARGE]] as const) {
      const { switches } = await page(stored);
      expect(switches.directorNow()).toBe(on);
      switches.applyDirectorRules({ director: rules });
      expect(switches.directorNow()).toBe(on);
    }
  });

  it("uses the server's default and keeps a click for this page when storage is blocked", async () => {
    const { switches } = await page("blocked");
    expect(switches.directorNow()).toBeNull();
    switches.applyDirectorRules({ director: SMALL });
    expect(switches.directorNow()).toBe(false);
    switches.chooseDirector(true);
    expect(switches.directorNow()).toBe(true);
  });

  it("stays unknown when the rules cannot be read, and takes them from the next answer", async () => {
    const { switches } = await page(null);
    const rules = await import("./pageRules");
    expect(await rules.loadPageRules(() => Promise.reject(new Error("offline")))).toBe(false);
    expect(switches.directorNow()).toBeNull();
    expect(await rules.loadPageRules(() => Promise.resolve({ director: SMALL }))).toBe(false); // the other rules are missing
    expect(switches.directorNow()).toBe(false);
  });
});
