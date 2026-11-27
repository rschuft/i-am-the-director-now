import { afterEach, describe, expect, it } from "vitest";
import * as cast from "./castRules";
import { applyPageRules, loadPageRules, parsedPageRules, type PageRules } from "./pageRules";
import { PERSON_KEY_CASES } from "./personKeyCases";
import * as refs from "./referenceRules";

// What GET /api/page-rules serves today (server/page_rules.py); tests/unit/test_page_rules.py checks that the page's
// defaults are these values.
const SERVED: PageRules = {
  references: { max_references: 5, max_subjects: 4, label_chars: 40 },
  cast: {
    trigger_pattern: "^[a-z][a-z0-9]{3,23}$",
    buckets: { landscape: { width: 768, height: 448 }, portrait: { width: 448, height: 768 } },
    min_box_side: 64,
    upscale_side: 448,
  },
};

afterEach(() => {
  applyPageRules(SERVED); // the defaults again for the next test
});

describe("the page's rules come from the server", () => {
  it("starts with the server's values as its defaults", () => {
    expect([refs.MAX_REFERENCES, refs.MAX_SUBJECTS, refs.MAX_LABEL_CHARS]).toEqual([5, 4, 40]);
    expect(cast.TRIGGER_RE.source).toBe(SERVED.cast.trigger_pattern);
    expect(cast.BUCKETS).toEqual(SERVED.cast.buckets);
    expect([cast.MIN_BOX_SIDE, cast.UPSCALE_SIDE]).toEqual([64, 448]);
  });

  it("takes a well-formed answer, and every rule then follows it", () => {
    const other: PageRules = {
      references: { max_references: 3, max_subjects: 2, label_chars: 12 },
      cast: { ...SERVED.cast, trigger_pattern: "^[a-z]{2,3}$", buckets: { landscape: { width: 640, height: 384 }, portrait: { width: 384, height: 640 } } },
    };
    expect(applyPageRules(other)).toBe(true);
    expect(refs.setProblem([{ label: "", role: "subject" }, { label: "", role: "subject" }, { label: "", role: "subject" }]))
      .toBe("At most 2 people (photos with the same name are one person).");
    expect(refs.labelProblem("A name of thirteen", "subject", [])).toBe("A name is at most 12 characters.");
    expect(cast.triggerProblem("abc", [])).toBeNull();
    expect(cast.aspectOf("landscape")).toBeCloseTo(640 / 384);
  });

  it("keeps its defaults for a malformed answer or when the server cannot be asked", async () => {
    expect(parsedPageRules(null)).toBeNull();
    expect(parsedPageRules({ references: SERVED.references })).toBeNull();
    expect(parsedPageRules({ ...SERVED, references: { ...SERVED.references, max_subjects: 0 } })).toBeNull();
    expect(parsedPageRules({ ...SERVED, cast: { ...SERVED.cast, trigger_pattern: "([" } })).toBeNull();
    expect(applyPageRules({ ...SERVED, cast: { ...SERVED.cast, buckets: { landscape: { width: 768 } } } })).toBe(false);
    expect(await loadPageRules(() => Promise.reject(new Error("offline")))).toBe(false);
    expect(refs.MAX_REFERENCES).toBe(5);
    expect(await loadPageRules(() => Promise.resolve(SERVED))).toBe(true);
  });
});

describe("the same name is the same person, as the server counts it", () => {
  it("gives every name of the shared table the server's person key", () => {
    for (const [name, key] of PERSON_KEY_CASES) expect([name, refs.personKey(name)]).toEqual([name, key]);
  });

  it("counts photos whose names fold alike as one person", () => {
    const items = ["Strauß", "STRAUSS", "Anna", " anna ", ""].map((label) => ({ label, role: "subject" as const }));
    expect(refs.persons(items)).toBe(3);
  });
});
