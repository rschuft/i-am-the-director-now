// The rules the page checks before it sends (reference limits, the Cast's trigger pattern and crop buckets) come
// from the server that enforces them: GET /api/page-rules (server/page_rules.py). referenceRules.ts and castRules.ts
// start with the same values as safe defaults; a well-formed answer replaces them, anything else leaves them. The
// director switch's default (W59) has no value of its own in the page: directorSwitch.ts takes it from any answer.

import { applyCastRules, type CastRules } from "./castRules";
import { applyDirectorRules } from "./directorSwitch";
import { applyReferenceRules } from "./referenceRules";

export interface PageRules {
  references: { max_references: number; max_subjects: number; label_chars: number };
  cast: CastRules;
}

const count = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v) && v > 0;
const size = (v: unknown): boolean => {
  const s = v as { width?: unknown; height?: unknown } | null;
  return !!s && count(s.width) && count(s.height);
};

function pattern(v: unknown): boolean {
  if (typeof v !== "string") return false;
  try {
    new RegExp(v);
    return true;
  } catch {
    return false;
  }
}

/** ``body`` when it is a whole, well-formed rules answer, else null. */
export function parsedPageRules(body: unknown): PageRules | null {
  const b = body as { references?: Record<string, unknown>; cast?: Record<string, unknown> } | null;
  const r = b?.references;
  const c = b?.cast;
  if (!r || !c || !count(r.max_references) || !count(r.max_subjects) || !count(r.label_chars)) return null;
  const buckets = c.buckets as Record<string, unknown> | undefined;
  if (!pattern(c.trigger_pattern) || !buckets || !size(buckets.landscape) || !size(buckets.portrait)) return null;
  if (!count(c.min_box_side) || !count(c.upscale_side)) return null;
  return body as PageRules;
}

/** Takes the server's rules when ``body`` is a well-formed answer; returns whether it was. */
export function applyPageRules(body: unknown): boolean {
  const rules = parsedPageRules(body);
  if (!rules) return false;
  applyReferenceRules(rules.references);
  applyCastRules(rules.cast);
  return true;
}

/** Asks the server for its rules and takes them; the defaults stay when it cannot be asked (the director switch then
 * stays unknown, and App asks again). */
export async function loadPageRules(fetcher: () => Promise<unknown>): Promise<boolean> {
  try {
    const body = await fetcher();
    applyDirectorRules(body);
    return applyPageRules(body);
  } catch {
    return false;
  }
}
