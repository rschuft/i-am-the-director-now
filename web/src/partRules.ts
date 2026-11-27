// Parts of a direction and segment lengths (pure; post-S13 D6).
//
// With "Split directions into parts" on, the director splits a direction into its beats; each beat is one part: its
// own segment, with its own length (2-10 s, predicted by the LTX duration head; 10 s when it cannot be predicted).
// The parts queue in order, render one after the other and play in order. These helpers turn the session records
// into what the page shows: the current direction's parts strip, a part label, a length text.

import type { LengthView, RevisionView, SplitSetting, StateSnapshot } from "./api";

export type PartState = "waiting" | "directing" | "rendering" | "published" | "playing" | "superseded" | "removed" | "failed";

export interface PartItem {
  revision: number;
  index: number; // 1-based
  count: number;
  beat: string; // the part's requested action (the beat)
  state: PartState;
  length: string | null; // "6.0 s", "10 s (fallback)" or null before its render
  title: string; // the tooltip: the direction's own words and why a length fell back
}

export interface PartsView {
  direction: number; // the direction's first revision
  text: string; // the user's words of the whole direction
  parts: PartItem[];
}

const OPEN: Record<string, PartState> = {
  received: "waiting",
  queued: "waiting",
  directing: "directing",
  directed: "directing",
  rendering: "rendering",
  packaged: "rendering",
  validated: "rendering",
  published: "published",
  superseded: "superseded",
  removed: "removed", // post-S13 W2: the user removed it from the queue
  failed: "failed",
};

/** "6.0 s" for a chosen length; "10 s (fallback)" when the head could not predict one; null before the render. */
export function lengthText(length: LengthView | null | undefined): string | null {
  if (!length || typeof length.seconds !== "number") return null;
  const seconds = length.seconds % 1 === 0 ? `${length.seconds} s` : `${length.seconds.toFixed(1)} s`;
  return length.source === "fallback" ? `${seconds} (default length)` : seconds; // W6: plain words
}

/** "part 2 of 3" for a record that is a part of a split direction, else null. */
export function partLabel(record: RevisionView): string | null {
  const part = record.part;
  if (!part || !(part.count > 1)) return null;
  return `part ${part.index} of ${part.count}`;
}

/** The latest split direction of the current scene with its parts in order (null: none was split into parts). */
export function partsOf(snapshot: StateSnapshot | null, playingRevision: number | null = null): PartsView | null {
  if (!snapshot) return null;
  const records = snapshot.revisions.filter((r) => r.epoch === snapshot.epoch && r.part && r.part.count > 1);
  if (records.length === 0) return null;
  const direction = Math.max(...records.map((r) => r.part!.direction));
  const mine = records.filter((r) => r.part!.direction === direction).sort((a, b) => a.part!.index - b.part!.index);
  const first = mine.find((r) => r.part!.index === 1) ?? mine[0];
  const text = first.part!.text ?? first.instruction ?? "";
  const parts = mine.map<PartItem>((r) => {
    const length = lengthText(r.length);
    let state = OPEN[r.status] ?? "waiting";
    if (state === "published" && playingRevision !== null && r.revision === playingRevision) state = "playing";
    const why = r.length?.source === "fallback" && r.length.reason ? ` Length: 10 s fallback (${r.length.reason}).` : "";
    const predicted =
      r.length?.source === "duration-head" && typeof r.length.predicted_s === "number"
        ? ` Predicted ${r.length.predicted_s.toFixed(1)} s.`
        : "";
    return {
      revision: r.revision,
      index: r.part!.index,
      count: r.part!.count,
      beat: r.instruction ?? "",
      state,
      length,
      title: `Part ${r.part!.index} of ${r.part!.count} of “${text}”.${predicted}${why}`,
    };
  });
  return { direction, text, parts };
}

/** Whether the strip still has something to show (a part waits, renders or plays). */
export function partsActive(view: PartsView | null): boolean {
  return !!view && view.parts.some((p) => p.state !== "superseded" && p.state !== "removed" && p.state !== "failed");
}

/** The Settings note under the split switch. */
export function splitNote(split: SplitSetting | null | undefined): string {
  if (!split) return "";
  const lengths = split.lengths;
  const range = lengths ? `${lengths.min_s}–${lengths.max_s} s` : "2–10 s";
  return split.enabled
    ? `On: the director splits a direction into up to ${split.max_parts} parts (one per action, e.g. “stands, walks to the ` +
        `window, then waves”); each part is its own segment of ${range}, queued and played in order. A new direction ` +
        `waits behind the parts.`
    : `Off: every direction is one segment of ${range}. Its length still follows the action.`;
}
