// Parts of a direction and segment lengths (pure).
//
// With "Split directions into parts" on, the director splits a direction into its beats; each beat is one part: its
// own segment, with its own length (2 s up to the longest segment, predicted by the LTX duration head; the longest
// when it cannot be predicted or predicting is off; W38: the longest is a setting, 20 s by default, 10 s before).
// The parts queue in order, render one after the other and play in order. These helpers turn the session records
// into what the page shows: the current direction's parts strip, a part label, a length text.

import type { LengthView, RevisionView, SegmentLengthSetting, SplitSetting, StateSnapshot } from "./api";

export type PartState = "waiting" | "directing" | "rendering" | "published" | "playing" | "superseded" | "removed" | "failed";

export interface PartItem {
  revision: number;
  index: number; // 1-based
  count: number;
  beat: string; // the part's requested action (the beat)
  state: PartState;
  length: string | null; // "6.0 s", "20 s (default length)", "20 s (longest)" or null before its render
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
  removed: "removed", // the user removed it from the queue
  failed: "failed",
};

function secondsText(seconds: number): string {
  return seconds % 1 === 0 ? `${seconds} s` : `${seconds.toFixed(1)} s`;
}

/** "6.0 s" for a chosen length; "10 s (default length)" when the head could not predict one; "20 s (longest)" when
 * predicting was off (W38); null before the render. */
export function lengthText(length: LengthView | null | undefined): string | null {
  if (!length || typeof length.seconds !== "number") return null;
  const seconds = secondsText(length.seconds);
  if (length.source === "fallback") return `${seconds} (default length)`; // W6: plain words
  if (length.source === "longest") return `${seconds} (longest)`;
  return seconds;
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
    const why =
      (r.length?.source === "fallback" || r.length?.source === "longest") && r.length.reason
        ? ` Length: ${secondsText(r.length.seconds)} ${r.length.source === "fallback" ? "fallback" : "longest"} (${r.length.reason}).`
        : "";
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
  const fixed = lengths?.predicted === false; // W38: predicting is off, every segment is the longest
  const range = lengths ? (fixed ? `${lengths.max_s} s` : `${lengths.min_s}–${lengths.max_s} s`) : "2–10 s";
  return split.enabled
    ? `On: the director splits a direction with several actions (“stands, walks to the window, then waves”) into ` +
        `up to ${split.max_parts} segments of ${range}, played in order.`
    : fixed
      ? `Off: every direction is one segment of ${range}.`
      : `Off: every direction is one segment of ${range}, as long as its action.`;
}

/** W38: the Settings note under the segment length settings, in plain words. */
export function segmentLengthNote(setting: SegmentLengthSetting | null | undefined): string {
  if (!setting) return "";
  const cont = setting.continuation_max_s;
  // W38c: a segment that continues the one before is at most 19 s (the model's 20 s range includes the 1 s it carries).
  const capped = typeof cont === "number" && setting.longest_s > cont;
  const longest = `${setting.longest_s} s`;
  const min = `${setting.min_s ?? 2} s`;
  return setting.predict
    ? `On: each new segment is as long as its action, from ${min} up to ${longest}` +
        (capped ? ` (a continuing segment up to ${cont} s)` : "") +
        `; when its length can't be predicted it is the longest.`
    : `Off: every new segment is ${longest}${capped ? ` (a continuing segment ${cont} s)` : ""}.`;
}
