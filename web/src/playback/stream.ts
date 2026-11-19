// The gapless scene stream (post-S13 E): one Media Source Extensions timeline for the whole session.
//
// Each segment's fragmented MP4 is appended right behind the one before it, so the element crosses a
// join without any element switch or play() call: video frames and audio samples simply continue
// (the join between two segments is one buffer boundary, not a player event). What follows the
// segment on screen is decided by the machine (``setNext``); it is committed to the buffer only
// shortly before the current segment ends (LOOKAHEAD_S) and may still be replaced by a later
// decision until that point (a segment published while the current one is playing).
//
// Times are timeline seconds: a segment placed at ``start`` shows its frame n at ``start + n / fps``.

import { logPlayback } from "./log";
import type { PlaybackSegment } from "./machine";

/** How long before the current segment's end the next one is appended to the buffer. */
export const LOOKAHEAD_S = 6;
/** The next segment can still be replaced while it starts at least this far ahead. */
export const REPLAN_MARGIN_S = 0.5;
/** Played media kept behind the playhead (older buffer ranges are removed). */
export const KEEP_BEHIND_S = 10;
/** Upper bound of the segment buffers kept in memory for repeats. */
export const CACHE_SEGMENTS = 16;
const MIME = 'video/mp4; codecs="avc1.640028, mp4a.40.2"';
const END_EPSILON_S = 0.002;

export interface TimelineEntry {
  segment: PlaybackSegment;
  start: number;
  end: number;
  started: boolean;
}

export interface StreamHooks {
  /** The first frame of this segment is on screen. */
  onStarted: (bundleId: string) => void;
  /** The segment could not be fetched or appended. */
  onFailed: (bundleId: string) => void;
  /** Every presented frame (timeline time), with the segment it belongs to. */
  onFrame: (entry: TimelineEntry | null, mediaTime: number, now: number, presented: number, expected: number) => void;
}

export class SceneStream {
  readonly source = new MediaSource();
  readonly objectUrl: string;
  private buffer: SourceBuffer | null = null;
  private entries: TimelineEntry[] = [];
  private desired: PlaybackSegment | null = null;
  private busy = false;
  private cache = new Map<string, ArrayBuffer>();
  private closed = false;
  private frameHandle = 0;

  constructor(
    private readonly video: HTMLVideoElement,
    private readonly hooks: StreamHooks,
  ) {
    this.objectUrl = URL.createObjectURL(this.source);
    this.source.addEventListener("sourceopen", this.onSourceOpen);
    video.src = this.objectUrl;
    this.frameHandle = video.requestVideoFrameCallback(this.onFrame);
    video.addEventListener("timeupdate", this.pump);
  }

  private onSourceOpen = (): void => {
    if (this.closed || this.buffer) return;
    this.source.duration = 24 * 3600; // an open-ended timeline; ranges are appended and removed as it plays
    this.buffer = this.source.addSourceBuffer(MIME);
    this.buffer.mode = "segments";
    this.pump();
  };

  /** What the machine wants after the segment on screen (the first segment, before anything plays). */
  setNext(segment: PlaybackSegment | null): void {
    this.desired = segment;
    this.pump();
  }

  /** The timeline entry on screen at ``mediaTime`` (the latest one that has begun). */
  entryAt(mediaTime: number): TimelineEntry | null {
    for (let i = this.entries.length - 1; i >= 0; i -= 1) {
      if (mediaTime + END_EPSILON_S >= this.entries[i].start) return this.entries[i];
    }
    return null;
  }

  destroy(): void {
    this.closed = true;
    this.video.cancelVideoFrameCallback(this.frameHandle);
    this.video.removeEventListener("timeupdate", this.pump);
    this.source.removeEventListener("sourceopen", this.onSourceOpen);
    this.video.removeAttribute("src");
    this.video.load();
    URL.revokeObjectURL(this.objectUrl);
  }

  private onFrame = (now: number, meta: VideoFrameCallbackMetadata): void => {
    if (this.closed) return;
    const entry = this.entryAt(meta.mediaTime);
    if (entry) this.markStarted(entry);
    this.hooks.onFrame(entry, meta.mediaTime, now, meta.presentedFrames, meta.expectedDisplayTime);
    this.frameHandle = this.video.requestVideoFrameCallback(this.onFrame);
    this.pump();
  };

  private markStarted(entry: TimelineEntry): void {
    if (entry.started) return;
    entry.started = true;
    logPlayback({ kind: "segment", bundleId: entry.segment.bundleId, position: entry.start });
    this.hooks.onStarted(entry.segment.bundleId);
  }

  private pump = (): void => {
    if (this.closed || this.busy || !this.buffer || this.buffer.updating) return;
    const t = this.video.currentTime;
    // A hidden page presents no frames (no frame callback); the clock alone still moves the scene on.
    const playing = this.entryAt(t);
    if (playing && t > 0) this.markStarted(playing);
    const last = this.entries[this.entries.length - 1];
    if (!last) {
      if (this.desired) void this.place(this.desired, 0);
      return;
    }
    if (!last.started) {
      // Not on screen yet: a later decision may still replace it, while there is time to do so.
      if (this.desired && this.desired.bundleId !== last.segment.bundleId && last.start - t > REPLAN_MARGIN_S) {
        void this.replan(last, this.desired);
      }
      return;
    }
    if (this.desired && last.end - t <= LOOKAHEAD_S) void this.place(this.desired, last.end);
  };

  private async place(segment: PlaybackSegment, start: number): Promise<void> {
    this.busy = true;
    try {
      const data = await this.fetchSegment(segment);
      if (this.closed) return;
      const entry = { segment, start, end: start + segment.duration, started: false };
      await this.append(data, entry);
      this.entries.push(entry);
      logPlayback({ kind: "appended", bundleId: segment.bundleId, position: start, duration: segment.duration });
      await this.trim();
    } catch (err) {
      logPlayback({ kind: "error", bundleId: segment.bundleId, url: segment.url, detail: String(err) });
      if (!this.closed) this.hooks.onFailed(segment.bundleId);
    } finally {
      this.busy = false;
    }
    this.pump();
  }

  private async replan(planned: TimelineEntry, segment: PlaybackSegment): Promise<void> {
    this.busy = true;
    try {
      this.entries = this.entries.filter((e) => e !== planned);
      await this.removeRange(planned.start, planned.end + 1);
      logPlayback({ kind: "replanned", bundleId: segment.bundleId, position: planned.start });
    } catch (err) {
      logPlayback({ kind: "error", bundleId: segment.bundleId, url: segment.url, detail: String(err) });
    } finally {
      this.busy = false;
    }
    if (!this.closed) void this.place(segment, planned.start);
  }

  private async fetchSegment(segment: PlaybackSegment): Promise<ArrayBuffer> {
    const cached = this.cache.get(segment.bundleId);
    if (cached) return cached;
    const response = await fetch(segment.url, { credentials: "same-origin" });
    if (!response.ok) throw new Error(`segment ${segment.bundleId}: HTTP ${response.status}`);
    const data = await response.arrayBuffer();
    this.cache.set(segment.bundleId, data);
    while (this.cache.size > CACHE_SEGMENTS) {
      const oldest = this.cache.keys().next().value as string;
      this.cache.delete(oldest);
    }
    return data;
  }

  private settle(): Promise<void> {
    const buffer = this.buffer;
    if (!buffer || !buffer.updating) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const done = () => {
        buffer.removeEventListener("updateend", done);
        buffer.removeEventListener("error", failed);
        resolve();
      };
      const failed = () => {
        buffer.removeEventListener("updateend", done);
        buffer.removeEventListener("error", failed);
        reject(new Error("the media buffer reported an error"));
      };
      buffer.addEventListener("updateend", done);
      buffer.addEventListener("error", failed);
    });
  }

  private async append(data: ArrayBuffer, entry: TimelineEntry): Promise<void> {
    const buffer = this.buffer;
    if (!buffer) throw new Error("the media buffer is not open");
    await this.settle();
    buffer.timestampOffset = entry.start;
    buffer.appendWindowEnd = entry.end;
    buffer.appendWindowStart = entry.start;
    try {
      buffer.appendBuffer(data);
    } catch (err) {
      if (err instanceof DOMException && err.name === "QuotaExceededError") {
        await this.removeRange(0, Math.max(0, this.video.currentTime - 2));
        buffer.appendBuffer(data);
      } else {
        throw err;
      }
    }
    await this.settle();
  }

  private async removeRange(start: number, end: number): Promise<void> {
    const buffer = this.buffer;
    if (!buffer || end <= start) return;
    await this.settle();
    buffer.remove(start, end);
    await this.settle();
  }

  private async trim(): Promise<void> {
    const before = this.video.currentTime - KEEP_BEHIND_S;
    if (before > 1) await this.removeRange(0, before);
    this.entries = this.entries.filter((e) => e.end > before);
  }
}
