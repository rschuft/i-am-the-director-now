// The widescreen player: two stacked <video> elements (S09). The ACTIVE element is on top and
// shows the machine's current segment; the STANDBY element underneath preloads the upcoming one
// (machine.ts ``standby``) and reports when it can play through. A switch only raises the
// already-buffered standby above the active element (no src change on a visible element, so no
// blank frame): it shows its first frame at once and starts playing. The machine decides when;
// this component only executes, reconciling both elements with the state after every change.
//
// The starting image is a labelled still only until the first bundle of its scene plays; after
// that the screen always shows video (an action, an idle loop, or an action's held last frame
// while its idle finishes loading).

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { flushSync } from "react-dom";
import { logFrame, logPlayback, type PlaybackLogEntry } from "./log";
import { looping, showing, standby, switchReady, type PlaybackInput, type PlaybackState } from "./machine";

const HAVE_ENOUGH_DATA = 4;
const FRAME_MS = 1000 / 24; // the nominal frame interval of the 24 fps profile
const VSYNC_MS = 1000 / 60;
/** A stall: no new frame for more than two frame intervals (plus half a 60 Hz vsync of rounding). */
export const STALL_MS = 2 * FRAME_MS + VSYNC_MS / 2;

export interface PlayerProps {
  state: PlaybackState;
  send: (input: PlaybackInput) => void;
  previewLabel: string;
  previewNote: string | null;
  empty: ReactNode;
  overlay: string | null; // e.g. "Idling while the next scene renders"
}

function srcOf(v: HTMLVideoElement): string | null {
  return v.getAttribute("src");
}

function unload(v: HTMLVideoElement): void {
  if (srcOf(v) === null) return;
  v.pause();
  v.removeAttribute("src");
  v.load(); // releases the media resource
}

/** Seconds buffered contiguously from the start. */
function bufferedFromStart(v: HTMLVideoElement): number {
  const b = v.buffered;
  return b.length > 0 && b.start(0) <= 0.05 ? b.end(0) : 0;
}

export function Player({ state, send, previewLabel, previewNote, empty, overlay }: PlayerProps) {
  const slot0 = useRef<HTMLVideoElement>(null);
  const slot1 = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const activeSlot = useRef(0);
  const stateRef = useRef(state);
  const lastCycle = useRef(state.cycle);
  const lastFrameAt = useRef([0, 0]); // performance.now() of each element's last presented frame
  const lastMediaTime = useRef([0, 0]);
  const heldSince = useRef<{ t: number; url: string } | null>(null); // the held last frame
  const lastSwitch = useRef<PlaybackLogEntry | null>(null); // gets the first frame played after it
  const armed = useRef<string | null>(null); // the active url whose last frame is on screen
  const endedUrl = useRef<string | null>(null); // the active url already reported ended
  const endingFrame = useRef<number | null>(null); // the animation frame a timed end runs in
  const [muted, setMuted] = useState(false);
  const [blocked, setBlocked] = useState(false); // autoplay with sound was refused
  const [failed, setFailed] = useState<string | null>(null);
  const what = showing(state);
  const segment = state.current;
  const next = standby(state);
  const loop = looping(state);

  const element = useCallback((slot: number) => (slot === 0 ? slot0.current : slot1.current), []);

  const play = useCallback((v: HTMLVideoElement) => {
    v.play().catch((err: unknown) => {
      const name = err instanceof DOMException ? err.name : "";
      if (name === "NotAllowedError" && !v.muted) {
        // Autoplay with sound needs a user gesture; play muted and offer the sound toggle.
        for (const el of [slot0.current, slot1.current]) if (el) el.muted = true;
        setMuted(true);
        setBlocked(true);
        v.play().catch(() => undefined);
      }
      // AbortError: the source changed before play() settled; the new source plays instead.
    });
  }, []);

  /** Tell the machine the standby element can play its segment through (once per segment). */
  const reportReady = useCallback(
    (slot: number) => {
      const v = element(slot);
      const s = stateRef.current;
      const upcoming = standby(s);
      if (!v || slot === activeSlot.current || !upcoming || srcOf(v) !== upcoming.url) return;
      if (v.readyState < HAVE_ENOUGH_DATA || s.ready === upcoming.url) return;
      flushSync(() => send({ type: "ready", url: upcoming.url }));
    },
    [element, send],
  );

  // Reconcile both elements with the machine's state (also runs synchronously inside flushSync,
  // so a switch at an element's ``ended`` happens in the same task as the event).
  useLayoutEffect(() => {
    stateRef.current = state;
    const a = element(activeSlot.current);
    const b = element(1 - activeSlot.current);
    if (!a || !b) return;
    const current = state.current;
    let active = a;
    let other = b;
    if (current === null) {
      unload(active); // nothing plays: the still (or a black stage) covers both elements
      heldSince.current = null;
    } else if (srcOf(active) !== current.url) {
      if (srcOf(other) === current.url) {
        // The switch: raise the preloaded standby (already showing its first frame) and play it.
        activeSlot.current = 1 - activeSlot.current;
        [active, other] = [other, active];
        active.dataset.active = "true";
        other.dataset.active = "false";
        const entry = logPlayback({
          kind: "switch",
          url: current.url,
          from: srcOf(other), // null: the first segment, after the still or a page load
          position: other.currentTime,
          duration: other.duration,
          readyState: active.readyState,
          buffered: bufferedFromStart(active),
        });
        if (entry && endingFrame.current !== null) {
          entry.painted = endingFrame.current; // switched inside this animation frame
        } else {
          requestAnimationFrame((t) => {
            if (entry) entry.painted = t;
          });
        }
        lastSwitch.current = entry;
        armed.current = endedUrl.current = null;
        // Stalls are gaps between frames this element presents; its first frame is already up
        // (pre-rolled), and the wait for the next one is the start latency of play(), logged on
        // the switch entry (``firstFrame``) rather than counted as a stall.
        lastFrameAt.current[activeSlot.current] = 0;
        other.pause();
        setFailed(null);
        play(active);
      } else {
        // Nothing preloaded it (the first segment, a page load, a skipped failure): load in place.
        active.src = current.url;
        armed.current = endedUrl.current = null;
        lastFrameAt.current[activeSlot.current] = 0;
        setFailed(null);
        play(active);
      }
      lastCycle.current = state.cycle;
    } else if (state.cycle !== lastCycle.current) {
      lastCycle.current = state.cycle; // a defensive restart: the idle ended without its loop flag
      lastFrameAt.current[activeSlot.current] = 0;
      armed.current = endedUrl.current = null;
      active.currentTime = 0;
      play(active);
    }
    active.dataset.active = "true";
    other.dataset.active = "false";
    active.loop = looping(state);

    // The standby element preloads the upcoming segment (also the first one, before anything plays).
    const upcoming = standby(state);
    if (upcoming === null) {
      unload(other);
    } else if (srcOf(other) !== upcoming.url) {
      other.pause();
      other.src = upcoming.url; // preload="auto": the browser buffers it while paused
    } else if (other.readyState >= HAVE_ENOUGH_DATA && state.ready !== upcoming.url) {
      const slot = 1 - activeSlot.current;
      queueMicrotask(() => reportReady(slot));
    }

    if (current !== null && state.held && heldSince.current === null) {
      heldSince.current = { t: performance.now(), url: current.url };
      logPlayback({ kind: "hold", url: current.url, position: active.currentTime, duration: active.duration });
    } else if (current !== null && !state.held && heldSince.current !== null) {
      const { t, url } = heldSince.current;
      logPlayback({ kind: "hold-end", url, gapMs: performance.now() - t });
      heldSince.current = null;
    }
  }, [state, element, play, reportReady]);

  useEffect(() => {
    for (const el of [slot0.current, slot1.current]) if (el) el.muted = muted;
  }, [muted]);

  /** The active element reached the end of its segment: tell the machine (once per segment). */
  const reachEnd = useCallback(
    (slot: number, via: "frame" | "event", frameTime: number | null) => {
      const v = element(slot);
      const url = v ? srcOf(v) : null;
      if (!v || !url || activeSlot.current !== slot || stateRef.current.current?.url !== url) return;
      if (endedUrl.current === url) return; // the timed end already reported it
      endedUrl.current = url;
      logPlayback({ kind: "ended", url, position: v.currentTime, duration: v.duration, via });
      endingFrame.current = frameTime;
      try {
        flushSync(() => send({ type: "ended", url }));
      } finally {
        endingFrame.current = null;
      }
    },
    [element, send],
  );

  // The end of a segment is timed from its last presented frame rather than from the ``ended``
  // event, which Chromium dispatches up to a frame interval late: when the last frame has been
  // up for its duration, the switch runs inside that animation frame, so the next element's
  // first frame replaces it on time. If the machine will switch there, the preloaded standby
  // starts playing (underneath) as the last frame comes up, which hides play()'s start latency.
  // The ``ended`` event remains the fallback.
  const endAfterLastFrame = useCallback(
    (slot: number, url: string, endsAt: number /* animation-frame time the last frame's interval ends */) => {
      const s = stateRef.current;
      const other = element(1 - slot);
      const upcoming = standby(s);
      if (s.current?.url === url && switchReady(s) && other && upcoming && srcOf(other) === upcoming.url) {
        if (other.paused && other.readyState >= HAVE_ENOUGH_DATA) play(other);
      }
      const tick = (t: number) => {
        if (armed.current !== url || activeSlot.current !== slot) return;
        // 24 fps on a 60 Hz display alternates 2 and 3 vsyncs per frame; the last frame keeps at
        // least the shorter of the two, which offsets part of the next element's start latency.
        if (t >= endsAt - 0.75 * VSYNC_MS) reachEnd(slot, "frame", t);
        else requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    },
    [element, play, reachEnd],
  );

  // One requestVideoFrameCallback loop per element: the frame log, and mid-action stall detection.
  useEffect(() => {
    const stops: (() => void)[] = [];
    for (const slot of [0, 1]) {
      const v = element(slot);
      if (!v || typeof v.requestVideoFrameCallback !== "function") continue;
      let alive = true;
      let handle = 0;
      const onFrame = (now: number, meta: VideoFrameCallbackMetadata) => {
        if (!alive) return;
        const isActive = activeSlot.current === slot;
        const s = stateRef.current;
        const url = srcOf(v);
        const role = isActive && s.current && s.current.url === url ? s.current.role : "standby";
        logFrame({
          t: now,
          slot,
          active: isActive,
          role,
          url,
          mediaTime: meta.mediaTime,
          presented: meta.presentedFrames,
          expected: meta.expectedDisplayTime,
        });
        const started = lastSwitch.current;
        if (isActive && started && started.url === url && started.firstFrame === undefined) {
          started.firstFrame = now;
          started.firstMedia = meta.mediaTime;
          lastSwitch.current = null;
        }
        const prev = lastFrameAt.current[slot];
        if (isActive && role === "action" && prev > 0 && now - prev > STALL_MS) {
          logPlayback({
            kind: "stall",
            url,
            gapMs: now - prev,
            position: meta.mediaTime,
            mediaMs: (meta.mediaTime - lastMediaTime.current[slot]) * 1000,
          });
        }
        lastFrameAt.current[slot] = now;
        lastMediaTime.current[slot] = meta.mediaTime;
        if (isActive && role !== "standby" && url && !v.loop && Number.isFinite(v.duration)) {
          const left = v.duration - meta.mediaTime; // the last frame: one frame interval left
          if (left <= 1.5 / 24 && armed.current !== url) {
            armed.current = url;
            endAfterLastFrame(slot, url, now + left * 1000);
          }
        }
        handle = v.requestVideoFrameCallback(onFrame);
      };
      handle = v.requestVideoFrameCallback(onFrame);
      stops.push(() => {
        alive = false;
        v.cancelVideoFrameCallback(handle);
      });
    }
    return () => stops.forEach((stop) => stop());
  }, [element, endAfterLastFrame]);

  const isActive = (slot: number) => activeSlot.current === slot;
  const onEnded = (slot: number) => reachEnd(slot, "event", null);

  const onError = (slot: number) => {
    const v = element(slot);
    const url = v ? srcOf(v) : null;
    if (!v || !url) return;
    const code = v.error?.code;
    logPlayback({ kind: "error", url, readyState: v.readyState });
    if (isActive(slot)) setFailed(`This clip could not be played${code ? ` (media error ${code})` : ""}.`);
    send({ type: "failed", url });
  };

  const onPlaying = (slot: number) => {
    const v = element(slot);
    if (!v || !isActive(slot)) return;
    logPlayback({ kind: "playing", url: srcOf(v), position: v.currentTime, duration: v.duration });
  };

  const onWaiting = (slot: number) => {
    const v = element(slot);
    if (!v || !isActive(slot)) return;
    logPlayback({ kind: "waiting", url: srcOf(v), position: v.currentTime, readyState: v.readyState });
  };

  const toggleSound = () => {
    const next = !muted;
    setMuted(next);
    setBlocked(false);
    const v = element(activeSlot.current);
    if (v) {
      v.muted = next;
      // Resume a muted-refused start; never restart an ended (held) action.
      if (v.paused && !v.ended && segment) play(v);
    }
  };

  const toggleFullscreen = () => {
    const el = stage.current;
    if (!el) return;
    if (document.fullscreenElement) document.exitFullscreen().catch(() => undefined);
    else el.requestFullscreen().catch(() => undefined);
  };

  const video = (slot: number) => (
    <video
      ref={slot === 0 ? slot0 : slot1}
      className="stage-video"
      data-slot={slot}
      playsInline
      preload="auto"
      disablePictureInPicture
      onEnded={() => onEnded(slot)}
      onError={() => onError(slot)}
      onPlaying={() => onPlaying(slot)}
      onWaiting={() => onWaiting(slot)}
      onCanPlayThrough={() => reportReady(slot)}
    />
  );

  return (
    <div
      className={`stage is-${what}`}
      ref={stage}
      data-testid="player"
      data-showing={what}
      data-role={segment?.role ?? ""}
      data-bundle={segment?.bundle.bundleId ?? ""}
      data-src={segment?.url ?? (what === "preview" ? state.preview ?? "" : "")}
      data-standby={next?.url ?? ""}
      data-ready={state.ready !== null && state.ready === next?.url ? "true" : "false"}
      data-held={state.held ? "true" : "false"}
      data-loop={loop ? "true" : "false"}
      onDoubleClick={toggleFullscreen}
    >
      <div className="stage-media" hidden={segment === null}>
        {video(0)}
        {video(1)}
      </div>
      {what === "preview" && state.preview && (
        <figure className="stage-still">
          <img src={state.preview} alt="Starting image" draggable={false} />
          <figcaption className="badge badge-still">
            <strong>{previewLabel}</strong>
            {previewNote && <span>{previewNote}</span>}
          </figcaption>
        </figure>
      )}
      {what === "empty" && <div className="stage-empty">{empty}</div>}
      {overlay && segment && <div className="badge badge-overlay">↻ {overlay}</div>}
      {failed && <div className="badge badge-error">{failed}</div>}
      {segment && (
        <div className="stage-controls">
          <button type="button" className={blocked ? "attention" : ""} onClick={toggleSound} title={muted ? "Turn sound on" : "Mute"}>
            {muted ? "Sound off" : "Sound on"}
          </button>
          <button type="button" onClick={toggleFullscreen} title="Full screen (or double-click the picture)">
            Full screen
          </button>
        </div>
      )}
    </div>
  );
}
