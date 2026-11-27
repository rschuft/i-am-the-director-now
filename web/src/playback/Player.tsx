// The widescreen player (post-S13 E): one <video> element fed by the gapless scene stream
// (stream.ts). The machine decides which segment comes next; this component only connects them: it
// hands the machine's decision to the stream and reports what reached the screen.
//
// The starting image is a labelled still only until the first segment plays; after that the screen
// always shows video. Under the picture, the player bar offers the end-of-scene choice: Repeat scene
// (the default) or Repeat segment.
//
// Post-S13 D7 (Timeline): Pause / Play (also the space bar, unless typing or on a button), Replay (the
// scene from its first segment) and the segment strip, which plays from any segment. ``tools`` adds the
// page's own controls (the scene export) to the bar.

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { logFrame, logPlayback } from "./log";
import { nextSegment, position, showing, type PlaybackInput, type PlaybackState, type RepeatMode } from "./machine";
import { spaceTogglesPause } from "./keys";
import { SceneStream, type TimelineEntry } from "./stream";

const FRAME_MS = 1000 / 24; // the nominal frame interval of the 24 fps profile
const VSYNC_MS = 1000 / 60;
/** A stall: no new frame for more than two frame intervals (plus half a 60 Hz vsync of rounding). */
export const STALL_MS = 2 * FRAME_MS + VSYNC_MS / 2;

export interface PlayerProps {
  state: PlaybackState;
  send: (input: PlaybackInput) => void;
  onMode: (mode: RepeatMode) => void;
  previewLabel: string;
  previewNote: string | null;
  empty: ReactNode;
  tools?: ReactNode;
  // Post-S13 W2: the viewer plays the scene from a segment (Replay: from the first); the page clears the waiting
  // directions of the current scene first.
  onPlayFrom?: (bundleId: string | null) => void;
}

export function Player({ state, send, onMode, previewLabel, previewNote, empty, tools, onPlayFrom }: PlayerProps) {
  const element = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const stream = useRef<SceneStream | null>(null);
  const lastFrame = useRef<{ at: number; media: number } | null>(null);
  const [muted, setMuted] = useState(false);
  const [blocked, setBlocked] = useState(false); // autoplay with sound was refused
  const [failed, setFailed] = useState<string | null>(null);
  const what = showing(state);
  const place = position(state);
  const next = nextSegment(state);

  const play = useCallback(() => {
    const v = element.current;
    if (!v) return;
    v.play().catch((err: unknown) => {
      const name = err instanceof DOMException ? err.name : "";
      if (name === "NotAllowedError" && !v.muted) {
        // Autoplay with sound needs a user gesture; play muted and offer the sound toggle.
        v.muted = true;
        setMuted(true);
        setBlocked(true);
        v.play().catch(() => undefined);
      }
    });
  }, []);

  // One stream per media timeline: a new scene or a new launch starts a fresh one.
  useLayoutEffect(() => {
    const video = element.current;
    if (!video) return undefined;
    const onStarted = (bundleId: string) => {
      setFailed(null);
      send({ type: "started", bundleId });
    };
    const onFailed = (bundleId: string) => {
      setFailed("A segment could not be played.");
      send({ type: "failed", bundleId });
    };
    const onFrame = (entry: TimelineEntry | null, mediaTime: number, now: number, presented: number, expected: number) => {
      const bundleId = entry?.segment.bundleId ?? null;
      logFrame({ t: now, bundleId, segmentStart: entry?.start ?? null, mediaTime, presented, expected });
      const previous = lastFrame.current;
      if (previous && now - previous.at > STALL_MS) {
        logPlayback({ kind: "stall", bundleId, gapMs: now - previous.at, position: mediaTime, mediaMs: (mediaTime - previous.media) * 1000 });
      }
      lastFrame.current = { at: now, media: mediaTime };
    };
    const created = new SceneStream(video, { onStarted, onFailed, onFrame });
    stream.current = created;
    lastFrame.current = null;
    return () => {
      created.destroy();
      stream.current = null;
    };
  }, [state.generation, send]);

  // The machine's decision reaches the stream after every change; playback starts with the first segment
  // (unless the viewer paused it).
  useLayoutEffect(() => {
    stream.current?.setNext(next);
    if (next !== null && element.current?.paused && !state.paused) play();
  }, [next, state.generation, state.paused, play]);

  // Pause / resume (post-S13 D7): the element stops where it is; the stream keeps its plan.
  const wasPaused = useRef(false);
  useEffect(() => {
    const v = element.current;
    if (!v || state.paused === wasPaused.current) return;
    wasPaused.current = state.paused;
    if (state.paused) {
      if (!v.paused) v.pause();
      logPlayback({ kind: "paused", bundleId: state.current, position: v.currentTime });
    } else {
      // The effect above may already have restarted it (it runs first); otherwise resume here.
      if (v.paused && (state.current !== null || state.start !== null)) play();
      logPlayback({ kind: "resumed", bundleId: state.current, position: v.currentTime });
    }
    // only a pause change acts here (a play-from or a new segment starts playback above)
  }, [state.paused]);

  const canPause = what === "playing";
  const togglePause = useCallback(() => send({ type: "pause", paused: !state.paused }), [send, state.paused]);
  useEffect(() => {
    if (!canPause) return undefined;
    const onKey = (event: KeyboardEvent) => {
      if (!spaceTogglesPause(event.key, event.target, event.repeat || event.isComposing)) return;
      event.preventDefault();
      togglePause();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [canPause, togglePause]);

  useEffect(() => {
    const v = element.current;
    if (v) v.muted = muted;
  }, [muted]);

  const onWaiting = () => {
    const v = element.current;
    if (v) logPlayback({ kind: "waiting", bundleId: state.current, position: v.currentTime, readyState: v.readyState });
  };

  const onError = () => {
    const v = element.current;
    logPlayback({ kind: "error", bundleId: state.current, readyState: v?.readyState, detail: v?.error?.message });
    setFailed(`This clip could not be played${v?.error?.code ? ` (media error ${v.error.code})` : ""}.`);
  };

  const toggleSound = () => {
    const value = !muted;
    setMuted(value);
    setBlocked(false);
    const v = element.current;
    if (v) {
      v.muted = value;
      if (v.paused) play(); // resume a muted-refused start
    }
  };

  const toggleFullscreen = () => {
    const el = stage.current;
    if (!el) return;
    if (document.fullscreenElement) document.exitFullscreen().catch(() => undefined);
    else el.requestFullscreen().catch(() => undefined);
  };

  return (
    <div className="player">
      <div
        className={`stage is-${what}`}
        ref={stage}
        data-testid="player"
        data-showing={what}
        data-bundle={state.current ?? ""}
        data-mode={state.mode}
        data-next={next?.bundleId ?? ""}
        data-position={place ? `${place.index}/${place.total}` : ""}
        onDoubleClick={toggleFullscreen}
      >
        <div className="stage-media" hidden={what !== "playing"}>
          <video
            ref={element}
            className="stage-video"
            data-testid="scene-video"
            playsInline
            disablePictureInPicture
            onError={onError}
            onWaiting={onWaiting}
          />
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
        {failed && <div className="badge badge-error">{failed}</div>}
        {what === "playing" && state.paused && (
          <button type="button" className="badge badge-paused" data-testid="paused-badge" onClick={togglePause} title="Play (space bar)">
            Paused
          </button>
        )}
        {what === "playing" && (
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
      <div className="player-bar" data-testid="player-bar">
        <div className="transport">
          <button
            type="button"
            className="secondary small"
            data-testid="pause-toggle"
            aria-pressed={state.paused}
            disabled={!canPause}
            onClick={togglePause}
            title={state.paused ? "Play (space bar)" : "Pause (space bar)"}
          >
            {state.paused ? "Play" : "Pause"}
          </button>
          <button
            type="button"
            className="secondary small"
            data-testid="replay"
            disabled={state.segments.length === 0}
            onClick={(event) => {
              event.currentTarget.blur(); // the space bar keeps pausing, not replaying again
              onPlayFrom?.(null);
              send({ type: "seek", bundleId: null });
            }}
            title="Play the scene again from its first segment"
          >
            Replay
          </button>
          <span className="segment-position" data-testid="segment-position">
            {place ? `Segment ${place.index} of ${place.total}` : "No segment yet"}
          </span>
        </div>
        {state.segments.length > 1 && (
          <div className="segment-strip" role="group" aria-label="Play from segment" data-testid="segment-strip">
            {state.segments.map((segment, i) => {
              const here = place !== null && place.index === i + 1;
              const failedSegment = state.failed.includes(segment.bundleId);
              return (
                <button
                  key={segment.bundleId}
                  type="button"
                  className={`segment-chip ${here ? "on" : ""}`}
                  data-testid={`play-from-${i + 1}`}
                  data-bundle={segment.bundleId}
                  aria-current={here ? "true" : undefined}
                  disabled={failedSegment}
                  title={`Play from segment ${i + 1}`}
                  onClick={(event) => {
                    event.currentTarget.blur(); // the space bar keeps pausing, not playing from here again
                    onPlayFrom?.(segment.bundleId);
                    send({ type: "seek", bundleId: segment.bundleId });
                  }}
                >
                  {i + 1}
                </button>
              );
            })}
          </div>
        )}
        <div className="repeat-toggle" role="radiogroup" aria-label="At the end of the scene">
          {(["scene", "segment"] as const).map((mode) => (
            <button
              key={mode}
              type="button"
              role="radio"
              aria-checked={state.mode === mode}
              className={`repeat-option ${state.mode === mode ? "on" : ""}`}
              data-testid={`repeat-${mode}`}
              title={
                mode === "scene"
                  ? "At the end of the last segment, play the whole scene again from its first segment"
                  : "Keep repeating the segment that is playing (a new segment plays when this one ends)"
              }
              onClick={() => onMode(mode)}
            >
              {mode === "scene" ? "Repeat scene" : "Repeat segment"}
            </button>
          ))}
        </div>
        {tools}
      </div>
    </div>
  );
}
