// The widescreen player: one <video> element (S08). The starting image is a labelled still only
// until the first bundle of its scene plays; after that the screen always shows moving video
// (an action, or an idle loop that repeats until a successor is queued and its seam arrives).

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { logPlayback } from "./log";
import { looping, showing, type PlaybackInput, type PlaybackState } from "./machine";

export interface PlayerProps {
  state: PlaybackState;
  send: (input: PlaybackInput) => void;
  previewLabel: string;
  previewNote: string | null;
  empty: ReactNode;
  overlay: string | null; // e.g. "Idling while the next scene renders"
}

export function Player({ state, send, previewLabel, previewNote, empty, overlay }: PlayerProps) {
  const video = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const [muted, setMuted] = useState(false);
  const [blocked, setBlocked] = useState(false); // autoplay with sound was refused
  const [failed, setFailed] = useState<string | null>(null);
  const what = showing(state);
  const segment = state.current;
  const loop = looping(state);

  const play = useCallback((v: HTMLVideoElement) => {
    v.play().catch((err: unknown) => {
      const name = err instanceof DOMException ? err.name : "";
      if (name === "NotAllowedError" && !v.muted) {
        // Autoplay with sound needs a user gesture; play muted and offer the sound toggle.
        v.muted = true;
        setMuted(true);
        setBlocked(true);
        v.play().catch(() => undefined);
      }
      // AbortError: the source changed before play() settled; the new source plays instead.
    });
  }, []);

  useEffect(() => {
    const v = video.current;
    if (!v || !segment) return;
    setFailed(null);
    if (v.getAttribute("src") !== segment.url) {
      v.src = segment.url;
    } else {
      v.currentTime = 0;
    }
    play(v);
  }, [segment, state.cycle, play]);

  useEffect(() => {
    if (video.current) video.current.loop = loop;
  }, [loop, segment]);

  const currentUrl = () => video.current?.getAttribute("src") ?? null;

  const onEnded = () => {
    const v = video.current;
    const url = currentUrl();
    if (!v || !url) return;
    logPlayback({ kind: "ended", url, position: v.currentTime, duration: v.duration });
    send({ type: "ended", url });
  };

  const onError = () => {
    const url = currentUrl();
    if (!url) return;
    const code = video.current?.error?.code;
    logPlayback({ kind: "error", url });
    setFailed(`This clip could not be played${code ? ` (media error ${code})` : ""}.`);
    send({ type: "failed", url });
  };

  const onPlaying = () => {
    const v = video.current;
    logPlayback({ kind: "playing", url: currentUrl(), position: v?.currentTime, duration: v?.duration });
  };

  const toggleSound = () => {
    const v = video.current;
    const next = !muted;
    setMuted(next);
    setBlocked(false);
    if (v) {
      v.muted = next;
      if (v.paused && segment) play(v);
    }
  };

  const toggleFullscreen = () => {
    const el = stage.current;
    if (!el) return;
    if (document.fullscreenElement) document.exitFullscreen().catch(() => undefined);
    else el.requestFullscreen().catch(() => undefined);
  };

  return (
    <div
      className={`stage is-${what}`}
      ref={stage}
      data-testid="player"
      data-showing={what}
      data-role={segment?.role ?? ""}
      data-bundle={segment?.bundle.bundleId ?? ""}
      data-src={segment?.url ?? (what === "preview" ? state.preview ?? "" : "")}
      data-loop={loop ? "true" : "false"}
      onDoubleClick={toggleFullscreen}
    >
      <video
        ref={video}
        className="stage-video"
        hidden={segment === null}
        playsInline
        preload="auto"
        disablePictureInPicture
        onEnded={onEnded}
        onError={onError}
        onPlaying={onPlaying}
      />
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
