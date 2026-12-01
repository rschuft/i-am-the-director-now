// The end keyframe's slot (post-S13 W41): beside a direction's words (and a new scene's opening action), an optional
// picture the segment ends on. A thumbnail with Change and Remove; the four ways to set it in one small menu. One
// submit sends the words and the keyframe together (that is the approval); the slot itself sends nothing.

import { useCallback, useEffect, useRef, useState } from "react";
import { prepareImage } from "./api";
import {
  discardKeyframe,
  discardPreview,
  fetchKeyframeJob,
  postKeyframeEdit,
  postKeyframeFrame,
  postKeyframeGenerated,
  postKeyframePreview,
  putKeyframePrepare,
  type KeyframeJob,
  type KeyframesView,
  type KeyframeView,
  type PreviewResult,
  type SceneToBe,
  uploadKeyframe,
} from "./apiKeyframes";
import { previewError } from "./crashRules";
import { isWaiting } from "./downloadRules";
import {
  editBases,
  frameAt,
  type FrameSourceLike,
  frameChoices,
  jobWords,
  jobFinished,
  KEYFRAME_ADD,
  KEYFRAME_TITLE,
  keyframeCaption,
  type KeyframeSource,
  SOURCES,
  timeOf,
} from "./keyframeRules";
import type { EditSource, PreviewFrom } from "./apiStoryboard";
import { useModelsGate } from "./ModelsGate";
import { StartImage, useStartView } from "./StartImage";
import { Tip } from "./Tip";
import type { StartResultView } from "./startRules";
import { PICKER_ACCEPT } from "./uploadSizing";

const POLL_MS = 300;

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function forget(id: string | null | undefined): void {
  if (id) void discardKeyframe(id).catch(() => undefined);
}

/** Poll an edit or preview job until it finishes. */
function useJob(onDone: (job: KeyframeJob) => void): [KeyframeJob | null, (job: KeyframeJob | null) => void] {
  const [job, setJob] = useState<KeyframeJob | null>(null);
  const done = useRef(onDone);
  done.current = onDone;
  useEffect(() => {
    if (!job || jobFinished(job.state)) return;
    let stopped = false;
    const timer = window.setTimeout(() => {
      fetchKeyframeJob(job.id)
        .then((next) => {
          if (stopped) return;
          setJob(next);
          if (jobFinished(next.state)) done.current(next);
        })
        .catch(() => !stopped && setJob({ ...job }));
    }, POLL_MS);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [job]);
  return [job, setJob];
}

export interface KeyframeSlotProps {
  value: KeyframeView | null;
  onChange: (next: KeyframeView | null) => void;
  disabled: boolean;
  view: KeyframesView | null | undefined; // what the menu can do now (GET /api/state "keyframes")
  opening: SceneToBe | null; // the scene about to start (its starting picture); null: the current scene's next direction
  text: string; // the typed action (a preview renders it)
  direct: boolean; // the director is off: a preview renders the words as typed
  segments: FrameSourceLike[]; // the scene's published segments (frames to pick from)
  testId: string;
  // W42, a storyboard beat: what an edit can start from (the default first) and where a preview starts.
  sources?: EditSource[] | null;
  defaultSource?: string | null;
  previewFrom?: PreviewFrom | null;
}

export function KeyframeSlot({
  value,
  onChange,
  disabled,
  view,
  opening,
  text,
  direct,
  segments,
  testId,
  sources = null,
  defaultSource = null,
  previewFrom = null,
}: KeyframeSlotProps) {
  const [menu, setMenu] = useState(false);
  const [source, setSource] = useState<KeyframeSource | null>(null);
  const [error, setError] = useState<string | null>(null);
  // A video-model preview is kept while the direction is being made (the server drops it when the direction is
  // sent, and at a scene change); the slot lets it go when it goes itself.
  const [preview, setPreview] = useState<PreviewResult | null>(null);
  const previewId = useRef<string | null>(null);
  previewId.current = preview?.id ?? null;
  useEffect(
    () => () => {
      if (previewId.current) void discardPreview(previewId.current).catch(() => undefined);
    },
    [],
  );
  const choose = (next: KeyframeView) => {
    if (value && value.id !== next.id) forget(value.id);
    onChange(next);
    setSource(null);
    setError(null);
  };
  const open = (s: KeyframeSource) => {
    setMenu(false);
    setSource(s);
    setError(null);
    if (s === "edit") void putKeyframePrepare(opening !== null).catch(() => undefined); // klein may load early
  };
  return (
    <div className="keyframe" data-testid={testId}>
      <div className="keyframe-slot">
        {value ? (
          <>
            <img className="keyframe-thumb" src={value.url} alt="The end picture" title={keyframeCaption(value)} data-testid={`${testId}-thumb`} />
            <button type="button" className="secondary small" disabled={disabled} onClick={() => setMenu((m) => !m)} data-testid={`${testId}-change`}>
              Change
            </button>
            <button
              type="button"
              className="secondary small"
              disabled={disabled}
              onClick={() => {
                forget(value.id);
                onChange(null);
              }}
              data-testid={`${testId}-remove`}
              aria-label="Remove the end picture"
            >
              Remove
            </button>
          </>
        ) : (
          <button
            type="button"
            className="secondary"
            disabled={disabled}
            title={KEYFRAME_TITLE}
            aria-expanded={menu}
            onClick={() => setMenu((m) => !m)}
            data-testid={`${testId}-add`}
          >
            {KEYFRAME_ADD}
          </button>
        )}
        {menu && (
          <div className="keyframe-menu" role="menu" data-testid={`${testId}-menu`}>
            {SOURCES.map((s) => (
              <button key={s.id} type="button" role="menuitem" onClick={() => open(s.id)} data-testid={`${testId}-source-${s.id}`}>
                {s.label}
              </button>
            ))}
            <Tip id="keyframe-last-moment" className="keyframe-menu-tip" />
          </div>
        )}
      </div>
      {value && !source && <Tip id="keyframe-movement" />}
      {source && (
        <div className="keyframe-panel" data-testid={`${testId}-panel`} data-source={source}>
          {source === "edit" && (
            <EditPanel
              value={value}
              view={view}
              opening={opening}
              onUse={choose}
              onError={setError}
              testId={testId}
              sources={sources}
              defaultSource={defaultSource}
              segments={segments}
            />
          )}
          {source === "generate" && <GeneratePanel opening={opening} onUse={choose} onError={setError} testId={testId} />}
          {source === "upload" && <UploadPanel opening={opening} onUse={choose} onError={setError} testId={testId} />}
          {source === "frame" && (
            <FramePanel
              view={view}
              opening={opening}
              text={text}
              direct={direct}
              segments={segments}
              previewFrom={previewFrom}
              preview={preview}
              setPreview={(p) => {
                if (preview && preview.id !== p?.id) void discardPreview(preview.id).catch(() => undefined);
                setPreview(p);
              }}
              onUse={choose}
              onError={setError}
              testId={testId}
            />
          )}
          <button type="button" className="link" onClick={() => setSource(null)} data-testid={`${testId}-close`}>
            Close
          </button>
        </div>
      )}
      {error && (
        <p className="field-error" data-testid={`${testId}-error`}>
          {error}
        </p>
      )}
    </div>
  );
}

interface PanelProps {
  opening: SceneToBe | null;
  onUse: (k: KeyframeView) => void;
  onError: (text: string | null) => void;
  testId: string;
}

function EditPanel({
  value,
  view,
  opening,
  onUse,
  onError,
  testId,
  sources,
  defaultSource,
  segments,
}: PanelProps & {
  value: KeyframeView | null;
  view: KeyframesView | null | undefined;
  sources: EditSource[] | null;
  defaultSource: string | null;
  segments: FrameSourceLike[];
}) {
  // A storyboard beat names its own sources (W42: an earlier beat's keyframe by default); a direction the W41 three.
  const bases: EditSource[] = sources?.length
    ? [...(value ? [{ id: "this", base: "keyframe" as const, keyframe: value.id, label: "This end picture" }] : []), ...sources]
    : editBases(opening !== null, value !== null).map((b) => ({ id: b.id, base: b.id as EditSource["base"], keyframe: b.id === "keyframe" ? (value?.id ?? null) : null, label: b.label }));
  const [base, setBase] = useState(defaultSource && bases.some((b) => b.id === defaultSource) ? defaultSource : bases[0].id);
  const chosen = bases.find((b) => b.id === base) ?? bases[0];
  const choices = frameChoices(segments);
  const [segment, setSegment] = useState<string>(choices.length ? choices[choices.length - 1].id : "");
  const [segmentFrame, setSegmentFrame] = useState(1); // 1-based in the field
  const [description, setDescription] = useState("");
  const [shown, setShown] = useState<KeyframeView | null>(null); // the edit's result, before Use
  const gate = useModelsGate();
  const [job, setJob] = useJob((done) => {
    if (done.state === "failed") onError(done.error);
    else if (done.result) setShown(done.result as KeyframeView);
  });
  const running = job !== null && !jobFinished(job.state);
  const edit = async () => {
    onError(null);
    try {
      const located = chosen.base === "frame" && segment ? { segment, frame: Math.max(0, segmentFrame - 1) } : null;
      const next = await gate((download) =>
        postKeyframeEdit(chosen.base, description.trim(), chosen.keyframe, opening, download, located),
      );
      if (next === null) return;
      if (isWaiting(next)) {
        onError("Downloading the image model; edit again when it is ready.");
        return;
      }
      setJob(next);
    } catch (err) {
      onError(message(err));
    }
  };
  const redo = () => {
    forget(shown?.id); // a new seed: the shown result goes
    setShown(null);
    void edit();
  };
  const max = view?.max_description_chars ?? 500;
  return (
    <div className="keyframe-edit">
      <div className="keyframe-row">
        <select value={base} onChange={(e) => setBase(e.target.value)} aria-label="Edit which picture" data-testid={`${testId}-base`}>
          {bases.map((b) => (
            <option key={b.id} value={b.id}>
              {b.label}
            </option>
          ))}
        </select>
        <input
          type="text"
          className="keyframe-description"
          value={description}
          maxLength={max}
          placeholder="What the picture should show, e.g. she stands by the window"
          aria-label="What the edited picture shows"
          onChange={(e) => setDescription(e.target.value)}
          data-testid={`${testId}-description`}
        />
        <button type="button" className="secondary" disabled={running || !description.trim()} onClick={() => void edit()} data-testid={`${testId}-edit-go`}>
          Edit
        </button>
      </div>
      {chosen.base === "frame" && (
        <div className="keyframe-row" data-testid={`${testId}-base-frame`}>
          <select value={segment} onChange={(e) => setSegment(e.target.value)} aria-label="Which segment" data-testid={`${testId}-base-segment`}>
            {choices.length === 0 && <option value="">No segment yet</option>}
            {choices.map((c) => (
              <option key={c.id} value={c.id}>
                {c.label}
              </option>
            ))}
          </select>
          <label className="field-note">
            Frame{" "}
            <input
              type="text"
              inputMode="numeric"
              className="keyframe-frame-number"
              value={String(segmentFrame)}
              onChange={(e) => setSegmentFrame(Math.max(1, Number.parseInt(e.target.value, 10) || 1))}
              data-testid={`${testId}-base-frame-number`}
            />
          </label>
        </div>
      )}
      <Tip id="keyframe-face" />
      {view && !view.edit.available && <p className="field-note">{view.edit.note}</p>}
      {running && (
        <p className="field-note" role="status" data-testid={`${testId}-job`}>
          {jobWords(job)}
        </p>
      )}
      {shown && !running && (
        <figure className="keyframe-result">
          <img src={shown.url} alt="The edited picture" data-testid={`${testId}-result`} data-seed={shown.made.seed ?? ""} />
          <div className="keyframe-row">
            <button type="button" className="secondary" onClick={redo} data-testid={`${testId}-redo`}>
              Redo
            </button>
            <button
              type="button"
              className="primary small"
              onClick={() => {
                setShown(null);
                onUse(shown);
              }}
              data-testid={`${testId}-use`}
            >
              Use
            </button>
          </div>
        </figure>
      )}
    </div>
  );
}

function GeneratePanel({ opening, onUse, onError, testId }: PanelProps) {
  const [view, setView] = useStartView();
  const [made, setMade] = useState<StartResultView | null>(null);
  const use = async () => {
    if (!made) return;
    try {
      onUse(await postKeyframeGenerated(made.job_id, opening !== null));
    } catch (err) {
      onError(message(err));
    }
  };
  const onResult = useCallback((r: StartResultView | null) => setMade(r), []);
  return (
    <div className="keyframe-generate">
      <StartImage active mode="generate" view={view} setView={setView} file={null} cast={[]} onResult={onResult} purpose={opening ? "opening-keyframe" : "keyframe"} />
      {made && (
        <button type="button" className="primary small" onClick={() => void use()} data-testid={`${testId}-use`}>
          Use
        </button>
      )}
    </div>
  );
}

function UploadPanel({ opening, onUse, onError, testId }: PanelProps) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const upload = async (file: File | null) => {
    if (!file) return;
    setBusy(true);
    onError(null);
    try {
      const prepared = await prepareImage(file, "start");
      if (prepared.error || !prepared.file) {
        onError(prepared.error ?? "That picture cannot be used.");
        return;
      }
      onUse(await uploadKeyframe(prepared.file, opening !== null));
    } catch (err) {
      onError(message(err));
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  };
  return (
    <div className="keyframe-upload">
      <input
        ref={input}
        type="file"
        accept={PICKER_ACCEPT}
        className="visually-hidden"
        onChange={(e) => void upload(e.target.files?.[0] ?? null)}
        data-testid={`${testId}-file`}
      />
      <button type="button" className="secondary" disabled={busy} onClick={() => input.current?.click()}>
        {busy ? "Uploading…" : "Choose a picture"}
      </button>
      <span className="field-note">It is cut to the scene's shape like a starting image.</span>
    </div>
  );
}

function FramePanel({
  view,
  opening,
  text,
  direct,
  segments,
  previewFrom,
  preview,
  setPreview,
  onUse,
  onError,
  testId,
}: PanelProps & {
  view: KeyframesView | null | undefined;
  text: string;
  direct: boolean;
  segments: FrameSourceLike[];
  previewFrom: PreviewFrom | null;
  preview: PreviewResult | null;
  setPreview: (p: PreviewResult | null) => void;
}) {
  const choices = frameChoices(segments);
  const [picked, setPicked] = useState<string>(preview ? "preview" : choices.length ? choices[choices.length - 1].id : "");
  const [frame, setFrame] = useState(0);
  const video = useRef<HTMLVideoElement>(null);
  const [job, setJob] = useJob((done) => {
    if (done.state === "failed") onError(previewError(done.error));
    else if (done.result) {
      setPreview(done.result as unknown as PreviewResult);
      setPicked("preview");
      setFrame(Math.max(0, (done.result.frames ?? 1) - 1));
    }
  });
  const current =
    picked === "preview" && preview
      ? { id: "preview", label: "Preview", frames: preview.frames, fps: preview.fps, url: preview.url }
      : (() => {
          const c = choices.find((x) => x.id === picked);
          const s = segments.find((x) => x.bundle_id === picked) as (FrameSourceLike & { action_url?: string }) | undefined;
          return c ? { ...c, url: s?.action_url ?? "" } : null;
        })();
  useEffect(() => {
    if (current) setFrame(Math.max(0, current.frames - 1)); // the end of a segment by default
  }, [current?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const el = video.current;
    if (el && current) el.currentTime = timeOf(frame, current.fps);
  }, [frame, current?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const running = job !== null && !jobFinished(job.state);
  const startPreview = async () => {
    onError(null);
    try {
      const from = previewFrom?.from_keyframe ? { keyframe: previewFrom.from_keyframe, label: previewFrom.label } : null;
      setJob(await postKeyframePreview(text, direct, opening, from));
    } catch (err) {
      onError(message(err));
    }
  };
  const use = async () => {
    if (!current) return;
    try {
      onUse(await postKeyframeFrame(current.id === "preview" ? { previewId: preview?.id } : { bundleId: current.id }, frame));
    } catch (err) {
      onError(message(err));
    }
  };
  return (
    <div className="keyframe-frame">
      <div className="keyframe-row">
        <select value={picked} onChange={(e) => setPicked(e.target.value)} aria-label="Pick a frame from" data-testid={`${testId}-segment`}>
          {choices.length === 0 && !preview && <option value="">No segment yet</option>}
          {choices.map((c) => (
            <option key={c.id} value={c.id}>
              {c.label}
            </option>
          ))}
          {preview && <option value="preview">Preview</option>}
        </select>
        <button
          type="button"
          className="secondary"
          disabled={running || !text.trim() || view?.preview.available === false}
          title={text.trim() ? undefined : "Type the action first"}
          onClick={() => void startPreview()}
          data-testid={`${testId}-preview-go`}
        >
          {previewFrom?.approximate ? "Preview with the video model (approximate)" : "Preview with the video model"}
        </button>
      </div>
      {previewFrom?.approximate && (
        <p className="field-note keyframe-approximate" data-testid={`${testId}-preview-approximate`}>
          Approximate: it starts from {previewFrom.label}, not from the real start (the beats before this one are not
          rendered yet).
        </p>
      )}
      <p className="field-note" data-testid={`${testId}-preview-cost`}>
        {view?.preview.cost ?? "A preview renders the action once on the video model; it is never published."}
      </p>
      <Tip id="keyframe-preview" />
      {running && (
        <p className="field-note" role="status" data-testid={`${testId}-job`}>
          {jobWords(job)}
        </p>
      )}
      {current && current.url && (
        <div className="keyframe-scrub">
          <video
            ref={video}
            src={current.url}
            muted
            playsInline
            preload="auto"
            data-testid={`${testId}-video`}
            onLoadedMetadata={(e) => (e.currentTarget.currentTime = timeOf(frame, current.fps))}
          />
          <input
            type="range"
            min={0}
            max={Math.max(0, current.frames - 1)}
            value={frame}
            onChange={(e) => setFrame(Number(e.target.value))}
            aria-label="Frame"
            data-testid={`${testId}-scrub`}
          />
          <div className="keyframe-row">
            <span className="field-note" data-testid={`${testId}-frame`}>
              Frame {frame + 1} of {current.frames}
            </span>
            <button
              type="button"
              className="secondary small"
              onClick={() => video.current && setFrame(frameAt(video.current.currentTime, current.fps, current.frames))}
            >
              This one
            </button>
            <button type="button" className="primary small" onClick={() => void use()} data-testid={`${testId}-use`}>
              Use this frame
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
