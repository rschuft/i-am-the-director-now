// The end keyframe's slot (post-S13 W41): beside a direction's words (and a new scene's opening action), an optional
// picture the segment ends on. A thumbnail with Change and Remove; the four ways to set it in one small menu. One
// submit sends the words and the keyframe together (that is the approval); the slot itself sends nothing.
// W86 (ADR 0033): every picture made is kept by the server in its place (the direction's or the opening's end-picture
// place, or a storyboard beat's pictures) at once; the slot shows what the server keeps and never lets a picture go by
// itself: Change, Remove and Use are the user's, and the parent makes them on the server.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { prepareImage } from "./api";
import { errorText } from "./errorWords";
import {
  discardPreview,
  type EndPicturePlace,
  fetchKeyframeJob,
  postKeyframeEdit,
  postKeyframeFrame,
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
import { type Attempt, FailureLine, type Failures, useFailures } from "./Failure";
import {
  editBases,
  editRunning,
  frameAt,
  type FrameSourceLike,
  frameChoices,
  jobWords,
  jobFinished,
  KEYFRAME_ADD,
  KEYFRAME_TITLE,
  keyframeCaption,
  type KeyframeSource,
  placeUndone,
  SOURCES,
  timeOf,
} from "./keyframeRules";
import type { EditSource, PreviewFrom } from "./apiStoryboard";
import { greyedOut } from "./PauseLine";
import { useModelsGate } from "./ModelsGate";
import { StartImage, useStartView } from "./StartImage";
import { Tip } from "./Tip";
import { generatedResult, type StartResultView } from "./startRules";
import { PICKER_ACCEPT } from "./uploadSizing";

const POLL_MS = 300;

/** Poll an edit or preview job until it finishes. W86: a job that has already ended when its first view arrives (the
 * server answers after the lane made it) is reported at once, as one that ends while it is polled. */
function useJob(onDone: (job: KeyframeJob) => void): [KeyframeJob | null, (job: KeyframeJob | null) => void] {
  const [job, setJobState] = useState<KeyframeJob | null>(null);
  const done = useRef(onDone);
  done.current = onDone;
  const setJob = useCallback((next: KeyframeJob | null) => {
    setJobState(next);
    if (next && jobFinished(next.state)) done.current(next);
  }, []);
  useEffect(() => {
    if (!job || jobFinished(job.state)) return;
    let stopped = false;
    const timer = window.setTimeout(() => {
      fetchKeyframeJob(job.id)
        .then((next) => {
          if (stopped) return;
          setJob(next);
        })
        .catch(() => !stopped && setJobState({ ...job }));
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
  onChange: (next: KeyframeView | null) => void | Promise<void>; // rejects when it was not changed
  disabled: boolean;
  view: KeyframesView | null | undefined; // what the menu can do now (GET /api/state "keyframes")
  opening: SceneToBe | null; // the scene about to start (its starting picture); null: the current scene's next direction
  text: string; // the typed action (a preview renders it)
  direct: boolean; // the director is off: a preview renders the words as typed
  segments: FrameSourceLike[]; // the scene's published segments (frames to pick from)
  testId: string;
  paused: string | null; // why rendering is paused: the app makes no edit, preview or picture then
  scene?: number; // a message about an earlier scene goes with it
  // W42, a storyboard beat: what an edit can start from (the default first) and where a preview starts.
  sources?: EditSource[] | null;
  defaultSource?: string | null;
  previewFrom?: PreviewFrom | null;
  beat?: string | null; // W86: the storyboard beat whose card this is (its pictures join that beat's)
  place?: EndPicturePlace | null; // W86: the place the server keeps (the edit panel reopens with its request and result)
  onPlaced?: () => void; // W86: a picture was made into the place (the parent reads it again)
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
  paused,
  scene,
  sources = null,
  defaultSource = null,
  previewFrom = null,
  beat = null,
  place = null,
  onPlaced,
}: KeyframeSlotProps) {
  const [menu, setMenu] = useState(false);
  const [source, setSource] = useState<KeyframeSource | null>(null);
  const failures = useFailures(paused);
  const { clear, reset } = failures;
  useEffect(() => clear(), [scene, clear]);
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
  const choose = async (next: KeyframeView) => {
    await onChange(next); // the server lets the picture it replaces go (the user changed it)
    setSource(null);
  };
  const remove = async (button: HTMLElement) => {
    const attempt = failures.begin("slot", button);
    try {
      await onChange(null);
    } catch (err) {
      attempt.fail(errorText(err));
    }
  };
  // W86 (slice 3): an undone end picture is made again by Remake only (its recorded edit, resolved now: a new seed,
  // the image model chosen now); the edit panel opens to follow it.
  const undone = placeUndone(place);
  const remakeGate = useModelsGate();
  const [remade, setRemade] = useState<KeyframeJob | null>(null);
  const remake = async (button: HTMLElement) => {
    const asked = place?.asked;
    if (!asked) return;
    const attempt = failures.begin("slot", button);
    try {
      const located = asked.base === "frame" && asked.segment ? { segment: asked.segment, frame: asked.segment_frame ?? 0 } : null;
      const next = await remakeGate((download) =>
        postKeyframeEdit(asked.base, asked.description, asked.keyframe, opening, download, located, beat),
      );
      if (next === null) return;
      if (isWaiting(next)) {
        attempt.fail("Downloading the image model; remake it when it is ready.", true);
        return;
      }
      setRemade(next); // the edit panel opens and follows this job
      setSource("edit");
      onPlaced?.(); // the place now names this request
    } catch (err) {
      attempt.fail(errorText(err));
    }
  };
  const open = (s: KeyframeSource) => {
    setMenu(false);
    setRemade(null);
    setSource(s);
    reset();
    if (s === "edit") {
      // klein may load early (#28: for the next new scene with the seed panel's actors' picture LoRAs, as its edit)
      void putKeyframePrepare(opening !== null, opening?.cast ?? null).catch(() => undefined);
      onPlaced?.(); // W86: the place as the server keeps it now (an edit may have finished while the panel was closed)
    }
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
              onClick={(e) => void remove(e.currentTarget)}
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
      <FailureLine failures={failures} at="slot" testId={`${testId}-error`} paused={paused} />
      {undone && !value && !source && ( // not while a panel is open (its own line says how its try went; nothing moves)
        <p className={`${undone.error ? "field-error" : "field-note"} keyframe-undone`} data-testid={`${testId}-undone`}>
          {undone.text}
          {undone.remake && (
            <button
              type="button"
              className="secondary small"
              disabled={disabled || paused !== null}
              title="Make it again from its words and its base as they are now: a new seed, with the image model chosen now"
              onClick={(e) => void remake(e.currentTarget)}
              data-testid={`${testId}-remake`}
            >
              Remake
            </button>
          )}
        </p>
      )}
      {value && !source && <Tip id="keyframe-movement" />}
      {source && (
        <div className="keyframe-panel" data-testid={`${testId}-panel`} data-source={source}>
          {source === "edit" && (
            <EditPanel
              value={value}
              view={view}
              opening={opening}
              onUse={choose}
              failures={failures}
              testId={testId}
              paused={paused}
              sources={sources}
              defaultSource={defaultSource}
              segments={segments}
              beat={beat}
              place={place}
              onPlaced={onPlaced}
              remade={remade}
            />
          )}
          {source === "generate" && <GeneratePanel opening={opening} onUse={choose} failures={failures} testId={testId} paused={paused} beat={beat} place={place} />}
          {source === "upload" && <UploadPanel opening={opening} onUse={choose} failures={failures} testId={testId} paused={paused} beat={beat} />}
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
              failures={failures}
              testId={testId}
              paused={paused}
              beat={beat}
            />
          )}
          <button
            type="button"
            className="link"
            onClick={() => {
              setRemade(null);
              setSource(null);
            }}
            data-testid={`${testId}-close`}
          >
            Close
          </button>
        </div>
      )}
    </div>
  );
}

interface PanelProps {
  opening: SceneToBe | null;
  onUse: (k: KeyframeView) => Promise<void>; // rejects when it was not set
  failures: Failures; // why a button of the panel did not work (each button's message is right below it)
  testId: string;
  paused: string | null;
  beat: string | null; // W86: the storyboard beat the picture is for (it joins its pictures)
}

/** What happens now, below the button that started it; when it fails, the message comes here. */
function JobLine({ job, testId }: { job: KeyframeJob; testId: string }) {
  return (
    <p className="field-note" role="status" data-testid={`${testId}-job`}>
      {jobWords(job)}
    </p>
  );
}

/** A Use button: ``get`` makes the picture ready, then it is set. One press at a time; the button keeps the focus. */
function useUse(failures: Failures, onUse: (k: KeyframeView) => Promise<void>): (button: HTMLElement, get: () => Promise<KeyframeView>) => Promise<void> {
  const using = useRef(false);
  return async (button: HTMLElement, get: () => Promise<KeyframeView>) => {
    if (using.current) return;
    using.current = true;
    const attempt = failures.begin("use", button);
    try {
      await onUse(await get());
    } catch (err) {
      attempt.fail(errorText(err));
    } finally {
      using.current = false;
    }
  };
}

function EditPanel({
  value,
  view,
  opening,
  onUse,
  failures,
  testId,
  paused,
  sources,
  defaultSource,
  segments,
  beat,
  place,
  onPlaced,
  remade = null,
}: PanelProps & {
  remade?: KeyframeJob | null; // W86: the slot's Remake asked this edit: the panel follows it (and shows how it went)
  value: KeyframeView | null;
  view: KeyframesView | null | undefined;
  sources: EditSource[] | null;
  defaultSource: string | null;
  segments: FrameSourceLike[];
  place: EndPicturePlace | null;
  onPlaced?: () => void;
}) {
  // A storyboard beat names its own sources (W42: an earlier beat's keyframe by default); a direction the W41 three.
  const bases: EditSource[] = sources?.length
    ? [...(value ? [{ id: "this", base: "keyframe" as const, keyframe: value.id, label: "This end picture" }] : []), ...sources]
    : editBases(opening !== null, value !== null).map((b) => ({ id: b.id, base: b.id as EditSource["base"], keyframe: b.id === "keyframe" ? (value?.id ?? null) : null, label: b.label }));
  // W86: the panel reopens with its place's last request (its base, its words) and its result not used yet.
  const asked = place?.asked ?? null;
  const askedBase = asked && bases.some((b) => b.id === asked.base) ? asked.base : null;
  const [base, setBase] = useState(askedBase ?? (defaultSource && bases.some((b) => b.id === defaultSource) ? defaultSource : bases[0].id));
  const chosen = bases.find((b) => b.id === base) ?? bases[0];
  const choices = frameChoices(segments);
  const [segment, setSegment] = useState<string>(
    asked?.segment && choices.some((c) => c.id === asked.segment) ? asked.segment : choices.length ? choices[choices.length - 1].id : "",
  );
  const [segmentFrame, setSegmentFrame] = useState(asked?.segment_frame != null ? asked.segment_frame + 1 : 1); // 1-based in the field
  const [description, setDescription] = useState(asked?.description ?? "");
  const [shown, setShown] = useState<KeyframeView | null>(place?.result ?? null); // the edit's result, before Use
  // The place read again (the panel opened, an edit finished meanwhile): its result and, until the user types, its words.
  const placed = place?.result ?? null;
  useEffect(() => {
    if (placed) setShown(placed);
  }, [placed?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const typed = useRef(false);
  useEffect(() => {
    if (!asked || typed.current) return;
    setDescription(asked.description);
    if (bases.some((b) => b.id === asked.base)) setBase(asked.base);
  }, [asked?.job]); // eslint-disable-line react-hooks/exhaustive-deps
  const gate = useModelsGate();
  // Edit, or the result's Redo: the line about the work, and then why it failed, is below the button pressed last.
  const [at, setAt] = useState<"edit" | "redo">("edit");
  const attempt = useRef<Attempt | null>(null);
  const [job, setJob] = useJob((done) => {
    if (done.state === "failed") attempt.current?.fail(done.error);
    else if (done.result) {
      setShown(done.result as KeyframeView); // the server keeps it in the place (a failed Redo leaves the earlier one)
      revealMade(done.id);
      onPlaced?.();
    }
  });
  // W86: a picture this panel's job made (an edit, a Redo, the bar's Remake) is brought into view: it is shown below the
  // panel's fields, often below the window's end. Again once it has loaded (its height is known then). A picture the
  // place shows otherwise (reopened, another tab) moves nothing.
  const figure = useRef<HTMLElement>(null);
  const reveal = useRef(false);
  const bringIntoView = () => figure.current?.scrollIntoView({ block: "nearest" });
  // #88: once per job, when its picture first shows: through its place (often before the job's poll says done; the
  // panel offers Redo and Use from then on, so nothing moves the page later) or with the job's end.
  const revealed = useRef<string | null>(null);
  const revealMade = (jobId: string) => {
    if (revealed.current === jobId) return;
    revealed.current = jobId;
    reveal.current = true; // brought into view (again once it has loaded)
    window.requestAnimationFrame(() => reveal.current && bringIntoView());
  };
  // The slot's Remake: followed from its first view, as an edit of this panel's own (a failure is said here).
  useEffect(() => {
    if (!remade) return;
    attempt.current = failures.begin("edit", editButton.current ?? document.body);
    setJob(remade);
  }, [remade?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  // An edit asked before the panel closed (this launch) may still run: the panel follows it again.
  const resumed = useRef<string | null>(null);
  useEffect(() => {
    if (!asked?.job || resumed.current === asked.job || job?.id === asked.job || remade?.id === asked.job) return;
    resumed.current = asked.job;
    fetchKeyframeJob(asked.job)
      .then((running) => {
        if (!jobFinished(running.state)) setJob(running);
      })
      .catch(() => undefined); // an earlier launch's job: nothing runs
  }, [asked?.job, setJob]); // eslint-disable-line react-hooks/exhaustive-deps
  const running = editRunning(job, shown); // #88: its picture shown, it is made (its line and the result never both)
  const madeHere = job !== null && !jobFinished(job.state) && !running; // its picture came through its place
  useEffect(() => {
    if (madeHere && job) revealMade(job.id);
  }, [madeHere, job?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  // Without its model, an edit only asks to download it: the app does that during a pause too.
  const waits = view?.edit.available !== false ? paused : null;
  const use = useUse(failures, onUse);
  const edit = async (from: "edit" | "redo", button: HTMLElement) => {
    const mine = failures.begin(from, button);
    attempt.current = mine;
    setAt(from);
    try {
      const located = chosen.base === "frame" && segment ? { segment, frame: Math.max(0, segmentFrame - 1) } : null;
      const next = await gate((download) =>
        postKeyframeEdit(chosen.base, description.trim(), chosen.keyframe, opening, download, located, beat),
      );
      if (next === null) return;
      if (isWaiting(next)) {
        mine.fail("Downloading the image model; edit again when it is ready.", true);
        return;
      }
      setJob(next);
    } catch (err) {
      mine.fail(errorText(err));
    }
  };
  const max = view?.max_description_chars ?? 500;
  // The slot sits in the new scene's form and in the direction bar's: Enter in its fields never sends those (Start
  // scene, Direct). In the description it makes the edit, as Edit does (nothing when Edit cannot be pressed).
  const editButton = useRef<HTMLButtonElement>(null);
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
          onChange={(e) => {
            typed.current = true;
            setDescription(e.target.value);
          }}
          onKeyDown={(e) => {
            if (e.key !== "Enter" || e.nativeEvent.isComposing) return;
            e.preventDefault();
            editButton.current?.click();
          }}
          data-testid={`${testId}-description`}
        />
        <button
          ref={editButton}
          type="button"
          className="secondary"
          disabled={running || !description.trim()}
          {...greyedOut(waits)}
          onClick={(e) => void edit("edit", e.currentTarget)}
          data-testid={`${testId}-edit-go`}
        >
          Edit
        </button>
      </div>
      {running && job && at === "edit" && <JobLine job={job} testId={testId} />}
      <FailureLine failures={failures} at="edit" testId={`${testId}-error`} paused={paused} />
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
              onKeyDown={(e) => e.key === "Enter" && e.preventDefault()} // never the surrounding form's
              data-testid={`${testId}-base-frame-number`}
            />
          </label>
        </div>
      )}
      <Tip id="keyframe-face" />
      {view && !view.edit.available && <p className="field-note">{view.edit.note}</p>}
      {shown && (
        <figure className="keyframe-result" ref={figure}>
          <img
            src={shown.url}
            alt="The edited picture"
            data-testid={`${testId}-result`}
            data-seed={shown.made.seed ?? ""}
            onLoad={() => {
              if (!reveal.current) return;
              reveal.current = false;
              bringIntoView();
            }}
          />
          <div className="keyframe-row">
            <button
              type="button"
              className="secondary"
              disabled={running}
              {...greyedOut(waits)}
              onClick={(e) => void edit("redo", e.currentTarget)}
              data-testid={`${testId}-redo`}
            >
              Redo
            </button>
            <button
              type="button"
              className="primary small"
              disabled={running}
              onClick={(e) => void use(e.currentTarget, async () => shown)}
              data-testid={`${testId}-use`}
            >
              Use
            </button>
          </div>
        </figure>
      )}
      {running && job && at === "redo" && <JobLine job={job} testId={testId} />}
      <FailureLine failures={failures} at="redo" testId={`${testId}-error`} paused={paused} />
      <FailureLine failures={failures} at="use" testId={`${testId}-error`} paused={paused} />
    </div>
  );
}

function GeneratePanel({ opening, onUse, failures, testId, paused, beat, place }: PanelProps & { place: EndPicturePlace | null }) {
  const [view, setView] = useStartView(paused);
  const [made, setMade] = useState<StartResultView | null>(null);
  const use = useUse(failures, onUse);
  const onResult = useCallback((r: StartResultView | null) => setMade(r), []);
  const { clear } = failures;
  useEffect(() => clear(), [made?.job_id, clear]); // a message about another picture
  // W86: the job keeps its picture in its place when it is made (``kept``); one made before (the place's unused result)
  // shows when the panel opens again. Use makes it the one in use.
  const last = view?.last ?? null;
  const fresh = last !== null && last.state === "done" && last.kept ? last.kept : null;
  const earlier = !beat && place?.result?.source === "generate" ? place.result : null;
  const kept = useMemo(() => {
    const picture = fresh ?? earlier;
    return picture ? generatedResult(picture, fresh ? last : null) : null;
  }, [fresh, earlier, last]);
  const picture = made?.kept ? [fresh, earlier].find((p) => p?.id === made.kept) ?? null : null;
  return (
    <div className="keyframe-generate">
      <StartImage active mode="generate" view={view} setView={setView} file={null} cast={[]} onResult={onResult} purpose={opening ? "opening-keyframe" : "keyframe"} paused={paused} kept={kept} beat={beat} />
      {picture && (
        <button
          type="button"
          className="primary small"
          onClick={(e) => void use(e.currentTarget, async () => picture)}
          data-testid={`${testId}-use`}
        >
          Use
        </button>
      )}
      <FailureLine failures={failures} at="use" testId={`${testId}-error`} paused={paused} />
    </div>
  );
}

function UploadPanel({ opening, onUse, failures, testId, paused, beat }: PanelProps) {
  const input = useRef<HTMLInputElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const [busy, setBusy] = useState(false);
  const upload = async (file: File | null) => {
    if (!file) return;
    setBusy(true);
    const attempt = failures.begin("upload", button.current);
    try {
      const prepared = await prepareImage(file, "start");
      if (prepared.error || !prepared.file) {
        attempt.fail(prepared.error ?? "That picture cannot be used.");
        return;
      }
      await onUse(await uploadKeyframe(prepared.file, opening !== null, beat));
    } catch (err) {
      attempt.fail(errorText(err));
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
      <button ref={button} type="button" className="secondary" disabled={busy} onClick={() => input.current?.click()}>
        {busy ? "Uploading…" : "Choose a picture"}
      </button>
      <span className="field-note">It is cut to the scene's shape like a starting image.</span>
      <FailureLine failures={failures} at="upload" testId={`${testId}-error`} paused={paused} />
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
  failures,
  testId,
  paused,
  beat,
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
  const attempt = useRef<Attempt | null>(null);
  const use = useUse(failures, onUse);
  const [job, setJob] = useJob((done) => {
    if (done.state === "failed") attempt.current?.fail(previewError(done));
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
  const startPreview = async (button: HTMLElement) => {
    const mine = failures.begin("preview", button);
    attempt.current = mine;
    try {
      const from = previewFrom?.from_keyframe ? { keyframe: previewFrom.from_keyframe, label: previewFrom.label } : null;
      setJob(await postKeyframePreview(text, direct, opening, from));
    } catch (err) {
      mine.fail(errorText(err));
    }
  };
  return (
    <div className="keyframe-frame">
      <div className="keyframe-row">
        <select
          value={picked}
          onChange={(e) => {
            setPicked(e.target.value);
            if (failures.shown?.at === "use") failures.clear(); // it was about a frame of another video
          }}
          aria-label="Pick a frame from"
          data-testid={`${testId}-segment`}
        >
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
          {...greyedOut(paused)}
          onClick={(e) => void startPreview(e.currentTarget)}
          data-testid={`${testId}-preview-go`}
        >
          {previewFrom?.approximate ? "Preview with the video model (approximate)" : "Preview with the video model"}
        </button>
      </div>
      {running && <JobLine job={job} testId={testId} />}
      <FailureLine failures={failures} at="preview" testId={`${testId}-error`} paused={paused} />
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
            <button
              type="button"
              className="primary small"
              onClick={(e) =>
                void use(e.currentTarget, () =>
                  postKeyframeFrame(current.id === "preview" ? { previewId: preview?.id } : { bundleId: current.id }, frame, beat),
                )
              }
              data-testid={`${testId}-use`}
            >
              Use this frame
            </button>
          </div>
          <FailureLine failures={failures} at="use" testId={`${testId}-error`} paused={paused} />
        </div>
      )}
    </div>
  );
}
