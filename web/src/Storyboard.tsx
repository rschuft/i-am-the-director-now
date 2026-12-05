// The storyboard panel (post-S13 W42, reworked in W44 around what the user is trying to do): plan and check the story
// cheaply in pictures, then spend video time once. A row of beat cards for the next new scene or the current scene;
// the last card is the box for the next beat ("What happens next?"), with the picture it starts from beside it.
// Confirming a beat's words (Enter) makes its end picture with the image model, through the director's "Ends on"
// description (shown, editable); the words are edited on the card itself. "Make the video (n beats)" is a separate,
// confirmed step that sends the beats into the direction queue in order; Stop and Retry stay the queue's controls.
// Secondary actions (other picture sources, Suggest the movement, duplicate, move, insert) sit under "More".
// W47s: uploading the user's own end picture is on the card itself (it was three levels deep, under More); a made
// beat's card redoes its segment (the History's own Redo form, here); after Stop or Make the video the next beat's box
// has the focus again.
// W53: the focus after a card's own actions lands on the next obvious control instead of the page: Try again and the
// picture history keep it on the card until the picture is made (then on Try again, or the other arrow); Delete puts it
// on Undo, in the deleted beat's place, and Undo back on the beat's Delete; a new take sent from the card's redo form
// on the next beat's box (as Make the video does), its Cancel on the card's Redo button. The redo form says once that
// the later segments are not rendered again (the panel's own copy of that line is gone).
// #151: what More's Duplicate, Earlier, Later and Use these words change is brought into the window, with the focus:
// the copy's words, the moved beat's button, the new words.

import { type KeyboardEvent, type ReactElement, useCallback, useEffect, useRef, useState } from "react";
import { prepareImage, type StateSnapshot } from "./api";
import { errorText, failed, PageError } from "./errorWords";
import { type KeyframesView, type KeyframeView, type SceneToBe, uploadKeyframe } from "./apiKeyframes";
import {
  addBeat,
  type BeatView,
  clearStoryboard,
  deleteBeat,
  duplicateBeat,
  fetchStoryboard,
  makePicture,
  moveBeat,
  patchBeat,
  putStoryboardStart,
  renderStoryboard,
  restoreBeat,
  type StoryboardScope,
  type StoryboardView,
  type Suggestion,
  suggestMovement,
} from "./apiStoryboard";
import { isWaiting } from "./downloadRules";
import type { FrameSourceLike } from "./keyframeRules";
import { KeyframeSlot } from "./KeyframeSlot";
import { useModelsGate } from "./ModelsGate";
import { greyedOut, usePauseRefusal } from "./PauseLine";
import { FailureLine, type Failures, useFailures } from "./Failure";
import { focusLost, type Reveal, testId, useFocusAfter } from "./focusAfter";
import { RedoForm } from "./Scenes";
import {
  beatActions,
  beatCount,
  beatLine,
  beatSlot,
  boardStatus,
  clearBlocked,
  composerBlocked,
  deleteBlocked,
  endNote,
  historyPlace,
  MAKE_PICTURE,
  MAKE_VIDEO,
  MAKE_VIDEO_FROM_HERE,
  makeVideoBlocked,
  makeVideoConfirm,
  REMAKE_TITLE,
  undoneToSend,
  makeVideoLabel,
  makeVideoReady,
  pausedNext,
  picturePending,
  REDO_SEGMENT,
  STORYBOARD_TITLE,
  UPLOAD_PICTURE,
  type VideoProgress,
} from "./storyboardRules";
import { redoBlocked } from "./takeRules";
import { Tip } from "./Tip";
import { PICKER_ACCEPT } from "./uploadSizing";

const POLL_MS = 400; // while an end picture is being made, the cards read again (the keyframe slot polls the same way)
const DOWNLOADING = "Downloading the image model: the end picture is made when it is ready.";

/** Enter confirms (Shift+Enter is a new line), Escape cancels. */
function confirmKeys(onConfirm: () => void, onCancel?: () => void) {
  return (event: KeyboardEvent<HTMLTextAreaElement | HTMLInputElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      onConfirm();
    } else if (event.key === "Escape" && onCancel) {
      event.preventDefault();
      onCancel();
    }
  };
}

export interface StoryboardPanelProps {
  scope: StoryboardScope;
  refreshKey: string; // the scene's revisions and queue: the cards read again when they change
  keyframes: KeyframesView | null | undefined;
  directorOn: boolean;
  segments: FrameSourceLike[];
  onClose: () => void;
  progress?: VideoProgress | null; // the video being made now (its revision and fill)
  // The new scene's storyboard: the seed panel's starting picture (used here) and its Make the video (the scene
  // starts with the seed panel's references and cast).
  seedPicture?: SceneToBe | null;
  onRenderNew?: (withoutUndone: boolean) => Promise<void>;
  onSent?: () => void; // the current scene's beats went into the queue (or a segment's redo did)
  // W47s: the scene's state (each segment's takes, for a made beat's Redo; W65b: where a failed beat's Retry is), and a
  // count the page bumps when the user pressed the queue's Stop: the next beat's box takes the focus back then.
  snapshot?: StateSnapshot | null;
  stopped?: number;
}

// ``told``: the caller says why it failed (it rejects); otherwise the panel does: below the card's buttons when ``from``
// says which card and button (Failure.tsx: the user sees it where they work, also in a long storyboard), else at the
// panel's end, below its own buttons.
interface From {
  at: string; // the card's place for it (FailureLine)
  button: HTMLElement | null; // what the user pressed (the card itself when the button goes away)
}
type Run = (call: () => Promise<StoryboardView | null | void>, told?: boolean, from?: From | null) => Promise<void>;

export function StoryboardPanel({ scope, refreshKey, keyframes, directorOn, segments, onClose, progress = null, seedPicture = null, onRenderNew, onSent, snapshot = null, stopped = 0 }: StoryboardPanelProps) {
  const [view, setView] = useState<StoryboardView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [confirming, setConfirming] = useState<{ from: BeatView | null } | null>(null);
  const [inserting, setInserting] = useState<string | null>(null); // the beat a new one goes after
  const [redoing, setRedoing] = useState<string | null>(null); // the made beat whose segment is being redone
  const [arrived, setArrived] = useState<Arrival | null>(null); // W53: the beat an Undo brings back (#151: or a copy) takes the focus
  const board = useRef<HTMLElement>(null);
  // W47s: the control the user just used went away (the queue's Stop, the confirmation's Make the video): the next
  // beat's box takes the focus back, the one obvious next action while drafting.
  const [sent, setSent] = useState(0);
  const refocus = stopped + sent;
  const gate = useModelsGate();
  // A read that started before a change answered may answer after it: it is dropped (the change's view is newer).
  const changes = useRef(0);
  const reload = useCallback(async () => {
    const seen = changes.current;
    try {
      const next = await fetchStoryboard(scope);
      if (seen === changes.current) setView(next);
    } catch (err) {
      setError(errorText(err));
    }
  }, [scope]);
  useEffect(() => {
    void reload();
  }, [reload, refreshKey]);
  // While an end picture is being made, read again until it is made (or failed).
  const pending = view?.beats.some(picturePending) ?? false;
  useEffect(() => {
    if (!pending) return;
    const timer = window.setTimeout(() => void reload(), POLL_MS);
    return () => window.clearTimeout(timer);
  }, [pending, view, reload]);
  // During a pause the words are kept and no end picture is asked for by itself: the card offers it afterwards.
  const paused = snapshot?.renders_paused ?? null;
  const failures = useFailures(paused); // a card's refusal, below its buttons
  const run: Run = async (call, told = false, from = null) => {
    setBusy(true);
    setError(null);
    const attempt = from ? failures.begin(from.at, from.button) : null;
    if (!from) failures.clear();
    changes.current += 1;
    try {
      const next = await call();
      changes.current += 1;
      if (next) setView(next);
    } catch (err) {
      void reload();
      if (told) throw err;
      if (attempt) attempt.fail(errorText(err));
      else setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };
  // The new scene's storyboard starts from the starting image chosen above: used at once when it has none yet.
  // W86: a kept starting picture (Fit / Generate) is the storyboard's starting picture already: nothing to send.
  const keptSeed = seedPicture?.startPicture ?? null;
  const seedReady = seedPicture !== null && keptSeed === null && (seedPicture.file !== null || seedPicture.startImage !== null);
  const usedSeed = useRef<unknown>(null);
  useEffect(() => {
    if (scope !== "new" || !view || view.start || !seedReady || !seedPicture) return;
    const identity = seedPicture.file ?? seedPicture.startImage;
    if (usedSeed.current === identity) return;
    usedSeed.current = identity;
    void run(() => putStoryboardStart(seedPicture));
  }, [scope, view, seedReady, seedPicture]); // eslint-disable-line react-hooks/exhaustive-deps
  const picture = async (beatId: string, end: string | null = null, again = false): Promise<StoryboardView | null> => {
    const next = await gate((download) => makePicture(scope, beatId, !directorOn, end, download, again, seedPicture?.cast ?? null));
    if (next === null) return null;
    if (isWaiting(next)) {
      setError(DOWNLOADING);
      return null;
    }
    return next;
  };
  usePauseRefusal(error, paused, () => setError(null));
  const addAndPicture = (text: string, after: string | null) =>
    run(async () => {
      const added = await addBeat(scope, text, null, after);
      if (paused !== null) return added;
      changes.current += 1;
      setView(added);
      const index = after === null ? added.beats.length - 1 : added.beats.findIndex((b) => b.id === after) + 1;
      return (await picture(added.beats[index].id)) ?? added;
    });
  // W86 (ruling C1): the user confirmed with the undone beats named: they go without their end picture.
  const sendVideo = (from: BeatView | null) =>
    run(async () => {
      setConfirming(null);
      const withoutUndone = view !== null && undoneToSend(view, from?.index ?? null).length > 0;
      if (scope === "new") {
        await onRenderNew?.(withoutUndone);
        return null;
      }
      const next = await gate((download) => renderStoryboard(from?.id ?? null, !directorOn, download, withoutUndone), { declineSends: true });
      if (next === null || isWaiting(next)) return null;
      onSent?.();
      setSent((n) => n + 1);
      return next;
    });
  // The current beat ids, so a redo whose beat went away closes.
  const redoBeat = redoing === null ? null : (view?.beats.find((b) => b.id === redoing) ?? null);
  const redoSlot = redoBeat ? beatSlot(redoBeat, snapshot?.takes) : null;
  if (!view) {
    return (
      <section className="storyboard" data-testid="storyboard" data-scope={scope}>
        <p className="field-note">{error ?? "Loading the storyboard…"}</p>
      </section>
    );
  }
  const full = view.beats.length >= view.max_beats;
  const blocked = makeVideoBlocked(view, paused);
  const ready = makeVideoReady(view, paused);
  const status = boardStatus(view, snapshot);
  const cards: ReactElement[] = [];
  const undo = (id: string) => setArrived({ beat: id, focus: [testId("beat-delete"), testId("beat-text")] });
  // #151: the copy sits right after its beat, below that beat's open More, often below the window: it is brought in,
  // and its words (what a copy is made to change) take the focus.
  const copied = (id: string) => setArrived({ beat: id, focus: [testId("beat-text"), testId("beat-delete")], reveal: "container" });
  view.beats.forEach((beat, i) => {
    if (view.deleted && view.deleted.index === i + 1) cards.push(<UndoCard key={`undo-${view.deleted.id}`} view={view} busy={busy} run={run} scope={scope} onUndo={undo} failures={failures} paused={paused} />);
    cards.push(
      <BeatCard
        key={beat.id}
        view={view}
        beat={beat}
        i={i}
        scope={scope}
        full={full}
        busy={busy}
        run={run}
        picture={picture}
        directorOn={directorOn}
        keyframes={keyframes}
        segments={segments}
        seedCast={seedPicture?.cast ?? null}
        progress={progress}
        snapshot={snapshot}
        redoing={redoing === beat.id}
        arrived={arrived?.beat === beat.id ? arrived : null}
        failures={failures}
        onCopied={copied}
        onRedo={() => setRedoing((open) => (open === beat.id ? null : beat.id))}
        onInsert={() => setInserting(beat.id)}
        onVideoFrom={() => setConfirming({ from: beat })}
        onPlaced={() => void reload()}
      />,
    );
    if (inserting === beat.id) {
      cards.push(
        <Composer
          key={`insert-${beat.id}`}
          view={view}
          after={beat}
          paused={paused}
          onConfirm={(text) => {
            setInserting(null);
            void addAndPicture(text, beat.id);
          }}
          onCancel={() => setInserting(null)}
        />,
      );
    }
  });
  if (view.deleted && view.deleted.index > view.beats.length) cards.push(<UndoCard key={`undo-${view.deleted.id}`} view={view} busy={busy} run={run} scope={scope} onUndo={undo} failures={failures} paused={paused} />);
  return (
    <section className="storyboard" data-testid="storyboard" data-scope={scope} ref={board}>
      <div className="storyboard-head">
        <h3>{scope === "new" ? `${STORYBOARD_TITLE} for the new scene` : STORYBOARD_TITLE}</h3>
        <span className="field-note" data-testid="storyboard-count">
          {beatCount(view)}
        </span>
        <button type="button" className="link" onClick={onClose} data-testid="storyboard-close">
          Close
        </button>
      </div>
      <Tip id="storyboard-keyframes-first" />
      <ol className="beat-cards" data-testid="beat-cards">
        {scope === "new" && (
          <StartCard
            view={view}
            changed={seedReady && seedPicture !== null && (seedPicture.file ?? seedPicture.startImage) !== usedSeed.current}
            busy={busy}
            onUse={() => {
              if (!seedPicture) return;
              usedSeed.current = seedPicture.file ?? seedPicture.startImage;
              void run(() => putStoryboardStart(seedPicture));
            }}
          />
        )}
        {cards}
        {inserting === null && <Composer view={view} after={null} focus={refocus} paused={paused} onConfirm={(text) => void addAndPicture(text, null)} />}
      </ol>
      {redoBeat && redoSlot && (
        <div className="storyboard-redo" data-testid="storyboard-redo">
          <p className="storyboard-redo-title">
            <strong>
              {REDO_SEGMENT} {redoSlot.position}
            </strong>{" "}
            <span className="field-note">(beat {redoBeat.index})</span>
          </p>
          <RedoForm
            key={redoSlot.slot}
            slot={redoSlot}
            snapshot={snapshot}
            instruction={redoSlot.takes.find((t) => t.active)?.instruction ?? redoBeat.text}
            onCancel={() => {
              // W53: back to the card's Redo button (it stays on screen), where the form was opened.
              board.current?.querySelector<HTMLButtonElement>(`[data-beat="${redoBeat.id}"] ${testId("beat-redo")}`)?.focus({ preventScroll: true });
              setRedoing(null);
            }}
            onDone={() => {
              setRedoing(null);
              onSent?.();
              setSent((n) => n + 1); // W53: the form is gone (the card's Redo waits for the take): the next beat's box
            }}
          />
        </div>
      )}
      {status && (
        <p className="field-note storyboard-status" role="status" data-testid="storyboard-status">
          {status}
        </p>
      )}
      {confirming ? (
        <div className="storyboard-confirm" role="group" aria-label="Make the video" data-testid="storyboard-confirm">
          {paused === null && <span>{makeVideoConfirm(view, confirming.from?.index ?? null)}</span>}
          <button
            type="button"
            className="primary"
            disabled={busy || paused !== null}
            title={paused === null ? undefined : pausedNext(paused)}
            onClick={() => void sendVideo(confirming.from)}
            data-testid="storyboard-confirm-go"
          >
            {MAKE_VIDEO}
          </button>
          <button type="button" className="secondary" onClick={() => setConfirming(null)} data-testid="storyboard-confirm-cancel">
            Not yet
          </button>
        </div>
      ) : (
        <div className="storyboard-actions">
          <button
            type="button"
            className={ready ? "primary" : "secondary"}
            disabled={busy || blocked !== null}
            onClick={() => setConfirming({ from: null })}
            data-testid="storyboard-render-all"
            title={blocked ?? "Sends the beats to the video model, in order (you confirm first)"}
          >
            {makeVideoLabel(view)}
          </button>
          {blocked && paused === null && view.beats.length > 0 && !status && (
            <span className="field-note" data-testid="storyboard-blocked">
              {blocked}
            </span>
          )}
          <button
            type="button"
            className="link storyboard-clear"
            disabled={busy || view.sent || (view.beats.length === 0 && !view.start)}
            title={clearBlocked(view) ?? undefined}
            onClick={() => run(() => clearStoryboard(scope))}
            data-testid="storyboard-clear"
          >
            Clear the storyboard
          </button>
        </div>
      )}
      {error && (
        <p className="field-error" data-testid="storyboard-error">
          {error}
        </p>
      )}
    </section>
  );
}

/** The new scene's starting picture: the image chosen above, used at once; "Use the picture above instead" only when
 * another image was chosen there since. */
function StartCard({ view, changed, busy, onUse }: { view: StoryboardView; changed: boolean; busy: boolean; onUse: () => void }) {
  return (
    <li className="beat-card beat-start" data-testid="storyboard-start">
      {view.start ? (
        <img className="beat-thumb" src={view.start.url} alt="The starting picture" data-testid="storyboard-start-thumb" />
      ) : (
        <div className="beat-thumb beat-thumb-empty" aria-hidden="true">
          No picture
        </div>
      )}
      <div className="beat-head">
        <strong>Starting picture</strong>
      </div>
      <p className="field-note beat-line">
        {view.start
          ? view.start.other_size
            ? `${view.start.width}x${view.start.height}: not the next scene's size. Use the picture above again.`
            : "Beat 1 starts from it."
          : "Choose a starting image above: it is used here."}
      </p>
      {view.start && changed && (
        <div className="beat-actions">
          <button type="button" className="secondary small" disabled={busy} onClick={onUse} data-testid="storyboard-use-start">
            Use the picture above instead
          </button>
        </div>
      )}
    </li>
  );
}

function UndoCard({ view, busy, run, scope, onUndo, failures, paused }: { view: StoryboardView; busy: boolean; run: Run; scope: StoryboardScope; onUndo: (id: string) => void; failures: Failures; paused: string | null }) {
  const deleted = view.deleted;
  const button = useRef<HTMLButtonElement>(null);
  // W53: the deleted beat's Delete went away with it: Undo, in its place, takes the focus (no scroll).
  useEffect(() => {
    if (focusLost()) button.current?.focus({ preventScroll: true });
  }, []);
  if (!deleted) return null;
  return (
    <li className="beat-card beat-undo" data-testid="beat-deleted">
      <p className="field-note">Beat {deleted.index} deleted.</p>
      <button
        type="button"
        className="secondary small"
        ref={button}
        disabled={busy}
        onClick={(e) => {
          onUndo(deleted.id);
          void run(() => restoreBeat(scope, deleted.id), false, { at: `undo-${deleted.id}`, button: e.currentTarget });
        }}
        data-testid="beat-undo"
      >
        Undo
      </button>
      <FailureLine failures={failures} at={`undo-${deleted.id}`} testId="beat-error" paused={paused} />
    </li>
  );
}

/** The box for a new beat: what happens next, beside the picture it starts from (Enter makes the beat and its end
 * picture). ``after``: a beat inserted after that one; null: at the end. */
function Composer({ view, after, focus = 0, paused, onConfirm, onCancel }: { view: StoryboardView; after: BeatView | null; focus?: number; paused: string | null; onConfirm: (text: string) => void; onCancel?: () => void }) {
  const [text, setText] = useState("");
  const box = useRef<HTMLTextAreaElement>(null);
  const blocked = composerBlocked(view);
  const starts = after ? (after.keyframe ? { label: `beat ${after.index}'s end picture`, url: after.keyframe.url } : after.starts_from) : view.next_starts_from;
  const number = after ? after.index + 1 : view.beats.length + 1;
  // The first time the box can be used (the panel opened, the new scene's starting picture set), and when the beats
  // change while the focus is nowhere (an inserted beat's box closed): writing the next beat is the next action.
  // W53: a Delete or an Undo keeps the focus on its own card.
  const usable = useRef(false);
  useEffect(() => {
    if (blocked || (usable.current && !focusLost())) return;
    usable.current = true;
    box.current?.focus();
  }, [blocked, view.beats.length]);
  // W47s: after Stop or Make the video (the control the user used is gone) the box takes the focus back, where it is on
  // the page (no scroll): writing the next beat is the next action.
  useEffect(() => {
    if (focus > 0 && !blocked) box.current?.focus({ preventScroll: true });
  }, [focus]); // eslint-disable-line react-hooks/exhaustive-deps
  // Not held back while another change is on its way: the next beat can be typed and confirmed at once (the server
  // adds beats in the order they arrive; each picture waits for the one before it).
  const confirm = () => {
    const words = text.trim();
    if (!words || blocked) return;
    setText("");
    onConfirm(words);
  };
  const testId = after ? "beat-insert" : "beat-new";
  return (
    <li className="beat-card beat-compose" data-testid={testId}>
      <div className="beat-starts">
        {starts.url ? <img className="beat-starts-thumb" src={starts.url} alt="" aria-hidden="true" /> : null}
        <span className="field-note" data-testid={`${testId}-starts`}>
          {starts.label ? `Beat ${number} starts from ${starts.label}.` : `Beat ${number}`}
        </span>
      </div>
      <textarea
        ref={box}
        className="beat-input"
        rows={3}
        maxLength={2000}
        value={text}
        disabled={blocked !== null}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={confirmKeys(confirm, onCancel)}
        placeholder={number === 1 ? "What happens first? Describe the movement…" : "What happens next? Describe the movement…"}
        aria-label={`What happens in beat ${number}`}
        data-testid={`${testId}-input`}
      />
      {blocked ? (
        <p className="field-note beat-line" data-testid={`${testId}-blocked`}>
          {blocked}
        </p>
      ) : (
        <div className="beat-actions">
          <button type="button" className="secondary small" disabled={!text.trim()} onClick={confirm} data-testid={`${testId}-add`} title={paused === null ? "Adds the beat and makes its end picture (Enter)" : "Adds the beat (Enter)"}>
            Add beat
          </button>
          {onCancel && (
            <button type="button" className="link" onClick={onCancel}>
              Cancel
            </button>
          )}
        </div>
      )}
      {!blocked && number === 1 && <Tip id="storyboard-one-movement" />}
    </li>
  );
}

interface BeatCardProps {
  view: StoryboardView;
  beat: BeatView;
  i: number;
  scope: StoryboardScope;
  full: boolean;
  busy: boolean;
  run: Run;
  picture: (beatId: string, end?: string | null, again?: boolean) => Promise<StoryboardView | null>;
  directorOn: boolean;
  keyframes: KeyframesView | null | undefined;
  segments: FrameSourceLike[];
  seedCast: string[] | null; // #28: the next new scene's storyboard: the actors chosen in the seed panel
  progress: VideoProgress | null;
  snapshot: StateSnapshot | null;
  redoing: boolean;
  arrived: Arrival | null; // W53: an Undo brought this beat back (#151: or it is a new copy): it takes the focus
  failures: Failures; // the panel's: a refusal of this card's action is shown below its buttons
  onCopied: (id: string) => void; // #151: Duplicate made the beat ``id``
  onRedo: () => void;
  onInsert: () => void;
  onVideoFrom: () => void;
  onPlaced: () => void; // W86: a picture asked from the card joined its pictures: the panel reads them again
}

/** A beat that came into the storyboard (an Undo, a copy): once its card shows, the first of ``focus`` takes the focus,
 * when the focus has nowhere else to be; ``reveal``: the card is brought into the window first. */
interface Arrival {
  beat: string;
  focus: string[];
  reveal?: Reveal;
}

// W53: where the focus goes once a card's picture action is done (its button is gone while the picture is made).
const AFTER_PICTURE = [testId("beat-retry"), testId("beat-make"), testId("beat-remake")];
const EARLIER = testId("beat-history-earlier");
const LATER = testId("beat-history-later");
// #151: a moved beat keeps the focus on the button that moved it (the other one once it is first or last).
const MOVE_EARLIER = testId("beat-earlier");
const MOVE_LATER = testId("beat-later");

/** #151: what the card's More hands back to the card, to put the focus (and the window) on a change's result. */
interface AfterMore {
  moving: (delta: -1 | 1) => void; // Earlier or Later was pressed
  wordsUsed: () => void; // the suggested words were taken
}

function BeatCard({ view, beat, i, scope, full, busy, run, picture, directorOn, keyframes, segments, seedCast, progress, snapshot, redoing, arrived, failures, onCopied, onRedo, onInsert, onVideoFrom, onPlaced }: BeatCardProps) {
  const can = beatActions(view.beats, i, scope, full);
  const slot = beat.state === "done" ? beatSlot(beat, snapshot?.takes) : null;
  const redoReason = slot ? redoBlocked(snapshot, slot) : null;
  const deleteReason = deleteBlocked(beat);
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(beat.text);
  const [editingEnd, setEditingEnd] = useState(false);
  const [end, setEnd] = useState(beat.end?.text ?? "");
  const [more, setMore] = useState(false);
  const wordsBox = useRef<HTMLTextAreaElement>(null);
  const { container, hold } = useFocusAfter<HTMLLIElement>();
  useEffect(() => {
    if (arrived && focusLost()) hold(arrived.focus, true, undefined, arrived.reveal);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  // #151: the move button is greyed out while the beat moves, and the card itself is moved (Chrome's scroll anchoring
  // can then scroll the page away from it): the card is brought back into the window. The suggested words show at the
  // top of the card, far above the button that took them when More is open: they are brought in and take the focus.
  const afterMore: AfterMore = {
    moving: (delta) => hold(delta < 0 ? [MOVE_EARLIER, MOVE_LATER] : [MOVE_LATER, MOVE_EARLIER], false, undefined, "container"),
    wordsUsed: () => hold([testId("beat-text")], false, undefined, "control"),
  };
  // Where a refusal of this card's action is shown: below its buttons. ``button``: the one pressed; a button that goes
  // away with the action (Save, Make the end picture of an edited Ends on) leaves the card itself.
  const from = (button?: HTMLElement | null): From => ({ at: beat.id, button: button ?? container.current });
  useEffect(() => {
    const el = wordsBox.current;
    if (!editing || !el) return;
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length); // the caret at the end, to go on writing
  }, [editing]);
  const pending = picturePending(beat);
  const line = beatLine(beat, view, progress, snapshot);
  const paused = snapshot?.renders_paused ?? null;
  const noPicture = paused ? pausedNext(paused) : undefined; // why an end picture cannot be made now
  const pictureNow = can.picture && paused === null;
  const note = pending ? null : endNote(beat); // a new "Ends on" may be on its way
  const place = historyPlace(beat);
  const saveWords = () => {
    const words = text.trim();
    setEditing(false);
    if (!words || words === beat.text.trim()) return;
    void run(async () => {
      const next = await patchBeat(scope, beat.id, { text: words });
      // A beat not sent yet gets a new "Ends on" and end picture for its new words; a waiting one keeps its picture.
      // During a pause the app would refuse the picture: the card offers it afterwards.
      return pictureNow ? ((await picture(beat.id)) ?? next) : next;
    }, false, from());
  };
  const saveEnd = () => {
    if (paused !== null) return; // they are kept with their picture only: they stay in the box until it can be made
    const words = end.trim();
    setEditingEnd(false);
    if (!words || words === beat.end?.text) return;
    void run(() => picture(beat.id, words), false, from());
  };
  const step = (delta: -1 | 1, button: HTMLElement) => {
    const at = beat.pictures.findIndex((p) => p.current);
    const target = beat.pictures[at + delta];
    if (!target) return;
    hold(delta < 0 ? [EARLIER, LATER] : [LATER, EARLIER]); // the same arrow, or the other one at the end
    void run(() => patchBeat(scope, beat.id, { keyframe: target.id }), false, from(button));
  };
  const current = beat.keyframe;
  return (
    <li ref={container} tabIndex={-1} className={`beat-card beat-${beat.state}${pending ? " beat-making" : ""}`} data-testid="beat-card" data-beat={beat.id} data-state={beat.state} data-index={beat.index} data-picture={beat.picture?.state ?? ""}>
      <div className="beat-picture">
        {current ? (
          <img className="beat-thumb" src={current.url} alt={`Beat ${beat.index}'s end picture`} data-testid="beat-thumb" />
        ) : (
          <div className="beat-thumb beat-thumb-empty" aria-hidden="true">
            {pending ? "Making…" : "No end picture"}
          </div>
        )}
        {place && (
          <div className="beat-history" data-testid="beat-history">
            <button type="button" className="secondary small" disabled={busy || place.at <= 1 || !can.picture} onClick={(e) => step(-1, e.currentTarget)} aria-label="The earlier end picture" data-testid="beat-history-earlier">
              ‹
            </button>
            <span className="field-note">
              Picture {place.at} of {place.of}
            </span>
            <button type="button" className="secondary small" disabled={busy || place.at >= place.of || !can.picture} onClick={(e) => step(1, e.currentTarget)} aria-label="The later end picture" data-testid="beat-history-later">
              ›
            </button>
          </div>
        )}
      </div>
      <div className="beat-head">
        <strong>
          Beat {beat.index}
          {beat.opening ? " · opening" : ""}
        </strong>
      </div>
      {editing ? (
        <div className="beat-edit-words">
          <textarea
            className="beat-input"
            rows={3}
            maxLength={2000}
            value={text}
            ref={wordsBox}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={confirmKeys(saveWords, () => {
              setText(beat.text);
              setEditing(false);
            })}
            aria-label={`What happens in beat ${beat.index}`}
            data-testid="beat-input"
          />
          <div className="beat-actions">
            <button type="button" className="primary small" onClick={saveWords} data-testid="beat-save">
              {pictureNow ? "Save and make the end picture" : "Save"}
            </button>
            <button
              type="button"
              className="link"
              onClick={() => {
                setText(beat.text);
                setEditing(false);
              }}
            >
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <button
          type="button"
          className="beat-text"
          disabled={!can.edit || busy}
          onClick={() => {
            setText(beat.text);
            setEditing(true);
          }}
          title={can.edit ? "Click to change the words" : undefined}
          data-testid="beat-text"
        >
          {beat.text.trim() || <em>No words yet: click to write what happens</em>}
        </button>
      )}
      {beat.end && (
        <div className="beat-end" data-testid="beat-end" data-origin={beat.end.origin}>
          {editingEnd ? (
            <>
              <input
                type="text"
                className="beat-end-input"
                value={end}
                maxLength={500}
                autoFocus
                onChange={(e) => setEnd(e.target.value)}
                onKeyDown={confirmKeys(saveEnd, () => {
                  setEnd(beat.end?.text ?? "");
                  setEditingEnd(false);
                })}
                aria-label={`What beat ${beat.index}'s end picture shows`}
                data-testid="beat-end-input"
              />
              <button type="button" className="primary small" {...greyedOut(paused)} onClick={saveEnd} data-testid="beat-end-save">
                {MAKE_PICTURE}
              </button>
            </>
          ) : (
            <p className="beat-line">
              <span className="field-note">Ends on:</span> <span data-testid="beat-end-text">{beat.end.text}</span>{" "}
              {can.picture && !pending && (
                <button
                  type="button"
                  className="link"
                  disabled={busy}
                  onClick={() => {
                    setEnd(beat.end?.text ?? "");
                    setEditingEnd(true);
                  }}
                  data-testid="beat-end-edit"
                >
                  Edit
                </button>
              )}
            </p>
          )}
          {note && (
            <p className="field-note beat-line" data-testid="beat-end-note">
              {note}
            </p>
          )}
        </div>
      )}
      {line && (
        <p className={`beat-line ${line.tone === "error" ? "field-error" : "field-note"}`} role={line.tone === "busy" ? "status" : undefined} data-testid="beat-status">
          {line.text}
        </p>
      )}
      <div className="beat-actions">
        {line?.action === "remake" && can.picture && (
          <>
            <button
              type="button"
              className="secondary small"
              disabled={busy || paused !== null}
              onClick={(e) => {
                hold(AFTER_PICTURE);
                void run(() => picture(beat.id, null, true), false, from(e.currentTarget));
              }}
              data-testid="beat-remake"
              title={noPicture}
            >
              Remake
            </button>
            <button
              type="button"
              className="link"
              disabled={busy}
              onClick={(e) => {
                hold(AFTER_PICTURE);
                void run(() => patchBeat(scope, beat.id, { keep_picture: true }), false, from(e.currentTarget));
              }}
              data-testid="beat-keep"
            >
              Keep it
            </button>
          </>
        )}
        {line?.action === "undone" && can.picture && beat.text.trim() && (
          <button
            type="button"
            className="secondary small"
            disabled={busy || paused !== null}
            onClick={(e) => {
              hold(AFTER_PICTURE);
              void run(() => picture(beat.id, null, true), false, from(e.currentTarget));
            }}
            data-testid="beat-remake"
            title={noPicture ?? REMAKE_TITLE}
          >
            Remake
          </button>
        )}
        {(line?.action === "make" || line?.action === "retry") && can.picture && beat.text.trim() && (
          <button
            type="button"
            className="secondary small"
            disabled={busy || paused !== null}
            onClick={(e) => {
              hold(AFTER_PICTURE);
              void run(() => picture(beat.id, null, line.action === "retry"), false, from(e.currentTarget));
            }}
            data-testid="beat-make"
            title={noPicture}
          >
            {line.action === "retry" ? "Try again" : MAKE_PICTURE}
          </button>
        )}
        {current && can.picture && !pending && line?.action === undefined && (
          <button
            type="button"
            className="secondary small"
            disabled={busy || paused !== null}
            onClick={(e) => {
              hold(AFTER_PICTURE);
              void run(() => picture(beat.id, null, true), false, from(e.currentTarget));
            }}
            data-testid="beat-retry"
            title={noPicture ?? "Another end picture from the same Ends on (a new seed)"}
          >
            Try again
          </button>
        )}
        {slot && (
          <button
            type="button"
            className="secondary small"
            disabled={busy || redoReason !== null}
            aria-expanded={redoing}
            onClick={onRedo}
            data-testid="beat-redo"
            title={redoReason ?? "A new take of this beat's segment, made by the video model (you confirm the words first)"}
          >
            {REDO_SEGMENT} {slot.position}
          </button>
        )}
        {can.picture && !pending && <UploadLink scope={scope} beat={beat} busy={busy} run={run} at={beat.id} />}
        <button type="button" className="link" disabled={busy || !can.remove} onClick={(e) => run(() => deleteBeat(scope, beat.id), false, from(e.currentTarget))} data-testid="beat-delete" title={deleteReason ?? (beat.state === "queued" ? "Also takes it out of the video queue" : undefined)}>
          Delete
        </button>
        <button type="button" className="link" aria-expanded={more} onClick={() => setMore((m) => !m)} data-testid="beat-more">
          {more ? "Less" : "More"}
        </button>
      </div>
      <FailureLine failures={failures} at={beat.id} testId="beat-error" paused={paused} />
      {more && (
        <BeatMore
          view={view}
          beat={beat}
          scope={scope}
          can={can}
          busy={busy}
          run={run}
          directorOn={directorOn}
          keyframes={keyframes}
          segments={segments}
          seedCast={seedCast}
          onInsert={() => {
            setMore(false);
            onInsert();
          }}
          onVideoFrom={onVideoFrom}
          onPlaced={onPlaced}
          onCopied={onCopied}
          after={afterMore}
          paused={paused}
          failures={failures}
        />
      )}
    </li>
  );
}

/** W47s: the user's own picture as the beat's end picture, from the card (one click to the file dialog). It is cut to the
 * scene's shape like a starting image and joins the beat's picture history, as the other sources do. */
function UploadLink({ scope, beat, busy, run, at }: { scope: StoryboardScope; beat: BeatView; busy: boolean; run: Run; at: string }) {
  const input = useRef<HTMLInputElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const [uploading, setUploading] = useState(false);
  const upload = (file: File | null) => {
    if (!file) return;
    setUploading(true);
    void run(async () => {
      try {
        const prepared = await prepareImage(file, "start");
        if (prepared.error || !prepared.file) throw new PageError(prepared.error ?? "That picture cannot be used.");
        const made = await uploadKeyframe(prepared.file, scope === "new", beat.id); // W86: it joins the beat's pictures
        return await patchBeat(scope, beat.id, { keyframe: made.id });
      } finally {
        setUploading(false);
        if (input.current) input.current.value = "";
      }
    }, false, { at, button: button.current });
  };
  return (
    <>
      <input
        ref={input}
        type="file"
        accept={PICKER_ACCEPT}
        className="visually-hidden"
        onChange={(e) => upload(e.target.files?.[0] ?? null)}
        data-testid="beat-upload-file"
        tabIndex={-1}
        aria-hidden="true"
      />
      <button
        ref={button}
        type="button"
        className="link"
        disabled={busy || uploading}
        onClick={() => input.current?.click()}
        data-testid="beat-upload"
        title={`Your own picture as beat ${beat.index}'s end picture (cut to the scene's shape)`}
      >
        {uploading ? "Uploading…" : UPLOAD_PICTURE}
      </button>
    </>
  );
}

function BeatMore({
  view,
  beat,
  scope,
  can,
  busy,
  run,
  directorOn,
  keyframes,
  segments,
  seedCast,
  onInsert,
  onVideoFrom,
  onPlaced,
  onCopied,
  after,
  paused,
  failures,
}: {
  view: StoryboardView;
  beat: BeatView;
  scope: StoryboardScope;
  can: ReturnType<typeof beatActions>;
  busy: boolean;
  run: Run;
  directorOn: boolean;
  keyframes: KeyframesView | null | undefined;
  segments: FrameSourceLike[];
  seedCast: string[] | null;
  onInsert: () => void;
  onVideoFrom: () => void;
  onPlaced: () => void;
  onCopied: (id: string) => void;
  after: AfterMore;
  paused: string | null;
  failures: Failures;
}) {
  const [suggesting, setSuggesting] = useState(false);
  const at = `${beat.id}-more`; // a refusal of an action here, below these buttons
  const from = (button: HTMLElement): From => ({ at, button });
  const [suggestion, setSuggestion] = useState<Suggestion | null>(null);
  const [error, setError] = useState<string | null>(null);
  const opening: SceneToBe | null = scope === "new" ? { file: null, frame: null, startImage: null, cast: seedCast ?? [] } : null;
  // #151: the copy is made right after this beat (the server's place for it): it is told by that place in the answer.
  const duplicate = (button: HTMLElement) =>
    run(async () => {
      const next = await duplicateBeat(scope, beat.id);
      const copy = next.beats[next.beats.findIndex((b) => b.id === beat.id) + 1];
      if (copy) onCopied(copy.id);
      return next;
    }, false, from(button));
  const move = (delta: -1 | 1, button: HTMLElement) => {
    after.moving(delta);
    void run(() => moveBeat(scope, beat.id, delta), false, from(button));
  };
  const suggest = async () => {
    setSuggesting(true);
    setError(null);
    setSuggestion(null);
    try {
      setSuggestion(await suggestMovement(scope, beat.id));
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSuggesting(false);
    }
  };
  return (
    <div className="beat-more" data-testid="beat-more-panel">
      <Tip id="storyboard-length" />
      <div className="beat-actions">
        <button type="button" className="secondary small" disabled={busy || !can.duplicate} onClick={(e) => void duplicate(e.currentTarget)} data-testid="beat-duplicate">
          Duplicate
        </button>
        <button type="button" className="secondary small" disabled={busy || view.beats.length >= view.max_beats} onClick={onInsert} data-testid="beat-insert-after">
          Insert a beat after
        </button>
        <button type="button" className="secondary small" disabled={busy || !can.earlier} onClick={(e) => move(-1, e.currentTarget)} aria-label="Move earlier" data-testid="beat-earlier">
          ← Earlier
        </button>
        <button type="button" className="secondary small" disabled={busy || !can.later} onClick={(e) => move(1, e.currentTarget)} aria-label="Move later" data-testid="beat-later">
          Later →
        </button>
        {scope === "scene" && (
          <button
            type="button"
            className="secondary small"
            disabled={busy || paused !== null || !can.renderFromHere}
            onClick={onVideoFrom}
            data-testid="beat-render-from"
            title={paused ? pausedNext(paused) : beat.state === "done" ? "Makes this beat's video and the later ones again, as new segments after the scene's last one" : "Sends this beat and the later ones to the video model, in order"}
          >
            {MAKE_VIDEO_FROM_HERE}
          </button>
        )}
      </div>
      <FailureLine failures={failures} at={at} testId="beat-error" paused={paused} />
      {can.picture && (
        <>
          <p className="field-note beat-line">Another way to set the end picture:</p>
          <KeyframeSlot
            value={beat.keyframe}
            onChange={(next: KeyframeView | null) => run(() => patchBeat(scope, beat.id, { keyframe: next?.id ?? null }), true)}
            disabled={busy}
            view={keyframes}
            opening={opening}
            text={beat.text}
            direct={!directorOn}
            segments={segments}
            testId="beat-keyframe"
            paused={paused}
            sources={beat.edit_sources}
            defaultSource={beat.edit_default}
            previewFrom={beat.preview_from}
            beat={beat.id}
            onPlaced={onPlaced}
          />
        </>
      )}
      {view.suggest && can.edit && (
        <div className="beat-suggest">
          <button
            type="button"
            className="secondary small"
            disabled={suggesting || busy || !beat.keyframe}
            onClick={() => void suggest()}
            title={beat.keyframe ? "The director proposes movement words from the picture before this beat to its end picture" : "Make the end picture first"}
            data-testid="beat-suggest"
          >
            {suggesting ? "The director is looking…" : "Suggest the movement"}
          </button>
          {suggestion && (
            <div className="beat-suggestion" data-testid="beat-suggestion">
              {suggestion.text ? (
                <>
                  <p>
                    <span className="field-note">From {suggestion.from} to this end picture:</span> {suggestion.text}
                  </p>
                  <button
                    type="button"
                    className="secondary small"
                    onClick={(e) => {
                      const words = suggestion.text ?? "";
                      const pressed = e.currentTarget.closest<HTMLElement>(".beat-more") ?? e.currentTarget; // it goes
                      after.wordsUsed();
                      setSuggestion(null);
                      void run(() => patchBeat(scope, beat.id, { text: words }), false, from(pressed)); // the picture stays: the words lead to it
                    }}
                    data-testid="beat-suggestion-use"
                  >
                    Use these words
                  </button>
                  <button type="button" className="link" onClick={() => setSuggestion(null)}>
                    Dismiss
                  </button>
                </>
              ) : (
                <p className="field-note" data-testid="beat-suggestion-none">
                  {failed("No suggestion this time", suggestion.failure, "")} Ask again, or write the words yourself.
                </p>
              )}
            </div>
          )}
        </div>
      )}
      {error && <p className="field-error">{error}</p>}
    </div>
  );
}
