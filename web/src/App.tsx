// The single page: widescreen player, direction input underneath, small status with the render
// progress, collapsed history, and a Settings window (prompts and the render size).
// No model screen, no chat, no inference knobs.
//
// The timeline: the scene list opens another scene in the same player (its own playback state; the scene being
// directed keeps receiving its segments meanwhile), the history shows this scene or every scene, and the player bar
// exports the scene on screen. W83 (ADR 0032): the scene on screen can be continued (made the one being directed): a
// confirmation first, only when something stops or changes; every open page then shows that scene.

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type Dispatch,
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
  type SetStateAction,
} from "react";
import {
  clearQueue,
  fetchContinue,
  fetchScene,
  postContinue,
  postScene,
  postSeed,
  postStartAgain,
  fetchPageRules,
  prepareImage,
  removeQueued,
  retryDirection,
  type DeleteReport,
  type DraftReference,
  type KeyframesView,
  type QueueClearReason,
  type QueueView,
  type QueueWait,
  type ContinueView,
  type StartAgainBoard,
  type SceneDetail,
  type StateSnapshot,
  type StorageReport,
} from "./api";
import {
  type ClearShown,
  clearedCurrent,
  clearedText,
  countText,
  ENTRY_STATE_TEXT,
  entryPart,
  entryState,
  entryText,
  freshCleared,
  sceneMark,
  fullText,
  heldText,
  queueHasWork,
  stopHasWork,
  queuedNote,
  submittedNote,
} from "./queueRules";
import { type DeleteAsk, DeleteContext, DeleteDialog } from "./Delete";
import { touchedScenes } from "./deleteRules";
import { KeyframeSlot } from "./KeyframeSlot";
import { useKeptStart, usePlace } from "./usePlace";
import { fetchTips } from "./apiStoryboard";
import { greyedOut, ignoreGreyedOut, PauseLine, usePauseRefusal } from "./PauseLine";
import { StoryboardPanel } from "./Storyboard";
import { pausedNext, storyboardRefreshKey } from "./storyboardRules";
import { Tip, TipsContext } from "./Tip";
import { useSceneFeed } from "./feed";
import { OPEN_STATUSES, playbackSegment, statusFor, type Model, type Status } from "./model";
import { heldMedia, Player, usePlayback, usePlaybackLeases, type PlaybackSegment, type RepeatMode } from "./playback";
import { currentSegment } from "./playback/machine";
import { partsActive, partsOf, type PartsView } from "./partRules";
import { ExportControl, HistoryPanel, ScenesPanel, ViewingBanner } from "./Scenes";
import { ContinueDialog } from "./Continue";
import { needsConfirmation } from "./continueRules";
import { advance, progressFor, type ProgressView } from "./progress";
import {
  failedOpening,
  FAILED_PREVIEW_NOTE,
  NEW_SCENE_LABEL,
  seedShowsDirector,
  showsDirectionBar,
  startAgainHint,
  startAgainLabel,
  type FailedOpeningView,
} from "./screenRules";
import { gpuIndicator, INDICATOR_TITLE } from "./gpuRules";
import { CastScreen } from "./Cast";
import { elapsedText } from "./crashRules";
import { errorText, PageError } from "./errorWords";
import { refreshCastActors } from "./castStore";
import { DraftActors, DraftReferences, ReferencePanel } from "./References";
import { chooseDirector, directorNow, useDirectorNote, useDirectorOn } from "./directorSwitch";
import { loadPageRules } from "./pageRules";
import { setProblem, triggerHint } from "./referenceRules";
import { SettingsDialog } from "./Settings";
import { SeedFrame } from "./SeedFrame";
import { placeFromHash, tabFromHash, type SettingsTab } from "./settingsTabs";
import { FitModes, StartImage, StartModes, useStartView } from "./StartImage";
import { canStart, MODE_HELP, type StartMode, type StartResultView } from "./startRules";
import type { FrameBox } from "./framingRules";
import { UploadNotes, uploadNote, uploadProblem } from "./UploadNote";
import { isWaiting, WAITING_DIRECTION, WAITING_SCENE } from "./downloadRules";
import { DOWNLOAD_DONE_EVENT, useModelsAsk, useModelsGate } from "./ModelsGate";
import { answerLengthQuestion } from "./apiDownloads";
import { PICKER_ACCEPT } from "./uploadSizing";
import { addLine, CAMERA_MOVES, castChange, castLine, EMPTY_DRAFT, sent, type DirectionDraft } from "./directionLines";

const MAX_TEXT = 2000;
// W86: beside a kept Fit picture (made from a photo the page no longer holds) the file line says what is in use.
const KEPT_FIT_PICTURE = "Using the kept picture below";

// --- the director switch (per submission; the last choice is remembered in this browser) ------

/** W59: on a PC with little memory, the line beside the switch (why it starts off, or what on takes); else nothing. */
function DirectorNote() {
  const note = useDirectorNote();
  return note === null ? null : (
    <p className="field-note" data-testid="director-note">
      {note}
    </p>
  );
}

function DirectorSwitch({ on, onChange, testId }: { on: boolean; onChange: (on: boolean) => void; testId: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      className={`director-switch ${on ? "on" : "off"}`}
      data-testid={testId}
      title={
        on
          ? "Director on: the CPU director turns your words into the LTX prompt"
          : "Director off: your words go to LTX exactly as typed"
      }
      onClick={() => onChange(!on)}
    >
      <span className="switch-track" aria-hidden="true">
        <span className="switch-thumb" />
      </span>
      <span className="switch-label">Director {on ? "on" : "off"}</span>
    </button>
  );
}

export function App() {
  const live = usePlayback(); // the current scene
  const archive = usePlayback(); // another scene, watched (not the one being directed)
  const [model, dispatch] = useSceneFeed(live.send);
  useEffect(() => {
    // A model download finished and what waited for it ran (a switch turned on, a scene started): read the scene again.
    const done = () => dispatch({ type: "resync" });
    window.addEventListener(DOWNLOAD_DONE_EVENT, done);
    return () => window.removeEventListener(DOWNLOAD_DONE_EVENT, done);
  }, [dispatch]);
  // A queue restored after a restart waits for the length question (its scene never answered): asked once.
  const askModels = useModelsAsk();
  const lengthQuestion = model.snapshot?.length_question ?? null;
  // The app takes no answer while rendering is paused: the question is not asked then (one that is open is withdrawn),
  // but when the pause is over.
  const askedLength = useRef<number | null>(null);
  const paused = model.snapshot?.renders_paused ?? null;
  const pausing = usePausing(paused);
  useEffect(() => {
    const epoch = model.snapshot?.epoch ?? null;
    if (!lengthQuestion || epoch === null || askedLength.current === epoch || paused !== null) return;
    askedLength.current = epoch;
    const until = pausing();
    let answered = false;
    until.addEventListener("abort", () => {
      if (!answered) askedLength.current = null;
    });
    askModels(
      { models_needed: lengthQuestion },
      async (download) => {
        answered = true;
        await answerLengthQuestion(download);
        dispatch({ type: "resync" });
      },
      until,
    ).catch((err: unknown) => setQueueError(errorText(err))); // refused (a job holds the GPU): the queue asks again
  }, [lengthQuestion, model.snapshot?.epoch, paused, pausing, askModels, dispatch]);
  const [viewing, setViewing] = useState<SceneDetail | null>(null);
  const [viewError, setViewError] = useState<string | null>(null);
  const playback = viewing ? archive : live;
  // The server's own rules for references and the Cast replace the page's defaults once they load; the render after
  // that uses them.
  // Without a choice of the user's the director switch is known only once they have been read (W59): until then nothing
  // that uses the switch is shown, and a failed read is tried again, once for each newer state of the server.
  const [rulesReads, setRulesReads] = useState(0);
  const rulesAsk = useRef<{ reading: boolean; at: StateSnapshot | null | undefined }>({ reading: false, at: undefined });
  useEffect(() => {
    const ask = rulesAsk.current;
    if (ask.reading || ask.at === model.snapshot || (ask.at !== undefined && directorNow() !== null)) return;
    rulesAsk.current = { reading: true, at: model.snapshot };
    void loadPageRules(fetchPageRules).then(() => {
      rulesAsk.current.reading = false;
      setRulesReads((n) => n + 1);
    });
  }, [model.snapshot, rulesReads]);
  usePlaybackLeases(heldMedia(playback.state));
  const [seedOpen, setSeedOpen] = useState(false);
  // Every press of an "Add image" button shows the panel: in view, the focus on its "Choose image".
  const [seedReveal, setSeedReveal] = useState(0);
  const seedChoose = useRef<HTMLButtonElement>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<SettingsTab | null>(null); // a deep link's tab ("#settings/<tab>")
  const [settingsPlace, setSettingsPlace] = useState<string | null>(null); // "#settings/models/<group>"
  useEffect(() => {
    const follow = () => {
      const target = tabFromHash(window.location.hash);
      if (target === null) return;
      setSettingsTab(target || null);
      setSettingsPlace(placeFromHash(window.location.hash));
      setSettingsOpen(true);
    };
    follow();
    window.addEventListener("hashchange", follow);
    return () => window.removeEventListener("hashchange", follow);
  }, []);
  const closeSettings = useCallback(() => {
    setSettingsOpen(false);
    setSettingsTab(null);
    setSettingsPlace(null);
    if (tabFromHash(window.location.hash) !== null) {
      window.history.replaceState(null, "", window.location.pathname + window.location.search); // the link is used
    }
  }, []);
  const [castOpen, setCastOpen] = useState(false);
  // W42: the current scene's storyboard panel (opened from the direction bar) and Settings > General "Show tips".
  const [boardOpen, setBoardOpen] = useState(false);
  const [stops, setStops] = useState(0); // W47s: the queue's Stop presses (the storyboard refocuses its next-beat box)
  const [tipsShown, setTipsShown] = useState(true);
  useEffect(() => {
    void fetchTips()
      .then((t) => setTipsShown(t.shown))
      .catch(() => undefined);
  }, []);
  const tips = useMemo(() => ({ shown: tipsShown, setShown: setTipsShown }), [tipsShown]);
  const [deleting, setDeleting] = useState<DeleteAsk | null>(null); // the confirmation dialog
  const [deletions, setDeletions] = useState(0); // bumped after each delete: the lists re-read
  const directorOn = useDirectorOn(); // null: not known yet (W59)
  const snapshot = model.snapshot;
  // The direction box (its text, and the lines the cast changes added since the last send). The References panel adds
  // a line when the user puts an actor into the scene or takes one out; a new scene starts without those.
  const [draft, setDraft] = useState<DirectionDraft>(EMPTY_DRAFT);
  useEffect(() => setDraft((d) => ({ ...d, inserted: {} })), [snapshot?.epoch]);
  const castChanged = useCallback(
    (actorId: string, name: string, joined: boolean) => setDraft((d) => castChange(d, actorId, castLine(name, joined))),
    [],
  );
  const status = statusFor(model);
  const hasScene = snapshot !== null && (snapshot.epoch_status === "initializing" || snapshot.epoch_status === "ready");
  const showSeed = !viewing && (seedOpen || (snapshot !== null && !hasScene));
  const shownEpoch = viewing ? viewing.scene.epoch : snapshot && snapshot.epoch > 0 ? snapshot.epoch : null;
  // A LoRA loaded or bound by a training (also while the Cast is closed) reaches the scene pickers.
  const lorasKey = (snapshot?.references?.loras ?? []).map((l) => l.id).join(",");
  useEffect(() => {
    if (lorasKey) void refreshCastActors();
  }, [lorasKey]);
  // One bar per direction that never goes backward (the last view is kept across a gap between parts).
  const lastProgress = useRef<ProgressView | null>(null);
  const progress = advance(lastProgress.current, progressFor(snapshot));
  if (progress) lastProgress.current = progress;
  const revealSeed = useCallback(() => {
    setSeedOpen(true);
    setSeedReveal((n) => n + 1);
  }, []);
  useEffect(() => {
    const choose = seedChoose.current;
    if (seedReveal === 0 || !choose) return;
    const still = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    choose.form?.scrollIntoView({ block: "nearest", behavior: still ? "auto" : "smooth" });
    choose.focus({ preventScroll: true });
  }, [seedReveal]);
  const liveKey = snapshot ? `${snapshot.epoch}:${snapshot.segments.length}:${snapshot.epoch_status}:${deletions}` : "";

  const setMode = useCallback(
    (mode: RepeatMode) => {
      live.setMode(mode);
      archive.setMode(mode);
    },
    [live, archive],
  );

  const backToCurrent = useCallback(() => {
    setViewing(null);
    setViewError(null);
    live.send({ type: "seek", bundleId: live.state.current }); // a fresh timeline from where it was
  }, [live]);

  // Stop clears the waiting directions (the segment being made still finishes); the queue strip then
  // says how many were cleared. Only Stop - playing from a segment, Replay and watching another scene are
  // playback and never touch generation, so they leave the queue alone.
  const [queueError, setQueueError] = useState<string | null>(null);
  usePauseRefusal(queueError, paused, () => setQueueError(null));
  const [sent, setSent] = useState(0); // what this page sent to the queue (the queue shows why it waits, when it does)
  const clearWaiting = useCallback(
    async (reason: QueueClearReason) => {
      if (!stopHasWork(snapshot?.queue, snapshot?.queue_wait)) return;
      setQueueError(null);
      try {
        await clearQueue(reason);
      } catch (err) {
        setQueueError(errorText(err));
      } finally {
        dispatch({ type: "resync" });
      }
    },
    [snapshot, dispatch],
  );

  // Watch another scene, optionally from one of its segments (playback only: generation goes on behind it).
  const openScene = useCallback(
    async (epoch: number, from: string | null = null) => {
      if (snapshot && epoch === snapshot.epoch) {
        backToCurrent();
        if (from) live.send({ type: "seek", bundleId: from });
        return;
      }
      try {
        const detail = await fetchScene(epoch);
        const segments = detail.segments
          .map((view) => playbackSegment(view, epoch))
          .filter((segment): segment is PlaybackSegment => segment !== null);
        archive.send({ type: "reset" });
        archive.send({ type: "sync", epoch, previewUrl: detail.scene.preview?.url ?? null, segments });
        if (from) archive.send({ type: "seek", bundleId: from });
        setViewing(detail);
        setViewError(null);
      } catch (err) {
        setViewError(errorText(err));
      }
    },
    [snapshot, archive, live, backToCurrent],
  );

  const playFrom = useCallback(
    (epoch: number, bundleId: string) => {
      if (epoch === shownEpoch) playback.send({ type: "seek", bundleId });
      else void openScene(epoch, bundleId);
    },
    [shownEpoch, playback, openScene],
  );

  // After a delete the lists re-read; another scene on screen closes (deleted) or reloads (changed).
  // The current scene's player follows the server's ``history.deleted`` event (model.ts).
  const onDeleted = useCallback(
    (report: DeleteReport) => {
      setDeletions((n) => n + 1);
      dispatch({ type: "resync" });
      if (!viewing) return;
      const { gone, changed, all } = touchedScenes(report);
      const epoch = viewing.scene.epoch;
      if (all || gone.has(epoch)) backToCurrent();
      else if (changed.has(epoch)) void openScene(epoch);
    },
    [viewing, dispatch, backToCurrent, openScene],
  );
  const closeDelete = useCallback(
    (deleted: boolean) => {
      deleting?.onClosed?.(deleted); // W54: the opener puts the focus back before the dialog goes
      setDeleting(null);
    },
    [deleting],
  );
  // Settings > Storage (W26): Delete history is followed as any delete of every scene; Delete all actors as a Cast change.
  const onCleaned = useCallback(
    (report: StorageReport) => {
      if (report.history) onDeleted(report.history);
      if (report.action === "delete-actors") {
        void refreshCastActors(); // the scene pickers show the cast as it is now
        dispatch({ type: "resync" });
      }
    },
    [onDeleted, dispatch],
  );

  // W83: continue the scene on screen. The server says what would stop or change; only then the user is asked. Done,
  // the scene event resets and syncs every open page's player (feed.ts), and this one shows the directed scene.
  const [continuing, setContinuing] = useState<ContinueView | null>(null);
  const [continueBusy, setContinueBusy] = useState(false);
  const [continueError, setContinueError] = useState<string | null>(null);
  const sendContinue = useCallback(
    async (epoch: number) => {
      setContinueBusy(true);
      setContinueError(null);
      try {
        await postContinue(epoch);
        setContinuing(null);
        setViewing(null);
        setViewError(null);
        dispatch({ type: "resync" });
      } catch (err) {
        setContinueError(errorText(err));
      } finally {
        setContinueBusy(false);
      }
    },
    [dispatch],
  );
  const askContinue = useCallback(
    async (epoch: number) => {
      setContinueError(null);
      try {
        const view = await fetchContinue(epoch);
        if (!view.can) setContinueError(view.why);
        else if (needsConfirmation(view)) setContinuing(view);
        else await sendContinue(epoch);
      } catch (err) {
        setContinueError(errorText(err));
      }
    },
    [sendContinue],
  );
  const cancelContinue = useCallback(() => {
    setContinuing(null);
    setContinueError(null);
  }, []);
  useEffect(() => setContinueError(null), [viewing?.scene.epoch]);
  // Another scene opened (Watch, Play from here) from the lists below the player: its banner and the player come into
  // view, with the banner's one action ("Continue Scene N").
  const banner = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (viewing === null) return;
    const still = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    banner.current?.scrollIntoView({ block: "start", behavior: still ? "auto" : "smooth" });
  }, [viewing?.scene.epoch]); // eslint-disable-line react-hooks/exhaustive-deps
  const failed = viewing ? null : failedOpening(snapshot);
  const barShown = showsDirectionBar(hasScene, viewing !== null); // W6: nothing to direct without a scene
  const started = useCallback(
    (accepted: Started) => {
      setSeedOpen(false);
      if (accepted.fromStoryboard) setBoardOpen(true); // its cards follow the beats as they render
      playback.send({ type: "epoch", epoch: accepted.epoch, previewUrl: accepted.preview?.url ?? null });
      dispatch({
        type: "submitted",
        revision: accepted.revision,
        epoch: accepted.epoch,
        kind: accepted.mode ?? "literal_anchor",
        status: accepted.status,
        instruction: accepted.seedPrompt,
        direct: accepted.direct,
      });
    },
    [playback, dispatch],
  );
  const previewNote = failed
    ? FAILED_PREVIEW_NOTE
    : snapshot?.mode === "seeded_opening"
      ? "Initializing: the opening action renders from this exact frame."
      : "Describe what happens first: the scene starts from this image.";

  return (
    <TipsContext.Provider value={tips}>
    <DeleteContext.Provider value={setDeleting}>
    <div className="app" onClickCapture={ignoreGreyedOut}>
      <StatusBar
        status={status}
        progress={progress}
        snapshot={snapshot}
        onSettings={() => setSettingsOpen(true)}
        onCast={() => setCastOpen(true)}
      />
      {castOpen && (
        <CastScreen
          hasScene={hasScene}
          paused={paused}
          onClose={() => {
            setCastOpen(false);
            void refreshCastActors(); // the scene pickers show the cast as it is now
            dispatch({ type: "resync" });
          }}
        />
      )}
      {settingsOpen && (
        <SettingsDialog
          snapshot={snapshot}
          tab={settingsTab}
          place={settingsPlace}
          onClose={closeSettings}
          onCleaned={onCleaned}
        />
      )}
      <main className="main">
        {viewing && (
          <ViewingBanner
            boxRef={banner}
            detail={viewing}
            current={hasScene && snapshot ? snapshot.epoch : null}
            busy={continueBusy}
            error={continuing ? null : continueError}
            onBack={backToCurrent}
            onContinue={() => void askContinue(viewing.scene.epoch)}
          />
        )}
        {continuing && (
          <ContinueDialog
            view={continuing}
            busy={continueBusy}
            error={continueError}
            onConfirm={() => void sendContinue(continuing.epoch)}
            onCancel={cancelContinue}
          />
        )}
        {viewError && <p className="field-error">{viewError}</p>}
        <Player
          state={playback.state}
          send={playback.send}
          onMode={setMode}
          previewLabel={viewing ? `Scene ${viewing.scene.epoch}` : "Starting image"}
          previewNote={viewing ? "Another scene: its starting picture." : previewNote}
          tools={<ExportControl epoch={shownEpoch} segments={playback.state.segments.length} />}
          empty={
            <div className="empty">
              <p>Add a starting image to open the scene.</p>
              <button type="button" className="primary" onClick={revealSeed} disabled={viewing !== null}>
                Add image
              </button>
            </div>
          }
        />
        {barShown && directorOn !== null && (
          <DirectionBar
            model={model}
            enabled={hasScene && !viewing}
            viewOnly={viewing !== null}
            seedOpen={showSeed}
            onToggleSeed={() => (showSeed && hasScene ? setSeedOpen(false) : revealSeed())} // without a scene it stays open
            directorOn={directorOn}
            onDirector={chooseDirector}
            draft={draft}
            onDraft={setDraft}
            onSubmitted={(revision, epoch, recordStatus, instruction, direct) => {
              dispatch({ type: "submitted", revision, epoch, kind: "continuation", status: recordStatus, instruction, direct });
              setSent((n) => n + 1);
            }}
            boardOpen={boardOpen && hasScene && !viewing}
            onToggleBoard={() => setBoardOpen((open) => !open)}
          />
        )}
        {boardOpen && hasScene && !viewing && directorOn !== null && (
          <StoryboardPanel
            scope="scene"
            refreshKey={storyboardRefreshKey(snapshot)}
            keyframes={snapshot?.keyframes}
            directorOn={directorOn}
            segments={snapshot?.segments ?? []}
            onClose={() => setBoardOpen(false)}
            onSent={() => {
              dispatch({ type: "resync" });
              setSent((n) => n + 1);
            }}
            progress={progress}
            snapshot={snapshot}
            stopped={stops}
          />
        )}
        {snapshot?.storage_fault && (
          <p className="renders-paused" role="alert" data-testid="storage-fault">
            {snapshot.storage_fault}
          </p>
        )}
        {failed && <StartAgain view={failed} board={snapshot?.start_again ?? null} paused={paused} onStarted={started} />}
        {/* Also while another scene is watched: the scene being directed keeps generating behind it. */}
        <QueueStrip
          view={snapshot?.queue ?? null}
          wait={snapshot?.queue_wait ?? null}
          sent={sent}
          scene={sceneMark(snapshot?.epoch, snapshot?.current?.revision)}
          error={queueError}
          paused={paused}
          onStop={() => {
            setStops((n) => n + 1); // the storyboard's next-beat box takes the focus back (the Stop button goes away)
            void clearWaiting("stop");
          }}
          onChanged={() => dispatch({ type: "resync" })}
        />
        {hasScene && !viewing && (
          <PartsStrip view={partsOf(snapshot, currentSegment(live.state)?.revision ?? null)} />
        )}
        {hasScene && !viewing && snapshot?.references && (
          <ReferencePanel view={snapshot.references} onChanged={() => dispatch({ type: "resync" })} onCast={castChanged} />
        )}
        {showSeed && directorOn !== null && (
          <SeedPanel
            chooseRef={seedChoose}
            replacing={hasScene}
            directorOn={directorOn}
            onDirector={chooseDirector}
            showDirector={seedShowsDirector(barShown)}
            onCancel={hasScene ? () => setSeedOpen(false) : null}
            onStarted={started}
            keyframes={snapshot?.keyframes ?? null}
            refreshKey={storyboardRefreshKey(snapshot)}
            snapshot={snapshot}
          />
        )}
        <ScenesPanel shownEpoch={shownEpoch} refreshKey={liveKey} onOpen={(epoch) => void openScene(epoch)} />
        <HistoryPanel
          snapshot={snapshot}
          shownEpoch={shownEpoch}
          viewing={viewing}
          onPlayFrom={playFrom}
          onOpenScene={(epoch) => void openScene(epoch)}
          onChanged={() => dispatch({ type: "resync" })}
          refreshKey={deletions}
        />
      </main>
      {deleting && <DeleteDialog target={deleting.target} onClose={closeDelete} onDeleted={onDeleted} />}
      <PauseLine paused={paused} />
    </div>
    </DeleteContext.Provider>
    </TipsContext.Provider>
  );
}

/** A signal for what may only go on until the next pause. */
function usePausing(paused: string | null): () => AbortSignal {
  const controllers = useRef<AbortController[]>([]);
  useEffect(() => {
    if (paused === null) return;
    controllers.current.forEach((c) => c.abort());
    controllers.current = [];
  }, [paused]);
  return useCallback(() => {
    const controller = new AbortController();
    controllers.current.push(controller);
    return controller.signal;
  }, []);
}

// --- status ---------------------------------------------------------------------------------

interface StatusBarProps {
  status: Status;
  progress: ProgressView | null;
  snapshot: StateSnapshot | null;
  onSettings: () => void;
  onCast: () => void;
}

function StatusBar({ status, progress, snapshot, onSettings, onCast }: StatusBarProps) {
  return (
    <header className="statusbar">
      <span className="brand">I Am the Director Now</span>
      <span className={`status tone-${status.tone}`} data-testid="status" role="status" aria-live="polite">
        <span className="dot" aria-hidden="true" />
        <span className="status-label">{status.label}</span>
        {status.detail && <span className="status-detail">{status.detail}</span>}
      </span>
      {progress && <RenderProgress view={progress} />}
      <GpuIndicator snapshot={snapshot} />
      <Resolution snapshot={snapshot} />
      <button type="button" className="settings-button" data-testid="cast-open" onClick={onCast}>
        Cast
      </button>
      <button type="button" className="settings-button" data-testid="settings-open" onClick={onSettings}>
        Settings
      </button>
    </header>
  );
}

/** The current scene's render size (read-only; the size for the next scene is chosen in Settings). */
// The GPU lane works ahead of the next render (loading the image model).
function GpuIndicator({ snapshot }: { snapshot: StateSnapshot | null }) {
  const shown = gpuIndicator(snapshot?.gpu);
  if (!shown) return null;
  return (
    <span className="gpu-indicator" data-testid="gpu-indicator" data-kind={shown.kind} role="status" title={INDICATOR_TITLE}>
      <span className="dot" aria-hidden="true" />
      {shown.text}
    </span>
  );
}

function Resolution({ snapshot }: { snapshot: StateSnapshot | null }) {
  if (!snapshot) return <span className="resolution" />;
  const hasScene = snapshot.epoch_status !== "none" && snapshot.scene_size;
  const size = hasScene && snapshot.scene_size ? snapshot.scene_size : snapshot.preferences;
  return (
    <span
      className="resolution"
      data-testid="resolution"
      title={hasScene ? "This scene's render size (Settings chooses the next scene's)" : "The next scene's render size"}
    >
      {size.width}×{size.height} · {snapshot.preferences.fps} FPS
    </span>
  );
}

/** Seconds since ``on`` turned true (epoch ms), ticking once a second while ``on``. */
function useElapsed(on: boolean): string | null {
  const [now, setNow] = useState(() => Date.now());
  const seen = useRef<number | null>(null);
  if (!on) seen.current = null;
  else if (seen.current === null) seen.current = Date.now();
  useEffect(() => {
    if (!on) return undefined;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [on]);
  return on && seen.current !== null ? elapsedText(seen.current, now) : null;
}

function RenderProgress({ view }: { view: ProgressView }) {
  const elapsed = useElapsed(view.loading === true);
  // One bar for the whole direction (progress.ts): the fill is the finished share and moves only on real
  // events; a phase without a count shows a striped span for its share.
  const fill = Math.round(view.fill * 1000) / 10;
  const end = Math.max(fill, Math.round(view.phaseEnd * 1000) / 10);
  return (
    <span
      className="progress"
      data-testid="progress"
      data-revision={view.revision}
      data-phase={view.phase}
      title={`Direction #${view.revision}: ${view.title}`}
    >
      <span
        className="progress-bar"
        role="progressbar"
        aria-label="Render progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(view.fill * 100)}
        aria-valuetext={view.title}
        data-testid="progress-bar"
      >
        <span className="progress-fill" data-testid="progress-fill" style={{ width: `${fill}%` }} />
        {!view.counted && end > fill && (
          <span className="progress-current indeterminate" style={{ left: `${fill}%`, width: `${end - fill}%` }} />
        )}
      </span>
      <span className="progress-label" data-testid="progress-label" data-loading={view.loading ? "true" : undefined}>
        {view.title}
      </span>
      {elapsed && (
        <span className="progress-elapsed" data-testid="progress-elapsed">
          {elapsed}
        </span>
      )}
      {view.waiting > 0 && (
        <span className="progress-queue" data-testid="progress-queue">
          +{view.waiting} waiting
        </span>
      )}
    </span>
  );
}

// --- parts of a direction ----------------------------------------------------------

const PART_STATE_TEXT: Record<string, string> = {
  waiting: "queued",
  directing: "directing",
  rendering: "rendering",
  published: "ready",
  playing: "playing",
  superseded: "replaced",
  removed: "removed",
  failed: "failed",
};

/** The current direction's parts as they queue, render and play (one chip per part, in order). */
function PartsStrip({ view }: { view: PartsView | null }) {
  if (!view || !partsActive(view)) return null;
  return (
    <section className="parts" data-testid="parts" data-direction={view.direction} aria-label="Parts of this direction">
      <span className="parts-label muted" title={view.text}>
        Parts
      </span>
      <ol className="parts-list">
        {view.parts.map((p) => (
          <li
            key={p.revision}
            className={`part part-${p.state}`}
            data-testid="part"
            data-revision={p.revision}
            data-index={p.index}
            data-state={p.state}
            title={p.title}
          >
            <span className="part-index">
              {p.index}/{p.count}
            </span>
            <span className="part-beat">{p.beat}</span>
            {p.length && (
              <span className="part-length" data-testid="part-length">
                {p.length}
              </span>
            )}
            <span className="part-state" data-testid="part-state">
              {PART_STATE_TEXT[p.state] ?? p.state}
            </span>
          </li>
        ))}
      </ol>
    </section>
  );
}

// --- the direction queue ------------------------------------------------------------------

/** The waiting directions in order (their words, their place in line, Remove), the failed direction the queue waits
 * behind, Stop, and how many waiting directions the last clear took (W53: until something waits again or the scene
 * moves on). */
function QueueStrip({
  view,
  wait,
  sent,
  scene,
  error,
  paused,
  onStop,
  onChanged,
}: {
  view: QueueView | null;
  wait: QueueWait | null; // W66: what a restored queue waits for
  sent: number; // grows with each thing this page sends to the queue
  scene: string; // sceneMark: the scene and its newest segment
  error: string | null;
  paused: string | null; // why rendering is paused: the app takes no Retry and no answer then (Remove and Stop it does)
  onStop: () => void;
  onChanged: () => void;
}) {
  // A clear is announced once: the page's first snapshot is the baseline (clears before it are not news).
  const [seen, setSeen] = useState<number | null>(null);
  useEffect(() => {
    if (seen === null && view) setSeen(view.cleared?.seq ?? 0);
  }, [view, seen]);
  const [busy, setBusy] = useState<number | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  usePauseRefusal(failure, paused, () => setFailure(null));
  const gate = useModelsGate(); // W17: a Retry of a directed direction asks for the director's model when it is missing
  const cleared = freshCleared(view, seen);
  const [shown, setShown] = useState<ClearShown | null>(null);
  useEffect(() => {
    if (cleared && shown?.seq !== cleared.seq) setShown({ seq: cleared.seq, scene });
  }, [cleared, shown, scene]);
  const remove = async (revision: number) => {
    setBusy(revision);
    setFailure(null);
    try {
      await removeQueued(revision);
    } catch (err) {
      setFailure(errorText(err));
    } finally {
      setBusy(null);
      onChanged();
    }
  };
  // Retry the direction holding the queue (the same words, first in line, as a new direction).
  const retry = async (revision: number) => {
    setBusy(revision);
    setFailure(null);
    try {
      await gate((download) => retryDirection(revision, download), { declineSends: true }); // no: not retried
    } catch (err) {
      setFailure(errorText(err));
    } finally {
      setBusy(null);
      onChanged();
    }
  };
  // W66: what was just sent waits with the queue: why, and what to do, comes into view (it may be below the fold).
  const waitLine = useRef<HTMLParagraphElement>(null);
  useEffect(() => {
    if (sent > 0) waitLine.current?.scrollIntoView({ block: "nearest" });
  }, [sent]);
  // W66: answer what a restored queue waits for (the same question as at the launch; none when it only needs a yes).
  const ask = useModelsAsk();
  const pausing = usePausing(paused);
  const answer = async (waiting: QueueWait) => {
    setBusy(0);
    setFailure(null);
    try {
      if (waiting.question) await ask({ models_needed: waiting.question }, answerLengthQuestion, pausing());
      else await answerLengthQuestion(true);
    } catch (err) {
      setFailure(errorText(err));
    } finally {
      setBusy(null);
      onChanged();
    }
  };
  const notice = cleared && clearedCurrent(cleared, view, shown, scene) ? clearedText(cleared) : null;
  if (!queueHasWork(view) && !wait && !notice && !error && !failure) return null;
  return (
    <section className="queue" data-testid="queue" aria-label="Waiting directions">
      {view && stopHasWork(view, wait) && (
        <div className="queue-head">
          <span className="queue-title">Queue</span>
          {queueHasWork(view) && (
            <span className="queue-count muted" data-testid="queue-count">
              {countText(view)}
            </span>
          )}
          <button
            type="button"
            className="secondary small"
            data-testid="queue-stop"
            title="Stop: clear every waiting direction (the segment being made still finishes)"
            onClick={onStop}
          >
            Stop
          </button>
        </div>
      )}
      {wait && (
        <p ref={waitLine} className="queue-wait" role="status" data-testid="queue-wait">
          <span>{wait.text}</span>
          {wait.action && (
            <button
              type="button"
              className="secondary small"
              data-testid="queue-wait-action"
              disabled={busy !== null}
              {...greyedOut(paused)}
              onClick={() => void answer(wait)}
            >
              {wait.action}
            </button>
          )}
        </p>
      )}
      {view?.held && (
        <p className="queue-held field-error" data-testid="queue-held" data-revision={view.held.revision}>
          <span>{heldText(view, paused !== null)}</span>
          <button
            type="button"
            className="link"
            data-testid="queue-held-retry"
            disabled={busy !== null}
            {...greyedOut(paused)}
            onClick={() => void retry(view.held!.revision)}
          >
            Retry
          </button>
          <button
            type="button"
            className="link"
            data-testid="queue-held-remove"
            disabled={busy !== null}
            onClick={() => void remove(view.held!.revision)}
          >
            Remove
          </button>
        </p>
      )}
      {view && view.waiting.length > 0 && (
        <ol className="queue-list">
          {view.waiting.map((e) => (
            <li
              key={e.revision}
              className={`queue-item queue-${entryState(e)}`}
              data-testid="queue-item"
              data-revision={e.revision}
              data-place={e.place}
              data-state={entryState(e)}
            >
              <span className="queue-place" aria-label={`Place ${e.place} in line`}>
                {e.place}
              </span>
              <span className="queue-text" title={e.part?.text ? `“${e.part.text}”` : undefined}>
                {entryText(e)}
              </span>
              {entryPart(e) && <span className="pill pill-muted">{entryPart(e)}</span>}
              {e.direct && (
                <span className="pill pill-direct" title="Sent to LTX exactly as typed">
                  direct
                </span>
              )}
              <span className="queue-state muted" data-testid="queue-state">
                {ENTRY_STATE_TEXT[entryState(e)]}
              </span>
              <button
                type="button"
                className="link"
                data-testid="queue-remove"
                aria-label={`Remove waiting direction ${e.place}`}
                disabled={busy !== null}
                onClick={() => void remove(e.revision)}
              >
                Remove
              </button>
            </li>
          ))}
        </ol>
      )}
      {notice && cleared && (
        <p className="field-note queue-cleared" role="status" data-testid="queue-cleared" data-count={cleared.count}>
          {notice}{" "}
          <button type="button" className="link" data-testid="queue-cleared-ok" onClick={() => setSeen(cleared.seq)}>
            OK
          </button>
        </p>
      )}
      {(failure || error) && (
        <p className="field-error" data-testid="queue-error">
          {failure ?? error}
        </p>
      )}
    </section>
  );
}

// --- direction --------------------------------------------------------------------------------

interface DirectionBarProps {
  model: Model;
  enabled: boolean;
  viewOnly: boolean; // another scene is on screen (W83: it can be continued)
  seedOpen: boolean;
  onToggleSeed: () => void;
  directorOn: boolean;
  onDirector: (on: boolean) => void;
  draft: DirectionDraft; // the box's text (held by the page: the References panel adds lines too)
  onDraft: Dispatch<SetStateAction<DirectionDraft>>;
  onSubmitted: (revision: number, epoch: number | null, status: string | null, instruction: string, direct: boolean) => void;
  boardOpen: boolean; // W42: the scene's storyboard panel is open
  onToggleBoard: () => void;
}

function DirectionBar({
  model,
  enabled,
  viewOnly,
  seedOpen,
  onToggleSeed,
  directorOn,
  onDirector,
  draft,
  onDraft,
  onSubmitted,
  boardOpen,
  onToggleBoard,
}: DirectionBarProps) {
  const text = draft.text;
  const setText = (value: string) => onDraft((d) => ({ ...d, text: value }));
  const box = useRef<HTMLTextAreaElement>(null);
  // The box grows with its lines up to its CSS max-height, then scrolls. Empty, it is one row (a long placeholder
  // never makes it grow).
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    el.style.height = "";
    if (text === "") return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight + el.offsetHeight - el.clientHeight}px`;
  }, [text]);
  // After a quick line (a camera move, a cast change) the box has the focus and the caret at the end, to edit it.
  const seenAdded = useRef(draft.added); // a line added before this bar showed does not take the focus
  useEffect(() => {
    const el = box.current;
    if (!el || draft.added === seenAdded.current) return;
    seenAdded.current = draft.added;
    if (el.disabled) return;
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
    el.scrollTop = el.scrollHeight;
  }, [draft.added]);
  // W41: the direction's optional end keyframe, sent with the words (one submit is the approval). W86 (ADR 0033): the
  // server keeps it in the scene's end-picture place (with the edit panel's unused result): leaving the scene, a restart
  // or another tab shows it as it is; the page lets nothing go.
  const epoch = model.snapshot?.epoch ?? 0;
  const seq = model.snapshot?.pictures_seq ?? 0; // W86: another tab's change is read too
  const { place, reload: reloadPlace, use: setKeyframe } = usePlace("scene", enabled && epoch > 0 ? `${epoch}:${seq}` : null);
  const keyframe = place !== null && place.epoch === epoch ? place.keyframe : null;
  const queueWaits = Boolean(model.snapshot?.queue_wait); // W66: what is sent now waits with the queue
  const gate = useModelsGate();
  const [sending, setSending] = useState(false);
  const paused = model.snapshot?.renders_paused ?? null; // the app takes no direction: the words stay in the box
  const [note, setNote] = useState<{ text: string; error: boolean; revision: number | null; queued?: boolean } | null>(null);
  usePauseRefusal(note?.error ? note.text : null, paused, () => setNote(null));
  const initializing = model.snapshot?.epoch_status === "initializing";
  // An acknowledgement stays only while its direction is still on its way to the screen.
  const noteRecord = note?.revision != null ? model.snapshot?.revisions.find((r) => r.revision === note.revision) : undefined;
  const showNote = note !== null && (note.error || noteRecord === undefined || OPEN_STATUSES.has(noteRecord.status));
  // With the director off nothing is added to the typed text; the bound triggers are shown instead.
  const hint = enabled && !directorOn ? triggerHint(model.snapshot?.references?.slots ?? []) : null;

  const submit = async (event?: FormEvent) => {
    event?.preventDefault();
    const instruction = text.trim();
    if (!instruction || sending || !enabled || paused !== null) return;
    setSending(true);
    setNote(null);
    const direct = !directorOn; // as set at the moment of submitting
    try {
      const accepted = await gate((download) => postScene(instruction, direct, keyframe?.id ?? null, download), {
        declineSends: true, // no: the longest segments for this scene
      });
      if (accepted === null) return;
      void reloadPlace(); // it went with the words: the server emptied the place (the direction keeps it)
      if (isWaiting(accepted)) {
        onDraft(sent);
        setNote({ text: WAITING_DIRECTION, error: false, revision: null });
        return;
      }
      onDraft(sent); // the lines the cast changes added went with it
      onSubmitted(accepted.revision, accepted.epoch, accepted.status, accepted.instruction, direct);
      setNote({
        // Its place in the queue (first in, first out).
        text: submittedNote(accepted.queue_place, initializing, (accepted.queue?.held ?? null) !== null, queueWaits),
        error: false,
        revision: accepted.revision,
        queued: queuedNote(accepted.queue_place, (accepted.queue?.held ?? null) !== null, queueWaits),
      });
    } catch (err) {
      setNote({ text: errorText(err), error: true, revision: null }); // the words stay in the box (a full queue too)
    } finally {
      setSending(false);
    }
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void submit();
    }
  };

  return (
    <form className="direction" onSubmit={submit}>
      <div className="direction-row">
        <textarea
          ref={box}
          className="direction-input"
          data-testid="direction"
          rows={1}
          maxLength={MAX_TEXT}
          value={text}
          disabled={!enabled}
          placeholder={
            viewOnly
              ? "Watching another scene: continue it to direct it"
              : !enabled
                ? "Add a starting image first"
                : directorOn
                  ? "What happens next? Describe the action…"
                  : "Your LTX prompt, sent exactly as typed…"
          }
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          aria-label="Direction"
        />
        <select
          className="camera-move"
          data-testid="camera-move"
          value=""
          disabled={!enabled}
          aria-label="Camera move"
          title="Adds a camera sentence on its own line at the end of the box (edit it as you like)"
          onChange={(e) => {
            const move = CAMERA_MOVES.find((m) => m.id === e.target.value);
            if (move) onDraft((d) => addLine(d, move.line));
          }}
        >
          <option value="">Camera…</option>
          {CAMERA_MOVES.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>
        <button
          type="button"
          className={`secondary ${seedOpen ? "active" : ""}`}
          onClick={onToggleSeed}
          aria-expanded={seedOpen}
          disabled={viewOnly}
          data-testid="seed-toggle"
          title="Start a new scene from a starting image"
        >
          {NEW_SCENE_LABEL}
        </button>
        <button
          type="button"
          className={`secondary ${boardOpen ? "active" : ""}`}
          onClick={onToggleBoard}
          aria-expanded={boardOpen}
          disabled={!enabled}
          data-testid="storyboard-toggle"
          title="Plan the next beats in pictures (seconds each), then make their video in one go"
        >
          Storyboard
        </button>
        <DirectorSwitch on={directorOn} onChange={onDirector} testId="director-switch" />
        <button
          type="submit"
          className="primary"
          data-testid="direct-submit"
          disabled={!enabled || sending || !text.trim()}
          {...greyedOut(paused)}
        >
          Direct →
        </button>
      </div>
      <DirectorNote />
      {enabled && !viewOnly && directorOn && <Tip id="direction-action" />}
      <KeyframeSlot
        value={keyframe}
        onChange={setKeyframe}
        disabled={!enabled}
        view={model.snapshot?.keyframes}
        opening={null}
        text={text}
        direct={!directorOn}
        segments={model.snapshot?.segments ?? []}
        testId="keyframe"
        paused={paused}
        scene={epoch}
        place={place !== null && place.epoch === epoch ? place : null}
        onPlaced={() => void reloadPlace()}
      />
      {note && showNote && !(note.queued && queueHasWork(model.snapshot?.queue)) && (
        <p className={note.error ? "field-error" : "field-note"} data-testid="direction-note">
          {note.text}
        </p>
      )}
      {enabled && fullText(model.snapshot?.queue) && !(note?.error && showNote) && (
        <p className="field-note direction-hint" data-testid="queue-full">
          {fullText(model.snapshot?.queue)}
        </p>
      )}
      {hint && (
        <p className="field-note direction-hint" data-testid="trigger-hint">
          {hint}
        </p>
      )}
    </form>
  );
}

// --- a failed opening: Start again (W6) ---------------------------------------------------------------

/** The scene's opening failed: why, in plain words, and "Start again" (a new scene from the same image, words and
 * settings, W66: with its storyboard; the failed scene stays failed). Another image can be chosen in the panel below
 * instead. ``paused``: why rendering is paused, so no scene can start until that is over. */
function StartAgain({
  view,
  board,
  paused,
  onStarted,
}: {
  view: FailedOpeningView;
  board: StartAgainBoard | null;
  paused: string | null;
  onStarted: (accepted: Started) => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [waiting, setWaiting] = useState(false);
  usePauseRefusal(error, paused, () => setError(null));
  const hint = waiting ? WAITING_SCENE : paused ? null : startAgainHint(board);
  const gate = useModelsGate();
  const again = async () => {
    setBusy(true);
    setError(null);
    try {
      const accepted = await gate((download) => postStartAgain(download), { declineSends: true });
      if (accepted === null) return;
      if (isWaiting(accepted)) {
        setWaiting(true); // the scene starts by itself when the models are there (the bar shows the download)
        return;
      }
      const fromStoryboard = Boolean(accepted.with_storyboard); // its cards follow the beats as they are made
      onStarted({ ...accepted, seedPrompt: accepted.instruction, direct: Boolean(accepted.direct), fromStoryboard });
    } catch (err) {
      setError(errorText(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="start-again" data-testid="failed-opening" data-revision={view.revision ?? ""} role="status">
      <p>
        <strong>The opening failed.</strong> {view.reason}
      </p>
      <button
        type="button"
        className="primary"
        data-testid="start-again"
        disabled={busy || waiting || paused !== null}
        title={paused === null ? undefined : pausedNext(paused)}
        onClick={() => void again()}
      >
        {busy ? "Starting…" : startAgainLabel(board)}
      </button>
      {hint && (
        <span className="field-note" data-testid="start-again-hint">
          {hint}
        </span>
      )}
      {error && (
        <p className="field-error" data-testid="start-again-error">
          {error}
        </p>
      )}
    </section>
  );
}

// --- starting image -----------------------------------------------------------------------------

interface Started {
  revision: number;
  epoch: number;
  mode: string | null;
  status: string | null;
  preview: { url: string } | null;
  seedPrompt: string | null;
  direct: boolean;
  fromStoryboard?: boolean; // W42: the new scene's storyboard started it
}

interface SeedPanelProps {
  chooseRef: RefObject<HTMLButtonElement | null>; // the "Add image" buttons bring the panel into view
  replacing: boolean;
  directorOn: boolean;
  onDirector: (on: boolean) => void;
  showDirector: boolean; // W6: only while the direction bar (which has the switch) is not shown
  onCancel: (() => void) | null;
  onStarted: (accepted: Started) => void;
  keyframes: KeyframesView | null; // W41: what the end keyframe's menu can do now
  refreshKey: string; // W42: the new scene's storyboard reads again when the scene changes
  snapshot: StateSnapshot | null; // and it says why rendering is paused
}

function SeedPanel({
  chooseRef,
  replacing,
  directorOn,
  onDirector,
  showDirector,
  onCancel,
  onStarted,
  keyframes: keyframesView,
  refreshKey,
  snapshot,
}: SeedPanelProps) {
  const [boardOpen, setBoardOpen] = useState(false); // W42: the new scene's storyboard
  const fileInput = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  // A big image is reduced to the size the app uses when it is chosen (so the crop window, Fit and the
  // scene all read the same file); the note says so.
  const [fileNote, setFileNote] = useState<string | null>(null);
  const [fileProblem, setFileProblem] = useState<string | null>(null); // a file the page cannot use
  const [preparing, setPreparing] = useState(false);
  const picked = useRef(0);
  const [frame, setFrame] = useState<FrameBox | null>(null); // the crop window the user moved
  const [prompt, setPrompt] = useState("");
  const [drafts, setDrafts] = useState<DraftReference[]>([]);
  const [cast, setCast] = useState<string[]>([]);
  const [castFaceOnly, setCastFaceOnly] = useState<string[]>([]); // the chosen actors with Face & hair on
  // W41: the opening's optional end keyframe, sent with the opening action (made at the new scene's size). W86: the
  // server keeps it in the next new scene's end-picture place: closing the panel or a restart lets nothing go.
  const seq = snapshot?.pictures_seq ?? 0; // W86: another tab's change is read too
  const { place, reload: reloadPlace, use: setKeyframe } = usePlace("new", seq);
  const keyframe = place?.keyframe ?? null;
  const gate = useModelsGate();
  const [mode, setMode] = useState<StartMode>("fill"); // Fill (the cut), Fit or Generate
  const [jobMode, setJobMode] = useState<"fit" | "generate">("fit"); // the last of the two picked (kept mounted)
  const paused = snapshot?.renders_paused ?? null; // the app starts no scene
  const [startView, setStartView, startError] = useStartView(paused);
  const [made, setMade] = useState<StartResultView | null>(null); // the Fit / Generate picture shown
  // W86 (ruling C4): the kept starting picture (the server keeps a finished Fit / Generate picture of this panel): the
  // panel opens on it with its mode, and Generate's words and actors from its record.
  const { kept, reload: reloadKept, remove: removeKept } = useKeptStart(seq);
  const keptId = kept?.kept ?? null;
  const shownKept = useRef<string | null>(null);
  useEffect(() => {
    if (!kept || keptId === null || shownKept.current === keptId) return;
    const first = shownKept.current === null;
    shownKept.current = keptId;
    if (first && mode === "fill" && !file) {
      setMode(kept.mode);
      setJobMode(kept.mode);
    }
    if (kept.mode === "generate" && kept.actors.length > 0) setCast((now) => (now.length === 0 ? kept.actors : now));
  }, [kept, keptId]); // eslint-disable-line react-hooks/exhaustive-deps
  const lastJob = startView?.last ?? null;
  const lastDone = lastJob !== null && lastJob.state === "done" ? lastJob.job_id : null;
  useEffect(() => {
    if (lastDone !== null) void reloadKept(); // a picture was made: the server kept it before it said done
  }, [lastDone, reloadKept]);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  usePauseRefusal(error, paused, () => setError(null));
  const [note, setNote] = useState<string | null>(null); // a start that waits for its models
  const draftProblem = drafts.length > 0 ? setProblem(drafts) : null;

  const startRunning = Boolean(startView?.running);
  const ready = canStart(mode, file, made, startRunning) && !preparing;
  const choose = async (chosen: File | null) => {
    const turn = ++picked.current;
    setNote(null);
    setFile(null);
    setFileNote(null);
    setFileProblem(null);
    if (!chosen) return;
    setPreparing(true);
    try {
      const prepared = await prepareImage(chosen, "start");
      if (turn !== picked.current) return; // another image was chosen meanwhile
      setFileProblem(uploadProblem(prepared, chosen, false));
      if (prepared.error) return; // not sent: the page says which formats work
      setFile(prepared.file);
      setFileNote(uploadNote(prepared, chosen, false));
    } finally {
      if (turn === picked.current) setPreparing(false);
    }
  };
  const start = async (event: FormEvent) => {
    event.preventDefault();
    if (!ready || sending || paused !== null) return;
    if (draftProblem) {
      setError(draftProblem);
      return;
    }
    setSending(true);
    setError(null);
    try {
      const seedPrompt = prompt.trim() ? prompt : null;
      const direct = seedPrompt !== null && !directorOn; // as set at the moment of submitting
      const seedKeyframe = seedPrompt !== null ? (keyframe?.id ?? null) : null; // without an action: nothing renders
      const accepted = await gate(
        (download) =>
          mode === "fill" || !made
            ? postSeed(file, prompt, direct, drafts, cast, seedKeyframe, frame, null, download, castFaceOnly)
            : made.kept
              ? postSeed(null, prompt, direct, drafts, cast, seedKeyframe, null, null, download, castFaceOnly, false, made.kept)
              : postSeed(null, prompt, direct, drafts, cast, seedKeyframe, null, made.job_id, download, castFaceOnly),
        { declineSends: true }, // no: the longest segments
      );
      if (accepted === null) return;
      void reloadPlace(); // the scene it was prepared for started: the server emptied the place
      void reloadKept(); // and the kept starting picture it started from left the next new scene's row
      setFile(null);
      setFileNote(null);
      setMode("fill");
      setJobMode("fit");
      setMade(null);
      setPrompt("");
      setDrafts([]);
      setCast([]);
      setCastFaceOnly([]);
      if (fileInput.current) fileInput.current.value = "";
      if (isWaiting(accepted)) {
        setNote(WAITING_SCENE); // the server starts the scene when the models are there (the bar shows the download)
        return;
      }
      onStarted({ ...accepted, seedPrompt, direct });
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSending(false);
    }
  };

  // W42: Render all of the new scene's storyboard starts the scene from it, with this panel's references and cast.
  const renderBoard = async (withoutUndone = false) => {
    if (draftProblem) throw new PageError(draftProblem);
    setError(null);
    const direct = !directorOn;
    const accepted = await gate(
      (download) => postSeed(null, "", direct, drafts, cast, null, null, null, download, castFaceOnly, true, null, withoutUndone),
      { declineSends: true },
    );
    if (accepted === null) return;
    if (isWaiting(accepted)) {
      setNote(WAITING_SCENE);
      return;
    }
    setDrafts([]);
    setCast([]);
    setCastFaceOnly([]);
    setBoardOpen(false);
    void reloadPlace(); // W86: the storyboard became the scene's; the next new scene's row is empty again
    void reloadKept();
    onStarted({ ...accepted, seedPrompt: accepted.storyboard?.beats[0]?.text ?? null, direct, fromStoryboard: true });
  };
  const seedPicture = {
    file: mode === "fill" ? file : null,
    frame: mode === "fill" ? frame : null,
    startImage: mode === "fill" || made?.kept ? null : (made?.job_id ?? null),
    startPicture: mode === "fill" ? null : (made?.kept ?? null), // W86: the kept starting picture
    cast, // #28: the next new scene's pictures use these actors' picture LoRAs
  };

  return (
    <form className="seed" onSubmit={start} data-testid="seed-panel" data-mode={mode}>
      <div className="seed-row">
        <StartModes
          view={startView}
          mode={mode}
          onMode={(m) => {
            setMode(m);
            if (m !== "fill") setJobMode(m);
          }}
        />
        {mode === "fit" && <FitModes view={startView} setView={setStartView} disabled={startRunning} />}
        <span className="seed-file-choice" hidden={mode === "generate"}>
          <input
            ref={fileInput}
            type="file"
            accept={PICKER_ACCEPT}
            data-testid="seed-file"
            className="visually-hidden"
            onChange={(e) => void choose(e.target.files?.[0] ?? null)}
          />
          <button ref={chooseRef} type="button" className="secondary" onClick={() => fileInput.current?.click()}>
            {file ? "Change image" : "Choose image"}
          </button>
          <span className="seed-file" data-testid="seed-file-name">
            {preparing ? "Preparing the image…" : file ? file.name : made?.kept && mode === "fit" ? KEPT_FIT_PICTURE : "No image chosen"}
          </span>
        </span>
      </div>
      {mode !== "generate" && <UploadNotes notes={[fileNote]} problems={[fileProblem]} testId="seed-file-reduced" />}
      {mode !== "fill" && (
        <p className="field-note" data-testid="start-mode-help">
          {MODE_HELP[mode]}
        </p>
      )}
      {startError && <p className="field-error">{startError}</p>}
      {mode === "fill" && file && <SeedFrame file={file} onFrame={setFrame} />}
      <div hidden={mode === "fill"}>
        <StartImage
          active={mode !== "fill"}
          mode={jobMode}
          view={startView}
          setView={setStartView}
          file={file}
          cast={cast}
          onResult={setMade}
          paused={paused}
          kept={kept}
          onRemoveKept={() => void removeKept().catch((err) => setError(errorText(err)))}
        />
      </div>
      {/* W44: with the storyboard open its beats are the opening's action: no second box asks for it. */}
      {!boardOpen && (
      <>
      <textarea
        className="seed-prompt"
        data-testid="seed-prompt"
        rows={2}
        maxLength={MAX_TEXT}
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder="Optional: describe what happens from this image"
        aria-label="Optional seed prompt"
      />
      <p className="field-note" data-testid="seed-prompt-note">
        Blank: the image itself opens the scene. A prompt is the opening action; it cannot change the place or the look.
        {!directorOn && " Director off: sent to LTX exactly as typed."}
      </p>
      <KeyframeSlot
        value={keyframe}
        onChange={setKeyframe}
        // W86: a picture to add needs the opening's picture and words; one kept can always be changed or removed.
        disabled={!keyframe && (!prompt.trim() || (mode === "fill" ? !file : !made))}
        view={keyframesView}
        opening={seedPicture}
        text={prompt}
        direct={!directorOn}
        segments={[]}
        testId="seed-keyframe"
        paused={paused}
        place={place}
        onPlaced={() => void reloadPlace()}
      />
      </>
      )}
      <DraftReferences drafts={drafts} onChange={setDrafts} />
      <DraftActors chosen={cast} drafts={drafts} onChange={setCast} faceOnly={castFaceOnly} onFaceOnly={setCastFaceOnly} />
      {boardOpen && (
        <StoryboardPanel
          scope="new"
          refreshKey={refreshKey}
          keyframes={keyframesView}
          directorOn={directorOn}
          segments={[]}
          onClose={() => setBoardOpen(false)}
          seedPicture={seedPicture}
          onRenderNew={renderBoard}
          snapshot={snapshot}
        />
      )}
      {showDirector && <DirectorNote />}
      <div className="seed-actions">
        {replacing && <span className="field-note">Starting a new scene replaces the current one.</span>}
        {onCancel && (
          <button
            type="button"
            className="secondary"
            data-testid="seed-cancel"
            onClick={() => onCancel()} // W86: closing the panel keeps what it made (Remove clears it)
          >
            Cancel
          </button>
        )}
        {showDirector && <DirectorSwitch on={directorOn} onChange={onDirector} testId="seed-director-switch" />}
        <button
          type="button"
          className={`secondary ${boardOpen ? "active" : ""}`}
          aria-expanded={boardOpen}
          onClick={() => setBoardOpen((open) => !open)}
          data-testid="seed-storyboard"
          title="Plan the new scene in pictures (seconds each), then make its video in one go"
        >
          {boardOpen ? "Close the storyboard" : "Storyboard…"}
        </button>
        {!boardOpen && (
          <button
            type="submit"
            className="primary"
            disabled={!ready || sending || draftProblem !== null}
            {...greyedOut(paused)}
            data-testid="seed-start"
          >
            {sending ? "Uploading…" : "Start scene"}
          </button>
        )}
      </div>
      {note && !error && (
        <p className="field-note" data-testid="seed-waiting">
          {note}
        </p>
      )}
      {error && <p className="field-error">{error}</p>}
    </form>
  );
}
