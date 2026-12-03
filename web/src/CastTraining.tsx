// An actor's LoRA training: the panel, its progress, the prepared images and the result; before it, the question
// and the download of the models the training needs when they are not on disk (training/downloads.py).

import { useState } from "react";
import {
  ApiError,
  cancelTraining,
  type CastActor,
  type CastView,
  type PreparedImages,
  setTrainingBackgrounds,
  trainActor,
  type TrainingJob,
  type TrainingResult,
} from "./api";
import {
  downloadFraction,
  downloadProgressText,
  HEALTH_TEXT,
  leftOutText,
  lossPath,
  lossSummary,
  maskCaption,
  type ModelsOfferLike,
  modelsOfferFrom,
  movingAverage,
  nextPartText,
  partResultLines,
  pictureTrainState,
  preparedHeadline,
  trainButtonText,
  trainingFraction,
  trainingProgressParts,
  trainingSetText,
  trainState,
} from "./castRules";
import { ModelsQuestion } from "./ModelsQuestion";
import { greyedOut } from "./PauseLine";
import { pausedNext } from "./storyboardRules";

// --- training ----------------------------------------------------------------------

export interface TrainingPanelProps {
  actor: CastActor;
  view: CastView;
  busy: boolean;
  run: (change: () => Promise<CastView>) => Promise<CastView | null>;
  paused: string | null; // why rendering is paused: no other training starts
}

export function TrainingPanel({ actor, view, busy, run, paused }: TrainingPanelProps) {
  const training = view.training;
  const running = training?.running ?? null;
  const mine = running && running.actor_id === actor.actor_id ? running : null;
  const last = !mine ? training?.last?.[actor.actor_id] ?? null : null;
  const lastPicture = !mine ? training?.last_picture?.[actor.actor_id] ?? null : null; // W87: the picture LoRA's
  const both = Boolean(training?.picture); // Train trains the video LoRA, then the picture LoRA
  const set = actor.training_set;
  const download = training?.download ?? null;
  const gate = trainState(set, running, actor.actor_id, Boolean(training?.available), download);
  const waits = gate.enabled ? paused : null; // another job has the whole GPU (its own training says so itself)
  const reason = waits === null ? gate.reason : pausedNext(waits);
  const fraction = mine ? trainingFraction(mine) : null;
  // The download of the models this actor's training needs: running, or how it ended (failed / cancelled).
  const myDownload = download && download.actor_id === actor.actor_id ? download : null;
  const downloading = myDownload?.running ? myDownload : null;
  const failed = myDownload && !myDownload.running && myDownload.state === "failed" ? myDownload : null;
  const ended = myDownload && !myDownload.running && myDownload.state === "cancelled" ? myDownload : null;
  const [asked, setAsked] = useState<ModelsOfferLike | null>(null); // the question of the last Train press
  const [askedPictureOnly, setAskedPictureOnly] = useState(false); // ... and which of the two buttons asked it
  const offer = downloading ? null : (asked ?? failed?.offer ?? null);
  const downloadFill = downloading ? downloadFraction(downloading) : null;
  const picture = pictureTrainState(gate, Boolean(actor.lora_id), both);

  // Train: the server asks first when models are missing (409 with the question); Download is the yes.
  const train = (withDownload: boolean, pictureOnly: boolean) =>
    run(async () => {
      try {
        const next = await trainActor(actor.actor_id, withDownload, pictureOnly);
        setAsked(null);
        return next;
      } catch (err) {
        const question = err instanceof ApiError ? modelsOfferFrom(err.body) : null;
        if (!question || !(err instanceof ApiError)) throw err;
        setAsked(question);
        setAskedPictureOnly(pictureOnly);
        return err.body as CastView; // the refusal carries the cast view: nothing changed
      }
    });
  // Cancel in the question: nothing is created, queued or downloaded (a failure's note is dismissed).
  const decline = () => {
    setAsked(null);
    if (failed) void run(() => cancelTraining());
  };
  return (
    <div className="cast-training" data-testid="actor-training" data-state={mine?.state ?? last?.state ?? ""}>
      <div className="cast-training-head">
        <button
          type="button"
          className="primary small"
          data-testid="actor-train"
          disabled={busy || !gate.enabled || Boolean(downloading)}
          title={
            both
              ? "Train this actor's video LoRA (for scenes), then their picture LoRA (for Generate and keyframe pictures), from the cropped, captioned photos, here on this PC"
              : "Train an identity LoRA from this actor's cropped, captioned photos, here on this PC"
          }
          {...greyedOut(waits)}
          onClick={() => void train(false, false)}
        >
          {trainButtonText(Boolean(actor.lora_id && (actor.training_result || actor.lora_id.startsWith(`${actor.actor_id}-`))), both)}
        </button>
        {picture.shown && (
          <button
            type="button"
            className="secondary small"
            data-testid="actor-train-picture"
            disabled={busy || !picture.enabled || Boolean(downloading)}
            title="Train only this actor's picture LoRA (for Generate and keyframe pictures), here on this PC; their video LoRA stays as it is"
            {...greyedOut(waits)}
            onClick={() => void train(false, true)}
          >
            Train the picture LoRA
          </button>
        )}
        {set && (
          <span className="field-note" data-testid="actor-training-set">
            {trainingSetText(set)}
          </span>
        )}
        {(mine || downloading) && (
          <button type="button" className="secondary small" data-testid="actor-train-cancel" disabled={busy} onClick={() => void run(() => cancelTraining())}>
            Cancel
          </button>
        )}
      </div>
      {offer && !mine && (
        // The one question every operation asks (ModelsQuestion), here where Train was pressed.
        <ModelsQuestion
          offer={offer}
          testid="actor-train-confirm"
          busy={busy}
          decline="Cancel"
          onDownload={() => void train(true, asked ? askedPictureOnly : false)}
          onDecline={decline}
        >
          {failed && (
            <p className="field-error" data-testid="actor-train-download-failed" data-kind={failed.kind}>
              {failed.message}
            </p>
          )}
        </ModelsQuestion>
      )}
      {downloading && (
        <div className="cast-training-progress" role="status" data-testid="actor-train-download-progress" data-state={downloading.state}>
          <span data-testid="actor-train-download-status">{downloadProgressText(downloading)}</span>
          {downloadFill !== null && (
            <span className="cast-training-bar" aria-hidden="true">
              <span style={{ width: `${Math.round(downloadFill * 100)}%` }} />
            </span>
          )}
          <span className="field-note">The training starts when every model is downloaded and verified; scenes keep rendering meanwhile.</span>
        </div>
      )}
      {failed && !offer && (
        <p className="field-error" data-testid="actor-train-download-failed" data-kind={failed.kind}>
          {failed.message}
        </p>
      )}
      {ended && !offer && (
        <p className="field-note" data-testid="actor-train-download-note">
          {ended.message}
        </p>
      )}
      {reason && !mine && (
        <p className={set && !set.can_train ? "field-note" : "ref-warning"} data-testid="actor-train-note">
          {reason}
        </p>
      )}
      {!reason && set?.note && !mine && (
        <p className="ref-warning" data-testid="actor-train-note">
          {set.note}
        </p>
      )}
      {training?.backgrounds && (
        <label className="cast-backgrounds field-note" data-testid="actor-train-backgrounds">
          Photo backgrounds{" "}
          <select
            value={training.backgrounds.mode}
            data-testid="actor-train-backgrounds-mode"
            disabled={busy || Boolean(running) || Boolean(download?.running)}
            title="How a training treats the photos' backgrounds: replacing or masking them keeps the LoRA from learning the places the photos were taken; Face and hair only also keeps it from learning the clothes"
            onChange={(e) => {
              const mode = e.currentTarget.value;
              void run(() => setTrainingBackgrounds(mode));
            }}
          >
            {training.backgrounds.modes.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
                {m.id === training.backgrounds?.default ? " (default)" : ""}
              </option>
            ))}
          </select>
          {training.backgrounds.mode !== "keep" && !training.backgrounds.available && (
            <span className="ref-warning" data-testid="actor-train-backgrounds-note">
              {" "}
              {training.backgrounds.note}
            </span>
          )}
        </label>
      )}
      {!mine && training?.backgrounds?.mode === "face" && leftOutText(training.face_plans?.[actor.actor_id]) && (
        <p className="ref-warning" data-testid="actor-train-left-out">
          {leftOutText(training.face_plans?.[actor.actor_id])}
        </p>
      )}
      {mine && (
        <div className="cast-training-progress" role="status" data-testid="actor-train-progress">
          <TrainingStatus job={mine} />
          {fraction !== null && (
            <span className={mine.health === "wrong" ? "cast-training-bar is-wrong" : "cast-training-bar"} aria-hidden="true">
              <span style={{ width: `${Math.round(fraction * 100)}%` }} />
            </span>
          )}
          {training?.paused_note && (
            <span className="field-note" data-testid="actor-train-paused">
              {training.paused_note}
            </span>
          )}
        </div>
      )}
      {mine?.prepared && <PreparedView prepared={mine.prepared} when="now" />}
      {!mine && !actor.training_result?.prepared && last?.prepared && <PreparedView prepared={last.prepared} when="last" />}
      {partResultLines(last, lastPicture, both).map((line) => (
        // One line per LoRA (W87): each part's last job.
        <p
          key={line.part}
          className={line.state === "failed" ? "field-error" : "field-note"}
          data-testid={line.part === "picture" ? "actor-train-picture-result" : "actor-train-result"}
          data-state={line.state}
        >
          {line.text}
        </p>
      ))}
      {!mine && (actor.training_result || actor.picture_training_result) && (
        <TrainingResultView result={actor.training_result ?? null} picture={actor.picture_training_result ?? null} />
      )}
    </div>
  );
}

/** The training's progress line; the health hint has the tooltip, and "wrong" is styled as a warning. */
function TrainingStatus({ job }: { job: TrainingJob }) {
  const { before, health, after } = trainingProgressParts(job);
  const next = nextPartText(job);
  return (
    <span data-testid="actor-train-status" data-health={health ?? undefined}>
      {before}
      {health && (
        <>
          {" · "}
          <span
            className={`cast-training-health is-${health}`}
            data-testid="actor-train-health"
            title={HEALTH_TEXT[health].title}
          >
            {HEALTH_TEXT[health].text}
          </span>
        </>
      )}
      {after && ` · ${after}`}
      {next && `. ${next}`}
    </span>
  );
}

// --- the prepared training images -----------------------------------------------------

function PreparedView({ prepared, when }: { prepared: PreparedImages; when: "now" | "last" | "result" }) {
  const replaced = prepared.used !== "keep";
  return (
    <div className="cast-prepared" data-testid="train-prepared" data-used={prepared.used} data-mode={prepared.mode}>
      <p className={replaced || !prepared.reason ? "field-note" : "ref-warning"} data-testid="train-prepared-head">
        {preparedHeadline(prepared, when)}
      </p>
      {prepared.left_out_note && (
        <p className="ref-warning" data-testid="train-prepared-left-out">
          {prepared.left_out_note}
        </p>
      )}
      {replaced && (
        <div className="cast-prepared-grid">
          {prepared.images.map((img) => (
            <figure
              key={img.photo_id}
              data-testid="train-prepared-image"
              data-photo={img.photo_id}
              data-guarded={img.mask ? String(img.mask.guarded) : undefined}
            >
              <img src={img.url} alt={`${img.mask ? "Loss mask of training image" : "Prepared training image"} ${img.photo_id}`} loading="lazy" />
              {(img.background ?? maskCaption(img.mask, prepared.used)) && <figcaption>{img.background ?? maskCaption(img.mask, prepared.used)}</figcaption>}
            </figure>
          ))}
        </div>
      )}
    </div>
  );
}

// --- the training result ------------------------------------------------------------

const CURVE_W = 320;

const CURVE_H = 96;

function TrainingResultView({ result, picture }: { result: TrainingResult | null; picture: TrainingResult | null }) {
  const shown = result ?? picture;
  if (!shown) return null;
  return (
    <details className="cast-train-result" data-testid="train-result" data-lora={shown.lora_id} open>
      <summary>
        What the training learned · {shown.lora_id} · {shown.steps} steps
      </summary>
      {result && <VideoResult result={result} />}
      {picture && <PictureResult result={picture} titled={result !== null} />}
    </details>
  );
}

/** W87: what the picture LoRA learned: the with/without pair, made by the app's image model, and its loss. */
function PictureResult({ result, titled }: { result: TrainingResult; titled: boolean }) {
  const c = result.comparison;
  return (
    <div className="cast-picture-result" data-testid="train-picture-result" data-lora={result.lora_id}>
      {titled && (
        <p className="field-note cast-picture-result-head">
          Picture LoRA · {result.lora_id} · {result.steps} steps
        </p>
      )}
      {c && (
        <div className="cast-compare" data-testid="train-picture-compare">
          <figure>
            <img src={c.without_url} data-testid="train-picture-without" alt="Made without the picture LoRA" width={c.width} height={c.height} loading="lazy" />
            <figcaption>Without the picture LoRA</figcaption>
          </figure>
          <figure>
            <img src={c.with_url} data-testid="train-picture-with" alt="Made with the picture LoRA" width={c.width} height={c.height} loading="lazy" />
            <figcaption>With the picture LoRA</figcaption>
          </figure>
          <p className="field-note cast-compare-note" data-testid="train-picture-compare-prompt">
            Same prompt and seed {c.seed}, {c.width}×{c.height}, made by the app's image model{c.made_with ? ` (${c.made_with})` : ""}: “{c.prompt}”
          </p>
        </div>
      )}
      <p className="field-note" data-testid="train-picture-loss">
        {lossSummary(result.loss, 25) ?? "No loss recorded."} · steps 1–{result.steps}
      </p>
    </div>
  );
}

function VideoResult({ result }: { result: TrainingResult }) {
  const trend = movingAverage(result.loss, 25);
  const values = result.loss.map((p) => p[1]);
  const lo = values.length ? Math.min(...values) : 0;
  const hi = values.length ? Math.max(...values) : 1;
  const c = result.comparison;
  return (
    <>
      {c && (
        <div className="cast-compare" data-testid="train-compare">
          <figure>
            <video src={c.without_url} data-testid="train-without" autoPlay muted loop playsInline width={c.width} height={c.height} />
            <figcaption>Without the LoRA (step {c.without_step})</figcaption>
          </figure>
          <figure>
            <video src={c.with_url} data-testid="train-with" autoPlay muted loop playsInline width={c.width} height={c.height} />
            <figcaption>With the LoRA (step {c.with_step})</figcaption>
          </figure>
          <p className="field-note cast-compare-note" data-testid="train-compare-prompt">
            Same prompt and seed {c.seed}, {c.width}×{c.height}, {c.frames} frames, rendered by the trainer on {result.model}: “{c.prompt}”
          </p>
        </div>
      )}
      <div className="cast-loss" data-testid="train-loss">
        <svg viewBox={`0 0 ${CURVE_W} ${CURVE_H}`} width={CURVE_W} height={CURVE_H} role="img" aria-label="Training loss by step">
          <path d={lossPath(result.loss, CURVE_W, CURVE_H, lo, hi)} className="cast-loss-raw" />
          <path d={lossPath(trend, CURVE_W, CURVE_H, lo, hi)} className="cast-loss-trend" />
        </svg>
        <span className="field-note">
          {lossSummary(result.loss, 25) ?? "No loss recorded."} · steps 1–{result.steps}
          {result.added_s !== null ? ` · the samples added ${Math.round(result.added_s)} s` : ""}
        </span>
      </div>
      {result.prepared && <PreparedView prepared={result.prepared} when="result" />}
      {result.samples.length > 0 && (
        <div className="cast-samples" data-testid="train-samples">
          {result.samples.map((s) => (
            <figure key={s.step} data-testid="train-sample" data-step={s.step}>
              <video src={s.url} autoPlay muted loop playsInline />
              <figcaption>Step {s.step}</figcaption>
            </figure>
          ))}
        </div>
      )}
    </>
  );
}
