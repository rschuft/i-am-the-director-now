// An actor's LoRA training: the panel, its progress, the prepared images and the result.

import {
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
  HEALTH_TEXT,
  lossPath,
  lossSummary,
  maskCaption,
  movingAverage,
  preparedHeadline,
  trainingFraction,
  trainingProgressParts,
  trainingSetText,
  trainState,
} from "./castRules";

// --- training ----------------------------------------------------------------------

export interface TrainingPanelProps {
  actor: CastActor;
  view: CastView;
  busy: boolean;
  run: (change: () => Promise<CastView>) => Promise<CastView | null>;
}

export function TrainingPanel({ actor, view, busy, run }: TrainingPanelProps) {
  const training = view.training;
  const running = training?.running ?? null;
  const mine = running && running.actor_id === actor.actor_id ? running : null;
  const last = !mine ? training?.last?.[actor.actor_id] ?? null : null;
  const set = actor.training_set;
  const gate = trainState(set, running, actor.actor_id, Boolean(training?.available));
  const fraction = mine ? trainingFraction(mine) : null;
  return (
    <div className="cast-training" data-testid="actor-training" data-state={mine?.state ?? last?.state ?? ""}>
      <div className="cast-training-head">
        <button
          type="button"
          className="primary small"
          data-testid="actor-train"
          disabled={busy || !gate.enabled}
          title="Train an identity LoRA from this actor's cropped, captioned photos, here on this PC"
          onClick={() => void run(() => trainActor(actor.actor_id))}
        >
          {actor.lora_id && (actor.training_result || actor.lora_id.startsWith(`${actor.actor_id}-`)) ? "Train again" : "Train LoRA"}
        </button>
        {set && (
          <span className="field-note" data-testid="actor-training-set">
            {trainingSetText(set)}
          </span>
        )}
        {mine && (
          <button type="button" className="secondary small" data-testid="actor-train-cancel" disabled={busy} onClick={() => void run(() => cancelTraining())}>
            Cancel
          </button>
        )}
      </div>
      {gate.reason && !mine && (
        <p className={set && !set.can_train ? "field-note" : "ref-warning"} data-testid="actor-train-note">
          {gate.reason}
        </p>
      )}
      {!gate.reason && set?.note && !mine && (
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
            disabled={busy || Boolean(running)}
            title="What a training does with the photos' backgrounds: replaced backgrounds, or a mask that leaves them out of what the LoRA learns, keep it from learning the places the photos were taken"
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
      {mine && (
        <div className="cast-training-progress" role="status" data-testid="actor-train-progress">
          <TrainingStatus job={mine} />
          {fraction !== null && (
            <span className={mine.health === "wrong" ? "cast-training-bar is-wrong" : "cast-training-bar"} aria-hidden="true">
              <span style={{ width: `${Math.round(fraction * 100)}%` }} />
            </span>
          )}
          <span className="field-note" data-testid="actor-train-paused">
            {training?.paused_note ?? "Rendering is paused while training."}
          </span>
        </div>
      )}
      {mine?.prepared && <PreparedView prepared={mine.prepared} when="now" />}
      {!mine && !actor.training_result?.prepared && last?.prepared && <PreparedView prepared={last.prepared} when="last" />}
      {last && (
        <p className={last.state === "failed" ? "field-error" : "field-note"} data-testid="actor-train-result" data-state={last.state}>
          {last.state === "done" ? "" : `${last.label}: `}
          {last.message}
        </p>
      )}
      {!mine && actor.training_result && <TrainingResultView result={actor.training_result} />}
    </div>
  );
}

/** The training's progress line; the health hint has the tooltip, and "wrong" is styled as a warning. */
function TrainingStatus({ job }: { job: TrainingJob }) {
  const { before, health, after } = trainingProgressParts(job);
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
              {(img.background ?? maskCaption(img.mask)) && <figcaption>{img.background ?? maskCaption(img.mask)}</figcaption>}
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

function TrainingResultView({ result }: { result: TrainingResult }) {
  const trend = movingAverage(result.loss, 25);
  const values = result.loss.map((p) => p[1]);
  const lo = values.length ? Math.min(...values) : 0;
  const hi = values.length ? Math.max(...values) : 1;
  const c = result.comparison;
  return (
    <details className="cast-train-result" data-testid="train-result" data-lora={result.lora_id} open>
      <summary>
        What the training learned · {result.lora_id} · {result.steps} steps
      </summary>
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
    </details>
  );
}
