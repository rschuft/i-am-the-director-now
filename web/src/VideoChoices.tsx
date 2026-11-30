// Settings > Models > Video, simplified (post-S13 W39; the Owner, 2026-11-29: "The models section of the settings
// needs some simplification. It was confusing to pick the version of the video model that I wanted and to turn off the
// two LoRA that fight with it."). Top to bottom: "Video model" (the folder picker only with two or more folders), the
// "Model file" dropdown (every usable transformer file, "Automatic: ..." first, a short "Saved" after a change), the
// text encoder's dropdown (two or more usable files), the optional download, the chosen file's own notes, the plain
// video LoRAs in a fixed order with their switches (remembered per model file) and compact strengths, the 4-bit memory
// line. Every word comes from the API's view (application/models_in_use.video_choices). W59: on a PC with too little
// memory the 4-bit file is recommended under the Model file, with its one action (the download, else the pick).

import { useRef, useState } from "react";
import type { FileChoice, ModelPicker, VideoChoices } from "./api";
import { testId as byTestId, useFocusAfter } from "./focusAfter";
import { pickerChoices } from "./modelRules";
import { StrengthInput } from "./StrengthControl";

type OnPick = (key: string, choice: string | null) => Promise<boolean> | void;
type OnStrength = (key: string, value: number | null) => void;

function FileSelect({
  choice,
  label,
  testId,
  saving,
  saved,
  onPick,
}: {
  choice: FileChoice;
  label: string;
  testId: string;
  saving: boolean;
  saved: string | null;
  onPick: (key: string, choice: string | null) => void;
}) {
  const single = choice.options.length < 2 && choice.selected === null;
  return (
    <div className="video-file" data-testid={testId}>
      <label className="video-file-row">
        <span className="video-file-label">{label}</span>
        {single ? (
          <span className="video-file-single" data-testid={`${testId}-single`}>
            {choice.options[0]?.label ?? choice.automatic}
          </span>
        ) : (
          <select
            data-testid={`${testId}-picker`}
            value={choice.selected ?? ""}
            disabled={saving}
            onChange={(e) => onPick(choice.key, e.target.value === "" ? null : e.target.value)}
          >
            <option value="">{choice.automatic}</option>
            {choice.options.map((o) => (
              <option key={o.name} value={o.name}>
                {o.label}
              </option>
            ))}
          </select>
        )}
      </label>
      {saved && (
        <span className="video-saved" role="status" data-testid={`${testId}-saved`}>
          {saved}
        </span>
      )}
      {choice.fallback && (
        <p className="field-error" data-testid={`${testId}-fallback`}>
          {choice.fallback}
        </p>
      )}
    </div>
  );
}

function FolderPicker({ picker, saving, onPick }: { picker: ModelPicker; saving: boolean; onPick: OnPick }) {
  return (
    <label className="video-file-row">
      <span className="video-file-label">Model folder</span>
      <select
        data-testid="video-model-folder-picker"
        value={picker.selected ?? ""}
        disabled={saving}
        onChange={(e) => onPick(picker.key, e.target.value === "" ? null : e.target.value)}
      >
        {pickerChoices(picker).map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export function VideoChoicesView({
  video,
  saving,
  onPick,
  onStrength,
  download,
}: {
  video: VideoChoices;
  saving: boolean;
  onPick: (key: string, choice: string | null) => Promise<boolean>;
  onStrength?: OnStrength;
  download?: React.ReactNode; // the optional file's Download (rendered by the panel's download offer)
}) {
  const [savedKey, setSavedKey] = useState<string | null>(null);
  const pickFile = (key: string, choice: string | null) => {
    setSavedKey(null);
    void onPick(key, choice).then((ok) => ok && setSavedKey(key));
  };
  // The recommendation goes away once its file is picked: the focus goes on to the Model file list it changed.
  const { container, hold } = useFocusAfter<HTMLDivElement>();
  const picked = useRef(true);
  const [, setPicks] = useState(0);
  const recommended = video.recommendation;
  const useRecommended = (key: string, choice: string) => {
    picked.current = false;
    hold([byTestId("video-model-file-picker")], false, () => picked.current);
    setSavedKey(null);
    void onPick(key, choice).then((ok) => {
      picked.current = true;
      if (ok) setSavedKey(key);
      setPicks((n) => n + 1);
    });
  };
  const switchLora = (key: string, on: boolean) => {
    setSavedKey(null);
    void onPick(key, on ? "off" : "on");
  };
  return (
    <div className="video-choices" data-testid="models-video" ref={container} tabIndex={-1}>
      <p className="field-note models-group-status" data-testid="video-applies">
        {video.applies}
      </p>
      <h4 className="video-heading" data-testid="video-model-heading">
        Video model
      </h4>
      {video.model_picker && <FolderPicker picker={video.model_picker} saving={saving} onPick={onPick} />}
      {video.model_file && (
        <FileSelect
          choice={video.model_file}
          label="Model file"
          testId="video-model-file"
          saving={saving}
          saved={savedKey === video.model_file.key ? video.saved : null}
          onPick={pickFile}
        />
      )}
      {recommended && (
        <div className="video-recommendation" role="note" data-testid="video-recommendation">
          <p>{recommended.text}</p>
          {recommended.pick ? (
            <button
              type="button"
              className="secondary"
              data-testid="video-recommendation-pick"
              disabled={saving}
              onClick={() => recommended.pick && useRecommended(recommended.pick.key, recommended.pick.choice)}
            >
              {recommended.pick.label}
            </button>
          ) : (
            download
          )}
        </div>
      )}
      {(!recommended || recommended.pick) && download}
      {video.text_encoder && (
        <FileSelect
          choice={video.text_encoder}
          label="Text encoder"
          testId="video-text-encoder"
          saving={saving}
          saved={savedKey === video.text_encoder.key ? video.saved : null}
          onPick={pickFile}
        />
      )}
      {video.file_notes.length > 0 && (
        <details className="models-more video-file-notes" data-testid="video-file-notes">
          <summary>{video.file_notes_label}</summary>
          <div className="models-more-body">
            <p className="field-note">{video.file_notes_whose}</p>
            <dl className="video-file-notes-list">
              {video.file_notes.map((n) => (
                <div key={n.key} data-testid={`video-file-note-${n.key}`}>
                  <dt className="muted">{n.key}</dt>
                  <dd>{n.text}</dd>
                </div>
              ))}
            </dl>
          </div>
        </details>
      )}
      {video.memory && (
        <p className="field-note video-memory" data-testid="video-memory">
          {video.memory}
        </p>
      )}
      {video.loras.length > 0 && (
        <>
          <h4 className="video-heading" data-testid="video-loras-heading">
            {video.loras_heading}
          </h4>
          <ul className="video-loras" data-testid="video-loras">
            {video.loras.map((l) => (
              <li key={l.name} className={`video-lora ${l.on ? "on" : "off"}`} data-testid={`video-lora-${l.name}`}>
                <button
                  type="button"
                  role="switch"
                  aria-checked={l.switch.on}
                  aria-label={`${l.name} ${l.switch.on ? "on" : "off"}`}
                  disabled={saving}
                  className={`director-switch small ${l.switch.on ? "on" : "off"}`}
                  data-testid={`video-lora-${l.name}-switch`}
                  onClick={() => switchLora(l.switch.key, l.switch.on)}
                >
                  <span className="switch-track" aria-hidden="true">
                    <span className="switch-thumb" />
                  </span>
                </button>
                <span className="video-lora-name" data-testid={`video-lora-${l.name}-name`}>
                  {l.name}
                </span>
                {onStrength && (
                  <StrengthInput
                    control={l.strength_control}
                    testId={`video-lora-${l.name}-strength`}
                    busy={saving}
                    onSet={onStrength}
                    compact
                  />
                )}
                <span className="muted video-lora-whose" data-testid={`video-lora-${l.name}-whose`}>
                  {l.whose}
                </span>
              </li>
            ))}
          </ul>
          <p className="field-note" data-testid="video-loras-note">
            {video.strength_note}
          </p>
        </>
      )}
    </div>
  );
}
