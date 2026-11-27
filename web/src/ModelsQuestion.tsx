// The one question every operation asks before it downloads a model it needs (models/downloads.py): what needs it,
// each model with its size and the free space of its drive, what No means, and Download / No (or Cancel). Without the
// space there is no Download, only the space needed and Settings > Storage. Training (the Cast) and every other
// operation (ModelsGate) show this same component.

import type { ReactNode } from "react";
import { declineLabel, type ModelsOfferLike, neededModelText } from "./downloadRules";

export interface ModelsQuestionProps {
  offer: ModelsOfferLike;
  testid: string; // its parts are testid-text, -model, -no, -space, -download, -cancel
  busy?: boolean;
  onDownload: () => void;
  onDecline: () => void;
  decline?: string; // the decline button's words (default: "No" where the operation goes on without, else "Cancel")
  children?: ReactNode; // above the question (a failed download's note)
}

export function ModelsQuestion({ offer, testid, busy = false, onDownload, onDecline, decline, children }: ModelsQuestionProps) {
  return (
    <div
      className="models-question cast-train-confirm"
      role="group"
      aria-label="Models needed"
      data-testid={testid}
      data-enough={String(offer.enough_space)}
      data-operation={offer.operation ?? ""}
    >
      {children}
      <p data-testid={`${testid}-text`}>{offer.text}</p>
      <ul className="models-question-models cast-train-confirm-models">
        {offer.models.map((m) => (
          <li key={m.label} data-testid={`${testid}-model`}>
            {neededModelText(m)}
          </li>
        ))}
      </ul>
      {offer.no_text && offer.operation !== "training" && (
        <p className="field-note" data-testid={`${testid}-no`}>
          {offer.no_text}
        </p>
      )}
      {!offer.enough_space && offer.space_text && (
        <p className="ref-warning" data-testid={`${testid}-space`}>
          {offer.space_text}
        </p>
      )}
      <div className="models-question-actions cast-train-confirm-actions">
        {offer.enough_space && (
          <button type="button" className="primary small" data-testid={`${testid}-download`} disabled={busy} onClick={onDownload}>
            Download
          </button>
        )}
        <button type="button" className="secondary small" data-testid={`${testid}-cancel`} disabled={busy} onClick={onDecline}>
          {decline ?? declineLabel(offer)}
        </button>
      </div>
    </div>
  );
}
