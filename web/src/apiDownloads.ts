// The app's one model download (models/downloads.py): its state, Cancel, Retry and the face-detection answer.

import { call, JSON_HEADERS } from "./apiCore";
import type { ModelsOfferLike } from "./downloadRules";

/** The running download (the model, bytes, %, what it is for) or how the last one ended; null: neither. */
export interface ModelDownload {
  running: boolean;
  state: string; // downloading | verifying | failed | cancelled | dismissed
  operation?: string;
  subject?: string;
  key?: string | null;
  actor_id?: string | null; // a training's
  model?: string;
  index?: number;
  count?: number;
  done_bytes?: number;
  total_bytes?: number;
  percent?: number | null;
  busy?: string;
  message?: string;
  kind?: string;
  offer?: ModelsOfferLike | null; // a failure asks the same question again
}

export function fetchDownload(): Promise<{ download: ModelDownload | null }> {
  return call("/api/downloads");
}

export function cancelDownload(): Promise<{ download: ModelDownload | null }> {
  return call("/api/downloads/cancel", { method: "POST", body: "{}", headers: JSON_HEADERS });
}

export function retryDownload(): Promise<{ download: ModelDownload | null }> {
  return call("/api/downloads/retry", { method: "POST", body: "{}", headers: JSON_HEADERS });
}

/** The length question of a queue restored after a restart (its scene never answered): yes downloads the length
 * model and the queue renders with predicted lengths, no renders it at 10 s. */
export function answerLengthQuestion(download: boolean): Promise<{ download: ModelDownload | null; declined: boolean }> {
  return call("/api/downloads/length", { method: "POST", body: JSON.stringify({ download }), headers: JSON_HEADERS });
}

/** The face-detection question's answer: yes downloads the detector (the waiting pictures get their faces found), no
 * leaves the boxes to draw by hand until the app restarts. */
export function answerDetection(download: boolean): Promise<{ download: ModelDownload | null; declined: boolean }> {
  return call("/api/downloads/detection", { method: "POST", body: JSON.stringify({ download }), headers: JSON_HEADERS });
}
