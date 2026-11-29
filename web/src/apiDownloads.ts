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
  licenses?: { repo: string; url: string }[]; // an access failure's license pages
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
 * model and the queue renders with predicted lengths, no renders it at the longest. */
export function answerLengthQuestion(download: boolean): Promise<{ download: ModelDownload | null; declined: boolean }> {
  return call("/api/downloads/length", { method: "POST", body: JSON.stringify({ download }), headers: JSON_HEADERS });
}

/** W17: the director question a Cast photo's caption asked: yes downloads the director's model, starts the director
 * and drafts the waiting captions; no drafts nothing until the app restarts. */
export function answerDirector(download: boolean): Promise<{ download: ModelDownload | null; declined: boolean }> {
  return call("/api/downloads/director", { method: "POST", body: JSON.stringify({ download }), headers: JSON_HEADERS });
}

/** The face-detection question's answer: yes downloads the detector (the waiting pictures get their faces found), no
 * leaves the boxes to draw by hand until the app restarts. */
export function answerDetection(download: boolean): Promise<{ download: ModelDownload | null; declined: boolean }> {
  return call("/api/downloads/detection", { method: "POST", body: JSON.stringify({ download }), headers: JSON_HEADERS });
}

// --- the Hugging Face sign-in (W16c) ---------------------------------------------------------------------------------

/** Signed in to Hugging Face (the account name) or not; never the token. */
export interface HubStatus {
  available: boolean;
  signed_in: boolean;
  name: string | null;
  tokens_url?: string;
  error?: string | null;
}

export function fetchHub(): Promise<HubStatus> {
  return call("/api/settings/hub");
}

/** Sign in with an access token: the server checks it with Hugging Face and stores it with the Hub library's own
 * login; the answer is the status (never the token). */
export function signInHub(token: string): Promise<HubStatus> {
  return call("/api/settings/hub/sign-in", { method: "POST", body: JSON.stringify({ token }), headers: JSON_HEADERS });
}

export function signOutHub(): Promise<HubStatus> {
  return call("/api/settings/hub/sign-out", { method: "POST", body: "{}", headers: JSON_HEADERS });
}
