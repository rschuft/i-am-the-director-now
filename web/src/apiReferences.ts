// The scene's reference images.

import { call, JSON_HEADERS } from "./apiCore";
import type { PictureBox, ReferencesView } from "./apiState";

// --- scene references -----------------------------------------------------------

export function addReference(file: File, label: string, role: "subject" | "background", faceOnly = false): Promise<ReferencesView> {
  const form = new FormData();
  form.append("image", file, file.name || "reference");
  form.append("label", label);
  form.append("role", role);
  if (faceOnly && role === "subject") form.append("face_only", "true"); // added with Face & hair on
  return call<ReferencesView>("/api/references", { method: "POST", body: form });
}

export function replaceReference(refId: string, file: File): Promise<ReferencesView> {
  const form = new FormData();
  form.append("image", file, file.name || "reference");
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}/image`, { method: "PUT", body: form });
}

export function editReference(refId: string, change: { label?: string; role?: string }): Promise<ReferencesView> {
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}`, {
    method: "PATCH",
    body: JSON.stringify(change),
    headers: { "Content-Type": "application/json" },
  });
}

export function removeReference(refId: string): Promise<ReferencesView> {
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}`, {
    method: "DELETE",
    body: "{}", // a state-changing request declares its body (the loopback guard)
    headers: { "Content-Type": "application/json" },
  });
}

export function reorderReferences(order: string[]): Promise<ReferencesView> {
  return call<ReferencesView>("/api/references/order", {
    method: "PUT",
    body: JSON.stringify({ order }),
    headers: { "Content-Type": "application/json" },
  });
}

/** Bind a subject to a loaded identity LoRA, or unbind it (``null``), from the next segment. */
export function bindReferenceLora(refId: string, lora: string | null): Promise<ReferencesView> {
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}/lora`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lora }),
  });
}

/** Fill a subject of the current scene from a cast actor (from the next segment), with Face & hair on or off. */
export function addActorReference(actorId: string, faceOnly = false): Promise<ReferencesView> {
  return call<ReferencesView>("/api/references/actor", {
    method: "POST",
    body: JSON.stringify(faceOnly ? { actor: actorId, face_only: true } : { actor: actorId }),
    headers: JSON_HEADERS,
  });
}

/** Choose the person a reference picture is for: a face found in it, or a box drawn on it (from the next segment). */
export function pickReferencePerson(refId: string, pick: { face: number } | { box: PictureBox }): Promise<ReferencesView> {
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}/person`, {
    method: "PUT",
    body: JSON.stringify(pick),
    headers: JSON_HEADERS,
  });
}

/** A subject's Face & hair switch (from the next segment). */
export function setReferenceFaceOnly(refId: string, on: boolean): Promise<ReferencesView> {
  return call<ReferencesView>(`/api/references/${encodeURIComponent(refId)}/face-only`, {
    method: "PUT",
    body: JSON.stringify({ on }),
    headers: JSON_HEADERS,
  });
}
