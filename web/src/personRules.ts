// The person a reference picture is for, and Face & hair: what the reference card says (pure).
// The server finds the faces, applies the Cast's box rules and cuts the crops (domain/references.py).
// "Face & hair" is the page's one name for a subject's switch (the API and the records call it face_only).

import type { ReferencePersonView } from "./apiState";

/** The switch's name, wherever a subject's switch is shown (the new scene's references and actors, the add rows and
 * the reference cards). */
export const FACE_HAIR = "Face & hair";

/** The Face & hair switch's help (its title): what it does, in plain words. */
export const FACE_ONLY_HELP =
  "Face & hair: the director describes only this person's face, hair, age and build, and identity hold uses only the " +
  "face and hair. Their clothes come from the scene or from your words. Without a face found in the picture, the " +
  "whole picture is used.";

/** Whether a subject's Face & hair switch is on with no face crop to use (no face found, no face detector, or a box
 * drawn with no face in it), not just waiting for the Owner to pick one of several people. */
export function faceHairMissing(person: ReferencePersonView | null | undefined): boolean {
  if (!person || !person.face_only || person.uses === "face") return false;
  return !(person.faces.length > 1 && person.face === null && person.box === null);
}

/** What the card says of a Face & hair switch with no face crop to use (``faceHairMissing``). */
export function faceHairMissingText(person: ReferencePersonView, actor = false): string {
  const why =
    person.box && person.faces.length > 0
      ? "No face in the box you drew"
      : person.detected || person.faces.length > 0
        ? "No face found"
        : "No face detector";
  const used = person.box ? "the box you drew is used" : "the whole picture is used";
  const narrow = !actor && !person.box ? " (draw a box around the person to narrow it)" : "";
  return `${why}, so ${FACE_HAIR} cannot keep just the face: ${used}${narrow}`;
}

/** What the reference card's person line says: the hint when something is to do, else what is used. */
export function personText(person: ReferencePersonView | null | undefined, actor = false): string | null {
  if (!person) return null;
  if (faceHairMissing(person)) return faceHairMissingText(person, actor);
  if (person.hint) return person.face_only ? `${person.hint} (${FACE_HAIR} then uses their face)` : person.hint;
  if (person.uses === "face") return `${FACE_HAIR}: the face and hair are used`;
  if (actor) return null; // an actor's picture is the actor's crop already
  if (person.uses === "person") {
    if (person.face === null) return "Uses the box you drew";
    if (person.origin === "proposed") return "One person found: only they are used";
    return `Uses person ${person.face + 1} (the box shown)`;
  }
  return null;
}

/** Whether the person line asks for attention (shown as a reason, read out as a status). */
export function personAttention(person: ReferencePersonView | null | undefined): boolean {
  return Boolean(person?.hint) || faceHairMissing(person);
}

/** Whether the card offers the picker: a subject's own picture (an actor's is chosen in the Cast). */
export function canPick(slot: { role: string; actor_id?: string | null; url: string | null }): boolean {
  return slot.role === "subject" && !slot.actor_id && slot.url !== null;
}

/** Whether the picker opens by itself: several people and none picked yet, or no face and no box. */
export function pickerOpen(person: ReferencePersonView | null | undefined): boolean {
  return Boolean(person?.hint);
}

/** The picker's title: what it is for now. */
export function pickerTitle(person: ReferencePersonView): string {
  if (person.faces.length > 1) return person.box ? "Change the person" : "Pick the person";
  return person.box ? "The person's box" : "Draw the person's box";
}

/** A face marker's accessible name. */
export function faceLabel(index: number, chosen: number | null): string {
  return chosen === index ? `Person ${index + 1} (picked)` : `Person ${index + 1}: pick this person`;
}
