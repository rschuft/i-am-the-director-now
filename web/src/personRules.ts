// The person a reference picture is for, and Face only: what the reference card says (pure).
// The server finds the faces, applies the Cast's box rules and cuts the crops (domain/references.py).

import type { ReferencePersonView } from "./apiState";

/** The Face only switch's help (its title): what it does, in plain words. */
export const FACE_ONLY_HELP =
  "Face only: the director describes only this person's face, hair, age and build, and identity hold uses only the " +
  "face. Their clothes come from the scene or from your words.";

/** What the reference card's person line says: the hint when something is to do, else what is used. */
export function personText(person: ReferencePersonView | null | undefined, actor = false): string | null {
  if (!person) return null;
  if (person.hint) return person.hint;
  if (person.uses === "face") return "Face only: the face and hair are used";
  if (actor) return null; // an actor's picture is the actor's crop already
  if (person.uses === "person") {
    if (person.face === null) return "Uses the box you drew";
    if (person.origin === "proposed") return "One person found: only they are used";
    return `Uses person ${person.face + 1} (the box shown)`;
  }
  return null;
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
