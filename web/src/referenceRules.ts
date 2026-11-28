// Scene reference images: the set's rules as the page checks them before sending (pure).
// The server checks the same rules again (domain/references.py); these only spare a round trip.

import type { ReferencePersonView } from "./apiState";
import { FACE_HAIR, faceHairMissing } from "./personRules";

export type ReferenceRole = "subject" | "background";

// The limits the server applies (GET /api/page-rules, server/page_rules.py); these are safe defaults until the
// page has loaded them (pageRules.ts).
export let MAX_REFERENCES = 5;
export let MAX_SUBJECTS = 4;
export let MAX_LABEL_CHARS = 40;

/** Takes the server's reference limits (``references`` of GET /api/page-rules). */
export function applyReferenceRules(rules: { max_references: number; max_subjects: number; label_chars: number }): void {
  MAX_REFERENCES = rules.max_references;
  MAX_SUBJECTS = rules.max_subjects;
  MAX_LABEL_CHARS = rules.label_chars;
}
export const USE_NOTE = "Used for the scene description; identity hold needs the reference adapter";

/** The panel's status line (the server's identity-hold status), ending in exactly one full stop. */
export function statusLine(status: string | null | undefined): string {
  const text = (status || USE_NOTE).trim().replace(/[.\s]+$/, "");
  return `${text}. Changes apply from the next segment.`;
}

/** What the Settings switch says about identity hold and its mechanism. */
export function identityHoldNote(
  hold: { enabled: boolean; available: boolean; note?: string; mechanism?: string | null } | null | undefined,
): string {
  if (!hold || !hold.available) {
    const reason = (hold?.note || "No reference adapter is installed.").replace(
      /^Identity hold( \(Ingredients\))? is unavailable:\s*/,
      "",
    );
    return `Unavailable: ${reason}`;
  }
  if (!hold.enabled) {
    return "Off: the reference images only feed the scene's description. On, they also guide every render.";
  }
  return hold.mechanism === "ingredients"
    ? "On: from the next segment, a reference sheet of the scene's reference images (or the starting image) guides every render."
    : "On: from the next segment, the scene's reference images (or the starting image) guide every render through the reference adapter.";
}

/** The mechanisms the Owner can choose between: offered only when more than one loaded. */
export function choosableMechanisms<M extends { available: boolean }>(mechanisms: M[] | null | undefined): M[] {
  const usable = (mechanisms ?? []).filter((m) => m.available);
  return usable.length > 1 ? usable : [];
}

/** The measured limitation shown under the switch while the adapter is available (I5 measurement). */
export const IDENTITY_HOLD_CAVEAT =
  "Experimental, off by default: in its test it kept the opening face closer for a few segments, but faces still drifted and darkened.";

export interface LabelledRole {
  label: string;
  role: ReferenceRole;
}

/** The label as the server stores it: whitespace collapsed and trimmed. */
export function normalizedLabel(label: string): string {
  return label.split(/\s+/).filter(Boolean).join(" ");
}

// (the Owner's request of 2026-11-24): the name is optional, and the same name is the same person.
// The server fills a blank name ("Person 1", "Background") and groups photos by name (domain/references.py);
// these rules mirror it so the page can show the name a blank gets and the photos of one person.

/** The panel's one line on what the name is for. */
export const LABEL_HELP =
  "Names are optional: use the one you'll type in your directions, and the same name for more photos of one person.";

// The letters whose full case folding (Python's str.casefold, the server's) is not their lower case.
const FOLDS: Record<string, string> = {
  "ß": "ss", "ẞ": "ss", "ς": "σ", "ſ": "s", "µ": "μ",
  "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
};

/** ``text`` case-folded as the server folds it (``str.casefold``), independent of the browser's language. */
export function caseFolded(text: string): string {
  return text.toLowerCase().replace(/[ßẞςſµﬀ-ﬆ]/g, (ch) => FOLDS[ch] ?? ch);
}

/** What makes two names the same person: trimmed, whitespace collapsed, case-folded (the server's person_key). */
export function personKey(label: string): string {
  return caseFolded(normalizedLabel(label));
}

/**
 * The names the server stores for ``items`` (in order): a typed name as typed, a blank subject "Person <n>" by its
 * person's place (skipping a number a typed name uses), a blank background "Background".
 */
export function filledLabels(items: LabelledRole[]): string[] {
  const out = items.map((i) => normalizedLabel(i.label));
  const used = new Set(out.filter(Boolean).map(personKey));
  const seen = new Set<string>();
  let place = 0;
  items.forEach((item, n) => {
    if (item.role !== "subject") return;
    const key = personKey(item.label);
    if (key && seen.has(key)) return; // one more photo of a person already counted
    if (key) seen.add(key);
    place += 1;
    if (key) return;
    let k = place;
    while (used.has(personKey(`Person ${k}`))) k += 1;
    out[n] = `Person ${k}`;
    used.add(personKey(out[n]));
  });
  items.forEach((item, n) => {
    if (item.role !== "background" || out[n]) return;
    let label = "Background";
    for (let k = 2; used.has(personKey(label)); k += 1) label = `Background ${k}`;
    used.add(personKey(label));
    out[n] = label;
  });
  return out;
}

/** How many photos the person of each item has (1 for the background and for a person with one photo). */
export function photoCounts(items: LabelledRole[]): number[] {
  const labels = filledLabels(items);
  const counts = new Map<string, number>();
  items.forEach((item, n) => {
    if (item.role === "subject") counts.set(personKey(labels[n]), (counts.get(personKey(labels[n])) ?? 0) + 1);
  });
  return items.map((item, n) => (item.role === "subject" ? (counts.get(personKey(labels[n])) ?? 1) : 1));
}

/** The chip of a person with several photos ("2 photos of Anna"), or null. */
export function personChip(items: LabelledRole[], index: number): string | null {
  const count = photoCounts(items)[index];
  return count > 1 ? `${count} photos of ${filledLabels(items)[index]}` : null;
}

/** How many people the set shows (each subject name once; an unnamed photo is a person of its own). */
export function persons(items: LabelledRole[]): number {
  const labels = filledLabels(items);
  return new Set(items.flatMap((item, n) => (item.role === "subject" ? [personKey(labels[n])] : []))).size;
}

/**
 * Why one name is not acceptable for a reference of ``role`` among ``others`` (the rest of the set), or null.
 * Blank is fine (it is filled), and so is a name another subject has (the same person); a background's name is
 * never a person's.
 */
export function labelProblem(label: string, role: ReferenceRole, others: LabelledRole[]): string | null {
  const text = normalizedLabel(label);
  if (!text) return null;
  if (text.length > MAX_LABEL_CHARS) return `A name is at most ${MAX_LABEL_CHARS} characters.`;
  if (/[<>{}\u0000-\u001f\u007f]/.test(text)) return "A name cannot contain < > { } or control characters.";
  const key = personKey(text);
  const clash = others.some((o) => o.role !== role && (o.role === "background" || role === "background") && personKey(o.label) === key);
  if (clash) return `“${text}” is a person's name: give the background another one.`;
  return null;
}

/** Why a whole set is not acceptable, or null. */
export function setProblem(items: LabelledRole[]): string | null {
  if (items.length > MAX_REFERENCES) return `A scene has at most ${MAX_REFERENCES} references.`;
  if (persons(items) > MAX_SUBJECTS) return `At most ${MAX_SUBJECTS} people (photos with the same name are one person).`;
  if (items.filter((i) => i.role === "background").length > 1) return "At most one reference is the background.";
  for (let i = 0; i < items.length; i++) {
    const others = items.filter((_, j) => j !== i);
    const problem = labelProblem(items[i].label, items[i].role, others);
    if (problem) return problem;
  }
  return null;
}

/** Whether one more reference of ``role`` (named ``label``; blank: a new person) fits the set. */
export function canAdd(items: LabelledRole[], role: ReferenceRole, label = ""): boolean {
  if (items.length >= MAX_REFERENCES) return false;
  if (role === "background") return items.filter((i) => i.role === "background").length < 1;
  const key = personKey(label);
  const labels = filledLabels(items);
  if (key && items.some((item, n) => item.role === "subject" && personKey(labels[n]) === key)) return true;
  return persons(items) < MAX_SUBJECTS;
}

/** ``list`` with the item at ``index`` moved by ``delta`` places (clamped); a new array. */
export function moved<T>(list: readonly T[], index: number, delta: number): T[] {
  const out = [...list];
  const target = Math.max(0, Math.min(out.length - 1, index + delta));
  if (index < 0 || index >= out.length || target === index) return out;
  const [item] = out.splice(index, 1);
  out.splice(target, 0, item);
  return out;
}

/** The one-line summary of the panel: the names in slot order (a person once, with its photos), or the default; a
 * subject with Face & hair on and no face found says so (the panel may be closed). */
export function summaryText(
  slots: { label: string; status: string; role?: string; person?: ReferencePersonView | null }[],
  implicitLabel: string,
): string {
  if (slots.length === 0) return `None: the ${implicitLabel.toLocaleLowerCase()} is reference 1`;
  const items = slots.map((s) => ({ label: s.label, role: (s.role ?? "subject") as ReferenceRole }));
  const counts = photoCounts(items);
  const shown = new Set<string>();
  const parts: string[] = [];
  slots.forEach((s, n) => {
    const key = `${items[n].role}:${personKey(s.label)}`;
    if (s.status !== "ok") parts.push(`${s.label} (${s.status})`);
    else if (items[n].role === "subject" && faceHairMissing(s.person)) parts.push(`${s.label} (${FACE_HAIR}: no face found)`);
    else if (!shown.has(key)) parts.push(counts[n] > 1 ? `${s.label} (${counts[n]} photos)` : s.label);
    shown.add(key);
  });
  return parts.join(" · ");
}

export function roleText(role: string): string {
  return role === "background" ? "Background" : "Subject";
}

export function statusText(status: string): string | null {
  if (status === "missing") return "Image missing: left out of new segments";
  if (status === "altered") return "Image changed on disk: left out of new segments";
  return null;
}

// --- identity LoRA bindings ---------------------------------------------------------

/** What binding does, in the page's words (the server's ``references.LORA_EFFECT_NOTE`` without "director on"). */
export const LORA_EFFECT_NOTE =
  "An actor's LoRA is used only in the segments that actor is in (adding or removing such an actor reloads the video model once, before the next segment); binding adds the trigger to that person's description.";

interface BindableSlot {
  label: string;
  role: string;
  status: string;
  lora?: { id: string; trigger: string | null; status: string } | null;
}

/** The triggers a direct prompt could carry: each usable subject bound to a loaded LoRA with a trigger. */
export function boundTriggers(slots: BindableSlot[]): { label: string; trigger: string }[] {
  const out: { label: string; trigger: string }[] = [];
  const seen = new Set<string>(); // a person with several photos once
  for (const s of slots) {
    if (s.role === "subject" && s.status === "ok" && s.lora?.status === "bound" && s.lora.trigger && !seen.has(personKey(s.label))) {
      seen.add(personKey(s.label));
      out.push({ label: s.label, trigger: s.lora.trigger });
    }
  }
  return out;
}

/** The hint near the prompt with the director off (null: nothing bound with a trigger). Nothing is inserted. */
export function triggerHint(slots: BindableSlot[]): string | null {
  const bound = boundTriggers(slots);
  if (bound.length === 0) return null;
  const list = bound.map((b) => `${b.label}: “${b.trigger}”`).join(" · ");
  return `Director off: sent exactly as typed, so type the triggers yourself: ${list}. ${LORA_EFFECT_NOTE}`;
}

// --- the cast and the reference images (R1, the Owner's decision of 2026-11-25) -------------------------
// "The Cast needs to be added separately from reference images so they probably don't need to pick a LoRA if I
// can also add them from the Cast." The References area shows the scene's cast actors and its loose reference
// photos as two parts of the same ordered set (one slot order, one shared limit); a LoRA comes into a scene only
// with its cast actor, so a loose photo never picks one (an earlier scene's binding is shown and can be removed).

interface PartSlot extends LabelledRole {
  actor_id?: string | null;
}

/** Whether a slot is a cast actor's (shown under "Cast in this scene") rather than a loose reference photo. */
export function isCastSlot(slot: { actor_id?: string | null }): boolean {
  return slot.actor_id != null;
}

/** The slots of each part, with their overall index (slot order is kept inside each part). */
export function parts<T extends { actor_id?: string | null }>(slots: readonly T[]): { cast: { slot: T; index: number }[]; photos: { slot: T; index: number }[] } {
  const cast: { slot: T; index: number }[] = [];
  const photos: { slot: T; index: number }[] = [];
  slots.forEach((slot, index) => (isCastSlot(slot) ? cast : photos).push({ slot, index }));
  return { cast, photos };
}

/**
 * ``slots`` with the slot at ``index`` moved one place earlier (``delta`` -1) or later (+1) among the slots of its
 * own part: it takes the place of its neighbour in that part (the other part's slots keep their order). A new array;
 * unchanged when it is already first / last of its part.
 */
export function movedInPart<T extends { actor_id?: string | null }>(slots: readonly T[], index: number, delta: -1 | 1): T[] {
  if (index < 0 || index >= slots.length) return [...slots];
  const cast = isCastSlot(slots[index]);
  let j = index + delta;
  while (j >= 0 && j < slots.length && isCastSlot(slots[j]) !== cast) j += delta;
  if (j < 0 || j >= slots.length) return [...slots];
  return moved(slots, index, j - index);
}

/** The shared counter: references and people, cast and photos together (the limits are the set's, not a part's). */
export function limitsText(items: LabelledRole[]): string {
  return `${items.length} of ${MAX_REFERENCES} references · ${persons(items)} of ${MAX_SUBJECTS} people (cast and photos together)`;
}

/** Why nothing more can be added because every reference slot is in use (``what``: "an actor", "a photo"). */
export function fullReason(what: string): string {
  return `This scene already has ${MAX_REFERENCES} references (cast and photos together). Remove one to add ${what}.`;
}

/** The people limit, in plain words (an unnamed photo is a person; the same name is one person). */
export const PEOPLE_FULL =
  `This scene already has ${MAX_SUBJECTS} people. Unnamed photos each count as a person; photos with the same name are one person.`;

/** Why the actor named ``name`` cannot join the set now, or null (it can). The actor fills one subject slot. */
export function addActorReason(items: LabelledRole[], name: string): string | null {
  if (items.length >= MAX_REFERENCES) return fullReason("an actor");
  if (!canAdd(items, "subject", name)) return `${PEOPLE_FULL} Remove or rename one to add an actor.`;
  return null;
}

/** Why a photo of ``role`` named ``label`` cannot be added now, or null (it can). */
export function addPhotoReason(items: LabelledRole[], role: ReferenceRole, label: string): string | null {
  if (items.length >= MAX_REFERENCES) return fullReason("a photo");
  if (canAdd(items, role, label)) return null;
  if (role === "background") return "This scene already has a background (one at most). Remove it to add another.";
  return `${PEOPLE_FULL} Name this photo like one of them, or remove or rename one.`;
}

/** Why a photo in the set cannot change to ``role`` now, or null (it can); ``others``: the set without that photo. */
export function roleChangeReason(others: LabelledRole[], role: ReferenceRole, label: string): string | null {
  if (canAdd(others, role, label)) return null;
  if (others.length >= MAX_REFERENCES) return `not now: this scene already has ${MAX_REFERENCES} references`;
  if (role === "background") return "not now: this scene already has a background";
  return `not now: this scene already has ${MAX_SUBJECTS} people; name this photo like one of them`;
}

export interface RoleChoice {
  role: ReferenceRole;
  text: string; // what the option shows: the role, and why it cannot be chosen now
  disabled: boolean;
  reason: string | null;
}

/**
 * A photo's Role choices (R1b: never a disabled choice without a visible reason): every role, the photo's own always
 * open; a role it cannot change to now is disabled and says why in its own text.
 */
export function roleChoices(others: LabelledRole[], current: ReferenceRole, label: string): RoleChoice[] {
  return (["subject", "background"] as ReferenceRole[]).map((role) => {
    const reason = role === current ? null : roleChangeReason(others, role, label);
    return { role, text: reason ? `${roleText(role)} (${reason})` : roleText(role), disabled: reason !== null, reason };
  });
}

/** What the actor picker offers: the actors that can join now, and those that cannot with the reason. */
export function actorChoices<A extends { name: string }>(items: LabelledRole[], actors: readonly A[]): { addable: A[]; blocked: { actor: A; reason: string }[] } {
  const addable: A[] = [];
  const blocked: { actor: A; reason: string }[] = [];
  for (const actor of actors) {
    const reason = addActorReason(items, actor.name);
    if (reason === null) addable.push(actor);
    else blocked.push({ actor, reason });
  }
  return { addable, blocked };
}

interface LoraSlot extends PartSlot {
  lora?: { id: string; trigger: string | null; status: string } | null;
}

/**
 * What an actor slot brings beyond its name, from its ``views`` (the view kinds of the actor's crops the reference
 * sheet uses): the angles (fewer than two kinds: only the primary crop, one angle), or the actor's accepted
 * reference sheet (the one view ``sheet``).
 */
export function anglesText(views: readonly string[] | null | undefined): string {
  const kinds = views ?? [];
  if (kinds.includes("sheet")) return "reference sheet";
  return kinds.length <= 1 ? "1 angle" : `${kinds.length} angles`;
}

/** An actor slot's LoRA, read-only (it comes with the actor): its id and trigger, or that there is none. */
export function actorLoraText(slot: LoraSlot): string {
  const lora = slot.lora;
  if (!lora) return "No LoRA";
  if (lora.status !== "bound") return `LoRA ${lora.id} · not loaded in this launch`;
  return lora.trigger ? `LoRA ${lora.id} · trigger “${lora.trigger}”` : `LoRA ${lora.id} · no trigger`;
}

/**
 * The LoRA a loose photo carries, as the References area shows it, or null (none). A photo named like a cast actor
 * of the scene is one more photo of that actor and carries the actor's LoRA (not removable here); any other binding
 * was made before LoRAs came only with cast actors (an earlier scene): shown as it is, removable.
 */
export function photoLora(slots: LoraSlot[], index: number): { text: string; removable: boolean } | null {
  const slot = slots[index];
  if (!slot?.lora || isCastSlot(slot)) return null;
  const key = personKey(slot.label);
  const actor = slots.find((s) => isCastSlot(s) && s.role === "subject" && personKey(s.label) === key);
  if (actor) return { text: `LoRA ${slot.lora.id} · from the cast (${actor.label})`, removable: false };
  return { text: `LoRA ${slot.lora.id}`, removable: true };
}

// A draft reference's React key. The image's File object is the draft's identity (each file chosen is
// a new object), so its row keeps its key, its label input and its thumbnail while the drafts list changes around it.
const draftKeys = new WeakMap<object, string>();
let nextDraftKey = 0;

/** A key that stays the same for the same file object and differs between file objects. */
export function draftKey(file: object): string {
  let key = draftKeys.get(file);
  if (key === undefined) {
    nextDraftKey += 1;
    key = `draft-${nextDraftKey}`;
    draftKeys.set(file, key);
  }
  return key;
}

/** W27: what a reference card says of a reference made from a face of the starting image. */
export const FROM_START_NOTE = "From the starting image";

/** A revision's references as the History names them (W27: the faces taken from the starting image are said so). */
export function historyReferencesText(slots: { label: string; from_start?: boolean }[], changed: boolean): string {
  const start = changed ? "References changed: " : "References: ";
  const names = slots.map((s) => s.label).join(" · ");
  const fromStart = slots.filter((s) => s.from_start).length;
  if (fromStart === 0) return start + names;
  if (fromStart === slots.length) return `${start}${names} (${fromStart === 1 ? "the face" : "the faces"} from the starting image)`;
  return start + slots.map((s) => (s.from_start ? `${s.label} (from the starting image)` : s.label)).join(" · ");
}
