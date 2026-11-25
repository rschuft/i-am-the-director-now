// Scene reference images (post-S13 I4): the set's rules as the page checks them before sending (pure).
// The server checks the same rules again (domain/references.py); these only spare a round trip.

export type ReferenceRole = "subject" | "background";

export const MAX_REFERENCES = 5;
export const MAX_SUBJECTS = 4;
export const MAX_LABEL_CHARS = 40;
export const USE_NOTE = "Used for the scene description; identity hold needs the reference adapter";

/** The panel's status line (the server's identity-hold status), ending in exactly one full stop. */
export function statusLine(status: string | null | undefined): string {
  const text = (status || USE_NOTE).trim().replace(/[.\s]+$/, "");
  return `${text}. Changes apply from the next segment.`;
}

/** What the Settings switch says about identity hold (post-S13 I5; the mechanism since post-S13 I7). */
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
    return "Off: reference images only describe the scene. Turn it on to condition renders on them from the next segment.";
  }
  return hold.mechanism === "ingredients"
    ? "On: from the next segment, the scene's reference images (or, with none, the starting image) are composed into a reference sheet that conditions every render."
    : "On: from the next segment, the scene's reference images (or, with none, the starting image) condition every render through the reference adapter.";
}

/** The mechanisms the Owner can choose between (post-S13 I7): offered only when more than one loaded. */
export function choosableMechanisms<M extends { available: boolean }>(mechanisms: M[] | null | undefined): M[] {
  const usable = (mechanisms ?? []).filter((m) => m.available);
  return usable.length > 1 ? usable : [];
}

/** The measured limitation shown under the switch while the adapter is available (I5 measurement). */
export const IDENTITY_HOLD_CAVEAT =
  "Experimental: in the I5 tests it kept the opening face closer for a few segments but did not stop faces drifting and darkening. Off by default.";

export interface LabelledRole {
  label: string;
  role: ReferenceRole;
}

/** The label as the server stores it: whitespace collapsed and trimmed. */
export function normalizedLabel(label: string): string {
  return label.split(/\s+/).filter(Boolean).join(" ");
}

// Post-S13 U3 (the Owner's request of 2026-11-24): the name is optional, and the same name is the same person.
// The server fills a blank name ("Person 1", "Background") and groups photos by name (domain/references.py);
// these rules mirror it so the page can show the name a blank gets and the photos of one person.

/** The panel's one line on what the name is for. */
export const LABEL_HELP =
  "Optional: the name you'll use for this person in your directions; use the same name for more photos of them.";

/** What makes two names the same person: trimmed, whitespace collapsed, case-insensitive. */
export function personKey(label: string): string {
  return normalizedLabel(label).toLocaleLowerCase();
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

function persons(items: LabelledRole[]): number {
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

/** The one-line summary of the panel: the names in slot order (a person once, with its photos), or the default. */
export function summaryText(slots: { label: string; status: string; role?: string }[], implicitLabel: string): string {
  if (slots.length === 0) return `None: the ${implicitLabel.toLocaleLowerCase()} is reference 1`;
  const items = slots.map((s) => ({ label: s.label, role: (s.role ?? "subject") as ReferenceRole }));
  const counts = photoCounts(items);
  const shown = new Set<string>();
  const parts: string[] = [];
  slots.forEach((s, n) => {
    const key = `${items[n].role}:${personKey(s.label)}`;
    if (s.status !== "ok") parts.push(`${s.label} (${s.status})`);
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

// --- identity LoRA bindings (post-S13 I6) ---------------------------------------------------------

/** What binding does, in the page's words (the server's ``references.LORA_EFFECT_NOTE`` without "director on"). */
export const LORA_EFFECT_NOTE = "Loaded LoRAs affect every render; binding adds the trigger to that person's description.";

interface LoraLike {
  id: string;
  trigger: string | null;
}

interface BindableSlot {
  label: string;
  role: string;
  status: string;
  lora?: { id: string; trigger: string | null; status: string } | null;
}

/** One choice of the Identity LoRA list: its id and trigger, and the subject it is bound to elsewhere. */
export function loraOptionText(lora: LoraLike, boundTo: string | null = null): string {
  const text = lora.trigger ? `${lora.id} · “${lora.trigger}”` : `${lora.id} · no trigger`;
  return boundTo ? `${text} (bound to ${boundTo})` : text;
}

/** The triggers a direct prompt could carry: each usable subject bound to a loaded LoRA with a trigger. */
export function boundTriggers(slots: BindableSlot[]): { label: string; trigger: string }[] {
  const out: { label: string; trigger: string }[] = [];
  const seen = new Set<string>(); // post-S13 U3: a person with several photos once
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

// Post-S13 U2: a draft reference's React key. The image's File object is the draft's identity (each file chosen is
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
