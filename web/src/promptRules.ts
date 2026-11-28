// Settings > Prompts: what the page says about a saved prompt edit (pure; Settings.tsx renders it).
// W22: an edit of a prompt whose reply the app reads (the director system prompt) must name its reply form's labels;
// a saved edit without them was written for the earlier form, so the app uses the new default and keeps the edit.

import type { PromptSetting } from "./apiSettings";

/** The pill next to a prompt's name. */
export function promptState(p: Pick<PromptSetting, "edited" | "outdated">): string {
  if (p.outdated) return "edit kept, not used";
  return p.edited ? "edited" : "original";
}

/** The plain note for an outdated edit (null: the prompt in effect is the user's edit or the original). */
export function outdatedNote(p: Pick<PromptSetting, "outdated" | "required">): string | null {
  if (!p.outdated) return null;
  const labels = p.required.length ? ` A new edit must keep the reply form's labels: ${p.required.join(" ")}` : "";
  return (
    "Your saved edit of this prompt was written for the earlier reply form, so it cannot produce the reply the app " +
    "now reads. The app uses the new original (shown above) until you save a new edit. Your text is kept exactly as " +
    `you saved it (Show your saved edit); Restore original removes it.${labels}`
  );
}

/** What Restore original does, said on the button's title. */
export function restoreTitle(p: Pick<PromptSetting, "edited" | "outdated">): string {
  if (p.outdated) return "Remove your saved edit (written for the earlier reply form) and keep the original";
  return p.edited ? "Remove your edit and use the original" : "Undo your changes in the box";
}
