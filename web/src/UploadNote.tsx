// Post-S13 U2: the short note under an image picker when the page reduced a big image before sending it ("Reduced from
// W×H to w×h to the size the app uses"; uploadSizing.ts).

import type { PreparedUpload } from "./uploadSizing";

/** The note of one prepared file, prefixed with its original name when several were picked at once. */
export function uploadNote(prepared: PreparedUpload, original: File, several: boolean): string | null {
  if (!prepared.note) return null;
  return several ? `${original.name}: ${prepared.note}` : `${prepared.note}.`;
}

export function UploadNotes({ notes, testId = "upload-reduced" }: { notes: (string | null)[]; testId?: string }) {
  const shown = notes.filter((n): n is string => Boolean(n));
  if (shown.length === 0) return null;
  return (
    <div className="upload-reduced" data-testid={testId} role="status">
      {shown.map((n, i) => (
        <p key={i} className="field-note">
          {n}
        </p>
      ))}
    </div>
  );
}
