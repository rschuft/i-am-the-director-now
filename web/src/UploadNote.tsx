// Post-S13 U2: the short note under an image picker when the page reduced a big image before sending it ("Reduced from
// W×H to w×h to the size the app uses"; uploadSizing.ts). Post-S13 U2b: also a converted image's note ("Converted from
// BMP to JPEG"), and, in red, a file the page cannot use (not sent), naming the formats that work.

import type { PreparedUpload } from "./uploadSizing";

/** The note of one prepared file, prefixed with its original name when several were picked at once. */
export function uploadNote(prepared: PreparedUpload, original: File, several: boolean): string | null {
  if (!prepared.note || prepared.error) return null;
  return several ? `${original.name}: ${prepared.note}` : `${prepared.note}.`;
}

/** Why one prepared file is not sent (null: it is), prefixed with its name when several were picked at once. */
export function uploadProblem(prepared: PreparedUpload, original: File, several: boolean): string | null {
  if (!prepared.error) return null;
  return several ? `${original.name}: ${prepared.error}` : prepared.error;
}

export function UploadNotes({
  notes,
  problems = [],
  testId = "upload-reduced",
}: {
  notes: (string | null)[];
  problems?: (string | null)[];
  testId?: string;
}) {
  const shown = notes.filter((n): n is string => Boolean(n));
  const wrong = problems.filter((n): n is string => Boolean(n));
  return (
    <>
      {shown.length > 0 && (
        <div className="upload-reduced" data-testid={testId} role="status">
          {shown.map((n, i) => (
            <p key={i} className="field-note">
              {n}
            </p>
          ))}
        </div>
      )}
      {wrong.length > 0 && (
        <div className="upload-problems" data-testid={`${testId}-problem`} role="alert">
          {wrong.map((n, i) => (
            <p key={i} className="field-error">
              {n}
            </p>
          ))}
        </div>
      )}
    </>
  );
}
