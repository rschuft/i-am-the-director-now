// A chosen file's preview. Every blob URL the page makes from a user's file is made here.
//
// A blob URL can be opened in a tab of its own, with the page's origin, and the browser then goes by the blob's type. A
// file's own type usually comes from its name, so it is never used: the preview is a blob of the same bytes with the
// picture type that those bytes start with (PREVIEW_TYPES: pictures made of pixels, which cannot hold a page). Any other
// file has no preview, and the page says which pictures it takes. What is uploaded stays the file itself.

import { useEffect, useState } from "react";
import { formatName, PICKER_ACCEPT, sniffType, unsupportedText } from "./uploadSizing";

export const PREVIEW_TYPES = ["image/png", "image/jpeg", "image/webp", "image/bmp", "image/gif"];

export interface Preview {
  blob: Blob | null; // null: the file has no preview, for the reason in ``problem``
  problem: string | null;
}

/** ``file`` as its preview shows it, by its own first bytes (a file that cannot be read has none). */
export async function previewOf(file: File): Promise<Preview> {
  const head = await file
    .slice(0, 16)
    .arrayBuffer()
    .catch(() => new ArrayBuffer(0));
  const found = sniffType(new Uint8Array(head));
  const type = PREVIEW_TYPES.find((t) => t === found);
  if (type === undefined) return { blob: null, problem: unsupportedText(formatName(found, file), PICKER_ACCEPT.split(",")) };
  return { blob: new Blob([file], { type }), problem: null };
}

/** Make ``file``'s preview and hand ``ready`` its URL (null: it has none). Call the function it returns to let go of the
 * preview: its URL is revoked, or never made when the type is not known yet. */
export function openPreview(file: File, ready: (url: string | null, problem: string | null) => void): () => void {
  let open = true;
  let url: string | null = null;
  void previewOf(file).then(({ blob, problem }) => {
    if (!open) return;
    url = blob && URL.createObjectURL(blob);
    ready(url, problem);
  });
  return () => {
    open = false;
    if (url !== null) URL.revokeObjectURL(url);
  };
}

/** What was found for ``file``; null while only an earlier file's answer is there, which is never shown for it. */
export function foundFor<T extends { file: File }>(found: T | null, file: File): T | null {
  return found !== null && found.file === file ? found : null;
}

interface Props {
  file: File;
  alt: string;
  draggable?: boolean;
}

/** The chosen picture. One URL for each file, made when it is first shown and revoked when the file changes or this
 * goes. */
export function PreviewImage({ file, alt, draggable }: Props) {
  const [shown, setShown] = useState<{ file: File; url: string | null } | null>(null);
  useEffect(() => openPreview(file, (url) => setShown({ file, url })), [file]);
  const url = foundFor(shown, file)?.url;
  return url ? <img src={url} alt={alt} draggable={draggable} /> : null;
}

/** Why the chosen file has no preview (nothing while it has one). */
export function PreviewProblem({ file }: { file: File }) {
  const [found, setFound] = useState<{ file: File; problem: string | null } | null>(null);
  useEffect(() => {
    let live = true;
    void previewOf(file).then(({ problem }) => live && setFound({ file, problem }));
    return () => {
      live = false;
    };
  }, [file]);
  const problem = foundFor(found, file)?.problem;
  if (!problem) return null;
  return (
    <span className="field-error" role="alert" data-testid="preview-problem">
      {problem}
    </span>
  );
}
