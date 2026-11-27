// What the Cast screen's parts share: the photo picker's formats and an error's words.

import { ApiError } from "./api";
import { PICKER_ACCEPT } from "./uploadSizing";

export const ACCEPT = PICKER_ACCEPT; // the server's formats and the ones the page converts

export function message(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err);
}
