// The API client's requests: one JSON call, its errors and the shared headers.

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly body: unknown = null, // the refusal's JSON (e.g. the models a training needs)
  ) {
    super(message);
  }
}

export const NO_ANSWER = "The app did not answer. Check that it is still running, then try again.";
export const NOT_DONE = "The app could not do that. Try again; if it fails again, restart the app.";
export const NOT_ACCEPTED = "The app did not accept that. Reload the page, then try again.";

async function readJson(response: Response): Promise<unknown> {
  const text = await response.text();
  try {
    return text ? JSON.parse(text) : null;
  } catch {
    return text;
  }
}

/** The refusal's own words; without any (a defect, a request the server does not take), what to do. */
function detail(input: string, body: unknown, status: number): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
  }
  console.error(input, status, body);
  return status >= 500 ? NOT_DONE : NOT_ACCEPTED;
}

// W43: the server refuses a state-changing request without this launch's token cookie (server/security.py), and an
// app restart issues a new one. The refusal says so with this code.
export const TOKEN_REFUSED = "launch_token";
export const RESTARTED_TRY_AGAIN = "The app was restarted, so this was not sent. The page is connected again: try again.";
export const RESTARTED_RELOAD = "The app was restarted and this page could not connect again: reload the page.";

let refreshing: Promise<boolean> | null = null;

/** Fetch the app page again, not cached, so the browser stores the current launch's token cookie (it is set with the
 * page and cannot be read by scripts). Calls made at the same time share one fetch. True when the page answered. */
export function refreshLaunchToken(): Promise<boolean> {
  refreshing ??= (async () => {
    try {
      const response = await fetch("/", { credentials: "same-origin", cache: "no-store" });
      await response.text();
      return response.ok;
    } catch {
      return false;
    } finally {
      refreshing = null;
    }
  })();
  return refreshing;
}

function tokenRefused(status: number, body: unknown): boolean {
  return status === 403 && !!body && typeof body === "object" && (body as { code?: unknown }).code === TOKEN_REFUSED;
}

export async function call<T>(input: string, init?: RequestInit): Promise<T> {
  let response: Response;
  let body: unknown;
  try {
    response = await fetch(input, { credentials: "same-origin", cache: "no-store", ...init });
    body = await readJson(response);
  } catch (err) {
    console.error(input, err);
    throw new ApiError(0, NO_ANSWER);
  }
  if (tokenRefused(response.status, body)) {
    // Refused before anything ran: fetch the page once for the new token and ask the user to send it again.
    const again = await refreshLaunchToken();
    throw new ApiError(response.status, again ? RESTARTED_TRY_AGAIN : RESTARTED_RELOAD, body);
  }
  if (!response.ok) throw new ApiError(response.status, detail(input, body, response.status), body);
  return body as T;
}

export function idempotencyKey(): string {
  return `web-${crypto.randomUUID()}`;
}

export const JSON_HEADERS = { "Content-Type": "application/json" };
