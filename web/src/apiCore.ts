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

async function readJson(response: Response): Promise<unknown> {
  const text = await response.text();
  try {
    return text ? JSON.parse(text) : null;
  } catch {
    return text;
  }
}

function detail(body: unknown, status: number): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d) && d.length > 0 && typeof d[0]?.msg === "string") return d[0].msg;
  }
  return `request failed (HTTP ${status})`;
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
  const response = await fetch(input, { credentials: "same-origin", cache: "no-store", ...init });
  const body = await readJson(response);
  if (tokenRefused(response.status, body)) {
    // Refused before anything ran: fetch the page once for the new token and ask the user to send it again.
    const again = await refreshLaunchToken();
    throw new ApiError(response.status, again ? RESTARTED_TRY_AGAIN : RESTARTED_RELOAD, body);
  }
  if (!response.ok) throw new ApiError(response.status, detail(body, response.status), body);
  return body as T;
}

export function idempotencyKey(): string {
  return `web-${crypto.randomUUID()}`;
}

export const JSON_HEADERS = { "Content-Type": "application/json" };
