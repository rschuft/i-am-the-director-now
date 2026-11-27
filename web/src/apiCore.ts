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

export async function call<T>(input: string, init?: RequestInit): Promise<T> {
  const response = await fetch(input, { credentials: "same-origin", cache: "no-store", ...init });
  const body = await readJson(response);
  if (!response.ok) throw new ApiError(response.status, detail(body, response.status), body);
  return body as T;
}

export function idempotencyKey(): string {
  return `web-${crypto.randomUUID()}`;
}

export const JSON_HEADERS = { "Content-Type": "application/json" };
