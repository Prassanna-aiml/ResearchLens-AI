import type { ZodType } from "zod";
import { apiBase } from "../config/env";

export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function apiUrl(path: string) {
  return apiBase + path;
}

export async function request<T>(
  path: string,
  schema: ZodType<T>,
  signal?: AbortSignal,
  body?: unknown,
  method: "GET" | "POST" | "DELETE" = body === undefined ? "GET" : "POST",
): Promise<T> {
  const form = body instanceof FormData;
  const response = await fetch(apiUrl(path), {
    signal,
    credentials: "same-origin",
    method,
    headers:
      method === "GET"
        ? undefined
        : {
            "X-ResearchLens-Request": "workspace",
            ...(body !== undefined &&
              !form && { "Content-Type": "application/json" }),
          },
    body: body === undefined ? undefined : form ? body : JSON.stringify(body),
  });
  const data: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status === 401 && !path.startsWith("/auth/")) {
      window.dispatchEvent(new Event("researchlens-session-expired"));
    }
    const detail =
      data && typeof data === "object" && "detail" in data ? data.detail : null;
    throw new ApiError(
      response.status,
      response.status < 500 && typeof detail === "string"
        ? detail
        : `The research API returned HTTP ${response.status}.`,
    );
  }
  const parsed = schema.safeParse(data);
  if (!parsed.success)
    throw new ApiError(
      response.status,
      "The research API returned an unexpected response.",
    );
  return parsed.data;
}
