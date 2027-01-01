import { afterAll, afterEach, beforeAll, expect, it } from "vitest";
import { http, HttpResponse } from "msw";
import { setupServer } from "msw/node";
import { getHealth } from "../lib/api/research";

const server = setupServer();
beforeAll(() => server.listen());
afterEach(() => server.resetHandlers());
afterAll(() => server.close());

it("accepts the FastAPI health payload", async () => {
  server.use(
    http.get("*/api/v1/health", () =>
      HttpResponse.json({
        status: "healthy",
        service: "ResearchLens AI",
        version: "1",
      }),
    ),
  );
  await expect(getHealth()).resolves.toMatchObject({ status: "healthy" });
});

it("rejects an unexpected successful payload", async () => {
  server.use(
    http.get("*/api/v1/health", () => HttpResponse.json({ status: 7 })),
  );
  await expect(getHealth()).rejects.toThrow(/unexpected response/);
});

it("handles API errors without echoing internal server details", async () => {
  server.use(
    http.get("*/api/v1/health", () =>
      HttpResponse.json({ detail: "private detail" }, { status: 503 }),
    ),
  );
  await expect(getHealth()).rejects.toThrow("HTTP 503");
});
