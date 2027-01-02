import { expect, test, type Page } from "@playwright/test";
import { makePdf } from "./fixtures.ts";

const prefix = "/api/v1";
const headers = { "X-ResearchLens-Request": "workspace" };

async function register(page: Page, username: string) {
  await page.goto("/library");
  await page.getByRole("button", { name: "Create an account" }).click();
  await page.getByLabel("Username").fill(username);
  await page.getByLabel("Password").fill("local acceptance fixture password");
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(
    page.getByRole("heading", { name: "Library", exact: true }),
  ).toBeVisible();
}

test("live local accounts, PDF catalog, vector isolation and arXiv import", async ({
  page,
  browser,
}) => {
  test.skip(
    process.env.RESEARCHLENS_LOCAL_ACCEPTANCE !== "1",
    "Requires an isolated local backend",
  );
  test.setTimeout(150_000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const anonymous = await page.request.get(prefix + "/workspace/documents");
  expect(anonymous.status()).toBe(401);

  const suffix =
    process.env.RESEARCHLENS_ACCEPTANCE_SUFFIX ?? Date.now().toString(36);
  await register(page, "alice-" + suffix);
  const uploaded = page.waitForResponse((response) =>
    response.url().includes(prefix + "/documents/upload"),
  );
  const fixture = {
    name: "Acceptance fixture.pdf",
    mimeType: "application/pdf",
    buffer: makePdf(),
  };
  const upload = page.getByLabel("Choose PDF");
  await upload.setInputFiles(fixture);
  const response = await uploaded;
  expect(response.ok()).toBeTruthy();
  const { document_id: documentId } = (await response.json()) as {
    document_id: string;
  };

  const duplicatePending = page.waitForResponse((result) =>
    result.url().includes(prefix + "/documents/upload"),
  );
  await upload.setInputFiles(fixture);
  const duplicate = await duplicatePending;
  expect(duplicate.status()).toBe(200);
  expect(await duplicate.json()).toMatchObject({
    duplicate: true,
    document_id: documentId,
  });
  await expect(page.getByRole("status")).toContainText("Duplicate PDF");

  await page.reload();
  await expect(
    page
      .getByRole("main")
      .getByText("Acceptance fixture.pdf", { exact: true })
      .first(),
  ).toBeVisible();
  const pdf = await page.request.get(
    prefix + "/documents/" + documentId + "/pdf",
    {
      headers: { Range: "bytes=0-4" },
    },
  );
  expect(pdf.status()).toBe(206);
  expect(await pdf.text()).toBe("%PDF-");
  await page.goto("/reader/" + documentId);
  await expect(page.locator(".react-pdf__Page canvas")).toBeVisible();

  const bobContext = await browser.newContext();
  try {
    const bob = await bobContext.newPage();
    await register(bob, "bob-" + suffix);
    expect(
      await (await bob.request.get(prefix + "/workspace/documents")).json(),
    ).toEqual([]);
    expect(
      (
        await bob.request.get(prefix + "/documents/" + documentId + "/pdf")
      ).status(),
    ).toBe(404);
    const forbidden = await bob.request.post(prefix + "/search/semantic", {
      headers,
      data: { query: "Fixture", document_ids: [documentId] },
    });
    expect(forbidden.status()).toBe(404);
  } finally {
    await bobContext.close();
  }

  const abstention = await page.request.post(prefix + "/rag/ask", {
    headers,
    data: {
      query: "Does the fixture prove perpetual motion?",
      document_ids: [documentId],
      score_threshold: 1,
    },
  });
  expect(abstention.status()).toBe(200);
  expect(await abstention.json()).toMatchObject({
    status: "insufficient_evidence",
    retrieved_chunks: 0,
    sources: [],
  });
  const history = await page.request.get(prefix + "/workspace/exchanges");
  expect((await history.json())[0].input.document_ids).toEqual([documentId]);

  if (process.env.RESEARCHLENS_SKIP_ARXIV !== "1") {
    const search = await page.request.post(prefix + "/research/search", {
      headers,
      data: { query: "Attention Is All You Need", max_results: 2 },
    });
    expect(search.status()).toBe(200);
    expect((await search.json()).returned_results).toBeGreaterThan(0);
    const importPaper = await page.request.post(prefix + "/research/import", {
      headers,
      timeout: 100_000,
      data: { identifier: "1706.03762" },
    });
    expect(importPaper.status()).toBe(200);
    const imported = (await importPaper.json()).document;
    const duplicateImport = await page.request.post(
      prefix + "/research/import",
      {
        headers,
        timeout: 100_000,
        data: { identifier: "1706.03762" },
      },
    );
    expect(duplicateImport.status()).toBe(200);
    expect((await duplicateImport.json()).document).toMatchObject({
      duplicate: true,
      document_id: imported.document_id,
    });
    const privateManifest = await page.request.get(
      prefix + "/documents/" + imported.document_id + "/visuals",
    );
    expect(privateManifest.status()).toBe(200);
    const visuals = (await privateManifest.json()).visuals;
    expect(visuals.length).toBeGreaterThan(0);
    const figure = await page.request.get(
      prefix +
        "/documents/" +
        imported.document_id +
        "/visuals/" +
        visuals[0].asset.asset_id,
    );
    expect(figure.headers()["content-type"]).toBe("image/png");

    if (process.env.RESEARCHLENS_ACCEPTANCE_SCREENSHOT) {
      await page.goto("/library");
      await expect(
        page
          .getByRole("main")
          .locator('a[href="/reader/' + imported.document_id + '"]')
          .first(),
      ).toBeVisible();
      await page.screenshot({
        path: process.env.RESEARCHLENS_ACCEPTANCE_SCREENSHOT,
      });
    }
  } else {
    test.info().annotations.push({
      type: "provider",
      description: "arXiv calls omitted for this local-only run",
    });
  }

  await page.goto("/settings");
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(
    page.getByRole("heading", { name: "ResearchLens AI" }),
  ).toBeVisible();
  expect((await page.request.get(prefix + "/auth/session")).status()).toBe(401);
  expect(errors).toEqual([]);
});
