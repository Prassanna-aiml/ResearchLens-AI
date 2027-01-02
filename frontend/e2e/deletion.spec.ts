import { execFileSync } from "node:child_process";
import { expect, test } from "@playwright/test";
import { makePdf } from "./fixtures.ts";

const api = "/api/v1";
const headers = { "X-ResearchLens-Request": "workspace" };

test("deletes a disposable Cloud-indexed PDF through the library", async ({
  browser,
  page,
}) => {
  const fixturePath = process.env.RESEARCHLENS_DELETE_FIXTURE;
  test.skip(
    !fixturePath,
    "Opt-in disposable Cloud and file storage verification",
  );
  test.setTimeout(120_000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const username = "delete-fixture-" + Date.now().toString(36);
  const password = "document deletion acceptance fixture";
  const uploads = page.getByLabel("Choose PDF");
  const title = "Disposable calibration study";
  const library = page.getByRole("main");
  const probe = (documentId: string) =>
    JSON.parse(
      execFileSync(
        "researchai/bin/python",
        ["-m", "tests.cloud_cleanup_probe", username, documentId],
        { cwd: "../backend", encoding: "utf8", timeout: 30_000 },
      ),
    );
  await page.goto("/library");
  await page.getByRole("button", { name: "Create an account" }).click();
  await page.getByLabel("Username").fill(username);
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(
    library.getByRole("heading", { name: "Library", exact: true }),
  ).toBeVisible();

  async function upload(file: Parameters<typeof uploads.setInputFiles>[0]) {
    const pending = page.waitForResponse((response) =>
      response.url().includes(api + "/documents/upload"),
    );
    await uploads.setInputFiles(file);
    const response = await pending;
    expect(response.status()).toBe(200);
    return response.json();
  }
  const original = await upload(fixturePath!);
  const id: string = original.document_id;
  const before = probe(id);
  expect(before).toMatchObject({
    pdf: true,
    manifest: true,
    catalog: true,
    completed: false,
  });
  expect(before.text).toBeGreaterThan(0);
  expect(before.visual).toBeGreaterThan(0);
  expect(before.visualFiles).toBeGreaterThan(0);
  for (const count of Object.values(before.retrieval)) {
    expect(count).toBeGreaterThan(0);
  }
  const preserved = await upload({
    name: "Unrelated paper.pdf",
    buffer: makePdf(),
    mimeType: "application/pdf",
  });
  const route = api + "/documents/" + id;

  const searchable = await page.request.post(api + "/search/semantic", {
    headers,
    data: { query: "calibration", document_ids: [id], score_threshold: -1 },
  });
  expect(searchable.status()).toBe(200);
  expect((await searchable.json()).results[0]).toMatchObject({
    document_id: id,
  });
  const manifest = await page.request.get(route + "/visuals");
  expect(manifest.status()).toBe(200);
  const asset = (await manifest.json()).visuals[0].asset.asset_id;
  expect((await page.request.get(route + "/visuals/" + asset)).status()).toBe(
    200,
  );

  const other = await browser.newContext();
  try {
    expect((await other.request.delete(route, { headers })).status()).toBe(401);
    expect(
      (
        await other.request.post(api + "/auth/register", {
          headers,
          data: { username: username + "-other", password },
        })
      ).status(),
    ).toBe(201);
    expect((await other.request.delete(route, { headers })).status()).toBe(404);
  } finally {
    await other.close();
  }

  const paper = library.getByRole("article").filter({
    has: page.getByRole("heading", { name: title, exact: true }),
  });
  await expect(paper).toBeVisible();
  await paper.getByRole("checkbox").check();
  const open = paper.getByRole("button", { name: "Delete paper " + title });
  await open.focus();
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog", { name: "Delete paper?" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Cancel" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(open).toBeFocused();
  await open.click();
  await expect(dialog).toContainText(title);
  await expect(dialog).toContainText("Saved research answers");
  const screenshots = process.env.RESEARCHLENS_ACCEPTANCE_SCREENSHOTS;
  if (screenshots)
    await page.screenshot({ path: screenshots + "/deletion-confirmation.png" });
  const deleted = page.waitForResponse(
    (response) =>
      response.url().endsWith(route) &&
      response.request().method() === "DELETE",
  );
  await dialog
    .getByRole("button", { name: "Delete paper", exact: true })
    .click();
  expect((await deleted).status()).toBe(200);
  await expect(
    library.getByRole("status").filter({ hasText: "was deleted" }),
  ).toContainText(title);
  await expect(paper).toHaveCount(0);
  await expect(
    library.getByRole("heading", { name: "Unrelated paper.pdf" }),
  ).toBeVisible();
  const after = probe(id);
  expect(after).toEqual({
    text: 0,
    visual: 0,
    pdf: false,
    visualDirectory: false,
    visualFiles: 0,
    manifest: false,
    catalog: false,
    completed: true,
    retrieval: {
      dense: 0,
      sparse: 0,
      hybridRrf: 0,
      reranked: 0,
      multimodalText: 0,
      multimodalVisual: 0,
      sectionAwareHits: 0,
    },
  });
  console.log(
    JSON.stringify({ test: "Qdrant Cloud exact scoped counts", before, after }),
  );
  if (screenshots)
    await page.screenshot({ path: screenshots + "/deletion-cleanup.png" });
  for (const suffix of ["/pdf", "/visuals", "/visuals/" + asset]) {
    expect((await page.request.get(route + suffix)).status()).toBe(404);
  }
  expect(
    (
      await page.request.get(
        api + "/documents/" + preserved.document_id + "/pdf",
      )
    ).status(),
  ).toBe(200);
  const afterSearch = await page.request.post(api + "/search/semantic", {
    headers,
    data: { query: "calibration", score_threshold: -1 },
  });
  expect(afterSearch.status()).toBe(200);
  const hits = (await afterSearch.json()).results as { document_id: string }[];
  expect(hits.length).toBeGreaterThan(0);
  expect(hits.every((hit) => hit.document_id === preserved.document_id)).toBe(
    true,
  );
  for (const endpoint of [
    "/search/semantic",
    "/rag/ask",
    "/rag/multimodal/ask",
    "/agent/ask",
  ]) {
    expect(
      (
        await page.request.post(api + endpoint, {
          headers,
          data: { query: "calibration", document_ids: [id] },
        })
      ).status(),
    ).toBe(404);
  }

  const replacement = await upload(fixturePath!);
  expect(replacement.duplicate).toBe(false);
  expect(replacement.document_id).not.toBe(id);
  // Remove the disposable replacement and control through their owned IDs.
  for (const documentId of [replacement.document_id, preserved.document_id]) {
    expect(
      (
        await page.request.delete(api + "/documents/" + documentId, { headers })
      ).status(),
    ).toBe(200);
  }
  await page.reload();
  await expect(
    library.getByRole("heading", { name: "Your library is empty" }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});
