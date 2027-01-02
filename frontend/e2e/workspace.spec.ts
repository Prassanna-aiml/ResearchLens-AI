import { expect, test } from "@playwright/test";
import {
  answer,
  arxiv,
  asset,
  document as documentFixture,
  evidence,
  first,
  image,
  makePdf,
  second,
} from "./fixtures.ts";

const account = { id: "fixture", username: "researcher" };
test.beforeEach(async ({ page }) => {
  await page.route("**/api/v1/auth/session", (route) =>
    route.fulfill({ json: account }),
  );
  await page.route("**/api/v1/workspace/*", (route) =>
    route.fulfill({ json: [] }),
  );
});

test("uploads, discovers, researches and compares via mocked APIs", async ({
  page,
}) => {
  const unexpected: string[] = [];
  const pageErrors: string[] = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));
  let uploadCount = 0;
  let searchCount = 0;
  let importCount = 0;
  await page.route("**/api/v1/**", async (route) => {
    const path = new URL(route.request().url()).pathname.replace("/api/v1", "");
    if (path === "/auth/session" || path.startsWith("/workspace/"))
      return route.fallback();
    if (path === "/health")
      return route.fulfill({
        json: { status: "healthy", service: "ResearchLens AI", version: "1" },
      });
    if (path === "/documents/upload") {
      uploadCount++;
      expect(route.request().headers()["content-type"]).toContain(
        "multipart/form-data",
      );
      expect(route.request().postData()).toContain("%PDF-");
      return route.fulfill({
        json: documentFixture(first, "Fixture Alpha", uploadCount === 2),
      });
    }
    if (path === "/research/search") {
      searchCount++;
      const body = route.request().postDataJSON() as { start: number };
      expect(body).toMatchObject({
        query: "retrieval",
        categories: ["cs.CL"],
        sort_by: "submittedDate",
      });
      expect([0, 10]).toContain(body.start);
      if (searchCount === 1)
        return route.fulfill({
          status: 429,
          json: { detail: "arXiv rate limit exceeded." },
        });
      return route.fulfill({
        json: {
          total_results: 11,
          returned_results: 1,
          start: body.start,
          max_results: 10,
          cached: false,
          papers: [
            {
              arxiv_id: arxiv,
              title: "Fixture Beta",
              abstract: "A mocked abstract.",
              authors: [{ name: "Test author" }],
              published_at: "2025-01-01T00:00:00Z",
              categories: ["cs.CL"],
              abstract_url: `https://arxiv.org/abs/${arxiv}`,
              pdf_url: `https://arxiv.org/pdf/${arxiv}`,
            },
          ],
        },
      });
    }
    if (path === "/research/import") {
      expect(route.request().postDataJSON()).toEqual({ identifier: arxiv });
      if (++importCount === 1)
        return route.fulfill({
          status: 502,
          json: { detail: "Upstream failure" },
        });
      return route.fulfill({
        json: {
          arxiv_id: arxiv,
          document: documentFixture(second, "Fixture Beta"),
        },
      });
    }
    if (path === "/rag/ask") {
      const body = route.request().postDataJSON();
      expect(body).toEqual({
        query: answer.question,
        document_ids: [first],
        retrieval_strategy: "reranked",
      });
      return route.fulfill({ json: answer });
    }
    if (path === "/rag/multimodal/ask")
      return route.fulfill({
        json: {
          ...answer,
          answer: "See the visual evidence [2].",
          cited_source_ids: [2],
          sources: [
            { source_id: 2, modality: "visual", asset, citation: "[2]" },
          ],
        },
      });
    if (path === "/agent/ask")
      return route.fulfill({
        json: {
          ...answer,
          cited_source_ids: [1],
          intent: "text_research",
          tool: "text_rag",
          routing_reason: "A text question.",
          evidence_status: "sufficient",
          attempts: 1,
          max_attempts: 2,
          trace: [
            {
              sequence: 1,
              node: "verify_evidence",
              action: "Verified source IDs",
              duration_ms: 5,
              attempt: 1,
            },
          ],
        },
      });
    if (path === "/research/compare") {
      expect(route.request().postDataJSON()).toMatchObject({
        document_ids: [first, second],
        dimensions: ["methodology", "experimental_results", "limitations"],
      });
      return route.fulfill({
        json: {
          question: "Compare the methods",
          status: "partial",
          model: "fixture",
          summary: "Evidence differs [1].",
          total_time_ms: 10,
          papers: [first, second].map((id) => ({
            document_id: id,
            filename: id === first ? evidence.filename : "Fixture Beta.pdf",
            indexed_chunks: 3,
          })),
          comparisons: [
            {
              dimension: "methodology",
              comparability: "limited",
              synthesis: "Alpha reports a held-out split [1].",
              finding: "",
              findings: [
                {
                  document_id: first,
                  status: "supported",
                  finding: "Held-out evaluation [1].",
                  source_ids: [1],
                },
              ],
              source_ids: [1],
              limitations: ["Beta has limited evidence."],
            },
          ],
          evidence: [
            {
              document_id: first,
              retrieved_chunks: 3,
              context_chunks: 2,
              cited_chunks: 1,
            },
          ],
          sources: [evidence],
          limitations: ["Limited to indexed pages."],
        },
      });
    }
    if (path.endsWith("/pdf"))
      return route.fulfill({ contentType: "application/pdf", body: makePdf() });
    if (path.endsWith("/visuals"))
      return route.fulfill({ json: { visuals: [{ asset }] } });
    if (path.includes("/visuals/"))
      return route.fulfill({ contentType: "image/png", body: image });
    unexpected.push(path);
    return route.fulfill({ status: 404 });
  });
  const navigation = page.getByRole("navigation", {
    name: "Workspace navigation",
  });
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
  await expect(page.getByText("healthy", { exact: true })).toBeVisible();

  await page
    .getByRole("main")
    .getByRole("link", { name: "Open library" })
    .click();
  const upload = page.getByLabel("Choose PDF");
  await upload.setInputFiles({
    name: "invalid.pdf",
    mimeType: "application/pdf",
    buffer: Buffer.from("invalid PDF"),
  });
  await expect(page.getByRole("alert")).toContainText("valid PDF header");
  expect(uploadCount).toBe(0);
  const file = {
    name: "alpha.pdf",
    mimeType: "application/pdf",
    buffer: makePdf(),
  };
  await upload.setInputFiles(file);
  await expect(page.getByRole("link", { name: "Fixture Alpha" })).toBeVisible();
  await upload.setInputFiles(file);
  await expect(page.getByRole("status")).toContainText("Duplicate PDF");
  await expect(
    page.getByRole("heading", { name: "Fixture Alpha" }),
  ).toHaveCount(1);
  await page.getByRole("searchbox", { name: "Search library" }).fill("missing");
  await expect(page.getByText("No matching papers")).toBeVisible();
  await page.getByRole("searchbox", { name: "Search library" }).fill("Alpha");
  await page.getByRole("checkbox", { name: "Use in research" }).check();
  const filter = page.getByLabel("Filter papers");
  await filter.selectOption("selected");
  await expect(
    page.getByRole("heading", { name: "Fixture Alpha" }),
  ).toBeVisible();
  await filter.selectOption("arxiv");
  await expect(page.getByText("No matching papers")).toBeVisible();
  await filter.selectOption("all");
  await page.getByText("Document details", { exact: true }).click();
  await expect(
    page.getByText("Fixture Alpha.pdf", { exact: true }),
  ).toBeVisible();

  await navigation.getByRole("link", { name: "Discover" }).click();
  await page
    .getByRole("searchbox", { name: "Topic or keyword" })
    .fill("retrieval");
  await page.getByLabel("Category").fill("cs.CL");
  await page.getByLabel("Sort").selectOption("submittedDate");
  await page.getByRole("button", { name: "Search arXiv" }).click();
  await expect(page.getByRole("alert")).toContainText("rate limit");
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(
    page.getByRole("heading", { name: "Fixture Beta" }),
  ).toBeVisible();
  await page.getByText("Abstract", { exact: true }).click();
  await expect(page.getByText("A mocked abstract.")).toBeVisible();
  await page.getByRole("button", { name: "Import PDF" }).click();
  await expect(page.getByRole("alert")).toContainText("HTTP 502");
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(
    page.getByRole("link", { name: "Open imported paper" }),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Open imported paper" }),
  ).toHaveAttribute("href", "/reader/" + second);
  await expect(
    page.getByRole("link", { name: /Original paper/ }),
  ).toHaveAttribute("href", `https://arxiv.org/abs/${arxiv}`);
  await page.getByRole("button", { name: "Next page" }).click();
  await expect(
    page.getByRole("status").getByText(/11–11 of 11 results/),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "Next page" })).toBeDisabled();
  await page.getByRole("button", { name: "Previous page" }).click();
  await expect(
    page.getByRole("status").getByText(/1–1 of 11 results/),
  ).toBeVisible();

  await navigation.getByRole("link", { name: "Research", exact: true }).click();
  await page.getByRole("button", { name: "Draft summary question" }).click();
  await expect(
    page.getByRole("textbox", { name: "Research question" }),
  ).toHaveValue(/Summarize the selected papers/);
  await page
    .getByRole("textbox", { name: "Research question" })
    .fill(answer.question);
  await page.getByRole("button", { name: "Ask question" }).click();
  await page.getByRole("button", { name: "Inspect source 1" }).click();
  const inspector = page.getByRole("complementary", {
    name: "Evidence inspector",
  });
  await expect(inspector.getByText(evidence.text)).toBeVisible();
  await expect(
    inspector.getByText("Methods › Evaluation protocol"),
  ).toBeVisible();
  await inspector.getByText("Preview cited page", { exact: true }).click();
  await expect(inspector.locator(".react-pdf__Page canvas")).toBeVisible();
  await inspector.getByText("Preview cited page", { exact: true }).click();
  await inspector.getByRole("link", { name: "Open cited PDF page" }).click();
  await expect(
    page.getByRole("region", { name: "PDF viewer" }).getByText("Page 2 / 2"),
  ).toBeVisible();
  await expect(
    page.getByText("Fixture cited page", { exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Previous PDF page" }).click();
  await expect(
    page.getByText("Fixture first page", { exact: true }),
  ).toBeVisible();
  await expect(page).toHaveURL(/page=1$/);
  await page.getByRole("button", { name: "Zoom in" }).click();
  await expect(page.getByText("125%")).toBeVisible();
  await page.getByRole("link", { name: "Figures and tables" }).click();
  await expect(page.getByRole("img", { name: asset.caption })).toBeVisible();
  await page.getByRole("link", { name: "PDF", exact: true }).click();
  await expect(page.getByText("Page 1 / 2")).toBeVisible();

  await navigation.getByRole("link", { name: "Research", exact: true }).click();
  await page
    .getByRole("textbox", { name: "Research question" })
    .fill(answer.question);
  await page.getByLabel("Research mode").selectOption("multimodal");
  await page.getByRole("button", { name: "Ask question" }).click();
  await page.getByRole("button", { name: "Inspect source 2" }).click();
  await expect(
    inspector.getByRole("img", { name: asset.caption }),
  ).toBeVisible();
  await expect(inspector.getByRole("link", { name: /page 2/ })).toHaveAttribute(
    "href",
    "/reader/" + first + "?page=2",
  );
  await page.getByLabel("Research mode").selectOption("agent");
  await page.getByRole("button", { name: "Ask question" }).click();
  await page.getByText("Completed agent execution report").click();
  await expect(
    page.getByText("Verified source IDs", { exact: false }),
  ).toBeVisible();

  await navigation.getByRole("link", { name: "Compare" }).click();
  await page.getByRole("checkbox", { name: "Fixture Beta" }).check();
  await page
    .getByRole("textbox", { name: "Comparison question" })
    .fill("Compare the methods");
  await page.getByRole("button", { name: "Run comparison" }).click();
  await expect(page.getByText("Beta has limited evidence.")).toBeVisible();
  await page.getByRole("button", { name: "Inspect source 1" }).first().click();
  await expect(inspector.getByText(evidence.text)).toBeVisible();
  await page
    .getByRole("checkbox", { name: "architecture", exact: true })
    .check();
  let releaseComparison = () => {};
  const comparisonGate = new Promise<void>((resolve) => {
    releaseComparison = resolve;
  });
  await page.route("**/api/v1/research/compare", async (route) => {
    expect(route.request().postDataJSON().dimensions).toContain("architecture");
    await comparisonGate;
    await route.abort();
  });
  await page.getByRole("button", { name: "Run comparison" }).click();
  try {
    await expect(page.getByRole("status")).toContainText(
      "Waiting for the comparison",
    );
    await page.getByRole("button", { name: "Cancel request" }).click();
    await expect(
      page.getByRole("button", { name: "Run comparison" }),
    ).toBeEnabled();
  } finally {
    releaseComparison();
  }

  await navigation.getByRole("link", { name: "Evaluation" }).click();
  await expect(
    page.getByRole("heading", { name: "Evaluation", exact: true }),
  ).toBeVisible();
  await expect(page.getByText("16.67%", { exact: true })).toBeVisible();
  await expect(
    page.getByText("71,149 reported tokens", { exact: false }),
  ).toBeVisible();
  expect(unexpected).toEqual([]);
  expect(pageErrors).toEqual([]);
});

test("mobile navigation, keyboard access, theme persistence and layout", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/api/v1/health", (route) =>
    route.fulfill({ status: 503, json: {} }),
  );
  await page.goto("/");
  await expect(
    page.getByRole("link", { name: "Skip to content" }),
  ).toBeAttached();
  await page.keyboard.press("Tab");
  await expect(
    page.getByRole("link", { name: "Skip to content" }),
  ).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("main")).toBeFocused();
  await page.getByRole("button", { name: "Toggle navigation" }).click();
  await page
    .getByRole("navigation", { name: "Workspace navigation" })
    .getByRole("link", { name: "Settings" })
    .click();
  await expect(page.getByRole("heading", { name: "Settings" })).toBeVisible();
  await page.getByLabel("Color theme").selectOption("dark");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.reload();
  await expect(
    page.getByRole("button", { name: "Switch to light theme" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Toggle evidence inspector" }).click();
  await expect(
    page.getByRole("complementary", { name: "Evidence inspector" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Toggle evidence inspector" }).click();
  await expect(
    page.getByRole("complementary", { name: "Evidence inspector" }),
  ).toHaveCount(0);
  const width = await page.evaluate(() => document.documentElement.scrollWidth);
  expect(width).toBe(390);
  await page.getByRole("button", { name: "Switch to light theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
});

test("desktop panels resize by keyboard and core theme colors meet contrast thresholds", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.route("**/api/v1/health", (route) =>
    route.fulfill({
      json: { status: "healthy", service: "ResearchLens AI", version: "1" },
    }),
  );
  await page.goto("/");
  const divider = page.getByRole("separator", { name: "Resize navigation" });
  await expect(divider).toBeVisible();
  const before = await divider.getAttribute("aria-valuenow");
  await divider.focus();
  await page.keyboard.press("ArrowRight");
  await expect(divider).not.toHaveAttribute("aria-valuenow", before!);
  await page.getByRole("button", { name: "Toggle navigation" }).click();
  await expect(
    page.getByRole("navigation", { name: "Workspace navigation" }),
  ).toHaveCount(0);
  await page.getByRole("button", { name: "Toggle navigation" }).click();
  await expect(
    page.getByRole("navigation", { name: "Workspace navigation" }),
  ).toBeVisible();

  for (const theme of ["light", "dark"]) {
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    const ratios = await page.evaluate(() => {
      const style = getComputedStyle(document.documentElement);
      function luminance(name: string) {
        const hex = style.getPropertyValue(name).trim().slice(1);
        const channels = [0, 2, 4].map(
          (index) => parseInt(hex.slice(index, index + 2), 16) / 255,
        );
        const [red, green, blue] = channels.map((value) =>
          value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4,
        );
        return red * 0.2126 + green * 0.7152 + blue * 0.0722;
      }
      return [
        ["--ink", "--paper"],
        ["--muted", "--paper"],
        ["--muted", "--surface"],
        ["--ink", "--sidebar"],
        ["--teal", "--surface"],
        ["--teal", "--selected"],
        ["--error", "--paper"],
      ].map(([first, second]) => {
        const [dark, light] = [luminance(first), luminance(second)].sort(
          (a, b) => a - b,
        );
        return (light + 0.05) / (dark + 0.05);
      });
    });
    for (const ratio of ratios) expect(ratio).toBeGreaterThanOrEqual(4.5);
    if (theme === "light")
      await page.getByRole("button", { name: "Switch to dark theme" }).click();
  }
});

test("evaluation keeps overflow inside its benchmark tables on mobile", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/evaluation");
  const canvas = page.getByRole("main");
  await expect(
    canvas.getByRole("heading", { name: "Definitions and reproducibility" }),
  ).toBeVisible();
  expect(await canvas.evaluate((main) => main.scrollWidth)).toBe(390);
  const tableRegion = canvas.locator(".table-scroll").first();
  expect(
    await tableRegion.evaluate(
      (region) => region.scrollWidth - region.clientWidth,
    ),
  ).toBeGreaterThan(0);
});

test("handles quota once, supports explicit retry and cancels a pending question", async ({
  page,
}) => {
  await page.route("**/api/v1/workspace/documents", (route) =>
    route.fulfill({ json: [documentFixture(first, "Fixture Alpha")] }),
  );
  let requests = 0;
  let releasePending: () => void = () => {};
  const held = new Promise<void>((resolve) => {
    releasePending = resolve;
  });
  await page.route("**/api/v1/rag/ask", async (route) => {
    requests++;
    if (requests === 1)
      return route.fulfill({
        status: 429,
        json: {
          detail:
            "Gemini API quota or rate limit exceeded. Please try again later.",
        },
      });
    if (requests === 3) {
      await held;
      return route.abort();
    }
    return route.fulfill({ json: answer });
  });
  await page.goto("/research");
  await page.getByRole("checkbox", { name: "Fixture Alpha" }).check();
  const ask = page.getByRole("button", { name: "Ask question" });
  const question = page.getByRole("textbox", { name: "Research question" });
  await question.fill(answer.question);
  await ask.click();
  await expect(page.getByRole("alert")).toContainText(
    "quota or rate limit exceeded",
  );
  expect(requests).toBe(1);
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(
    page.getByRole("heading", { name: answer.question }),
  ).toBeVisible();
  await page.getByRole("button", { name: "New question" }).click();
  await expect(question).toHaveValue("");
  await expect(ask).toBeDisabled();
  await question.fill("A pending question");
  const started = page.waitForRequest("**/api/v1/rag/ask");
  await ask.click();
  await started;
  await expect(page.getByRole("status")).toContainText(
    "Waiting for the research API",
  );
  await page.getByRole("button", { name: "Cancel request" }).click();
  releasePending();
  await expect(ask).toBeEnabled();
  await expect(
    page.getByRole("heading", { name: "No answer yet" }),
  ).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  expect(requests).toBe(3);
});

test("all eight routes fit at phone, tablet and desktop widths", async ({
  page,
}) => {
  test.setTimeout(45_000);
  await page.route("**/api/v1/health", (route) =>
    route.fulfill({
      json: { status: "healthy", service: "ResearchLens AI", version: "1" },
    }),
  );
  const routes = [
    ["/", "Overview"],
    ["/library", "Library"],
    ["/discover", "Discover papers"],
    ["/research", "Research"],
    ["/reader", "Paper reader"],
    ["/compare", "Compare papers"],
    ["/evaluation", "Evaluation"],
    ["/settings", "Settings"],
  ];
  for (const width of [320, 390, 768, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    for (const [url, heading] of routes) {
      await page.goto(url);
      await expect(
        page
          .getByRole("main")
          .getByRole("heading", { name: heading, exact: true }),
      ).toBeVisible();
      const scrollWidth = await page.evaluate(
        () => document.documentElement.scrollWidth,
      );
      expect(scrollWidth, `${url} at ${width} px`).toBeLessThanOrEqual(width);
    }
  }
});

test("retains historical citations through a failed and retried mobile deletion", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  let deleted = false;
  let requests = 0;
  const saved = {
    id: "saved-fixture",
    input: { query: answer.question, document_ids: [first] },
    mode: "multimodal",
    answer: {
      ...answer,
      answer: "The saved evidence is in [1] and [2].",
      cited_source_ids: [1, 2],
      sources: [
        evidence,
        { source_id: 2, modality: "visual", asset, citation: "[2]" },
      ],
    },
  };
  await page.route("**/api/v1/workspace/documents", (route) =>
    route.fulfill({
      json: deleted ? [] : [documentFixture(first, "Fixture Alpha")],
    }),
  );
  await page.route("**/api/v1/workspace/exchanges", (route) =>
    route.fulfill({ json: [saved] }),
  );
  let unblock = () => {};
  const responseGate = new Promise<void>((resolve) => {
    unblock = resolve;
  });
  await page.route("**/api/v1/documents/" + first, async (route) => {
    expect(route.request().method()).toBe("DELETE");
    expect(route.request().headers()["x-researchlens-request"]).toBe(
      "workspace",
    );
    if (++requests === 1) {
      await responseGate;
      return route.fulfill({
        status: 503,
        json: { detail: "Fixture failure" },
      });
    }
    deleted = true;
    return route.fulfill({ status: 202, json: { status: "cleanup_pending" } });
  });
  await page.goto("/library");
  const main = page.getByRole("main");
  await page.getByRole("button", { name: "Switch to dark theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await main.getByRole("checkbox", { name: "Use in research" }).check();
  await main
    .getByRole("button", { name: "Delete paper Fixture Alpha" })
    .click();
  const dialog = page.getByRole("dialog");
  const confirm = dialog.getByRole("button", { name: "Delete paper" });
  await confirm.click();
  try {
    await expect(dialog.getByRole("status")).toContainText("Deleting paper");
    await expect(confirm).toBeDisabled();
    await page.keyboard.press("Escape");
    await expect(dialog).toBeVisible();
    expect(requests).toBe(1);
  } finally {
    unblock();
  }
  await expect(dialog.getByRole("alert")).toContainText("HTTP 503");
  await confirm.click();
  await expect(main.getByRole("status")).toContainText(
    "Storage cleanup is pending",
  );
  await expect(
    main.getByRole("heading", { name: "Your library is empty" }),
  ).toBeVisible();

  await page.goto("/research");
  await page.getByRole("button", { name: "Toggle navigation" }).click();
  await page
    .getByRole("button", { name: answer.question, exact: true })
    .click();
  await expect(
    main.getByText("Some original papers are unavailable."),
  ).toBeVisible();
  const inspector = page.getByRole("complementary", {
    name: "Evidence inspector",
  });
  await main
    .getByRole("button", { name: "Source 1 · unavailable", exact: true })
    .click();
  await expect(
    inspector.getByText("Original document unavailable"),
  ).toBeVisible();
  await expect(inspector.getByText("Saved citation excerpt")).toBeVisible();
  await expect(
    inspector.getByRole("link", { name: "Open cited PDF page" }),
  ).toHaveCount(0);
  await main
    .getByRole("button", { name: "Source 2 · unavailable", exact: true })
    .click();
  await expect(
    inspector.getByText(asset.caption, { exact: false }),
  ).toBeVisible();
  await expect(inspector.getByRole("img")).toHaveCount(0);
  await expect(
    inspector.getByRole("link", { name: /Fixture Alpha/ }),
  ).toHaveCount(0);
  await page.goto("/reader/" + first);
  await expect(
    main.getByRole("heading", { name: "Original document unavailable" }),
  ).toBeVisible();
});
