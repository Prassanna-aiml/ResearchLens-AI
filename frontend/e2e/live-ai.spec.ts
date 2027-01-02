import { expect, test, type Page, type Response } from "@playwright/test";

const api = "/api/v1";
const textQuestion =
  "How many layers does the original Transformer encoder use?";
const visualQuestion =
  "In Figure 1 of Attention Is All You Need, what operation connects the encoder to the decoder?";
const agentQuestion =
  "Which optimizer is named in the Optimizer section of Attention Is All You Need? Give the optimizer name and cite the passage.";
const comparisonQuestion =
  "Compare the Transformer and BERT encoder architectures and explain whether their reported evaluation results are directly comparable.";

async function liveResult<T>(
  page: Page,
  pending: Promise<Response>,
): Promise<T> {
  const response = await pending;
  if (response.status() === 429) {
    await expect(page.getByRole("alert")).toContainText(/quota|rate limit/i);
    throw new Error(
      "Live quota reached. No further generation requests were made.",
    );
  }
  expect(response.status(), "live research request").toBe(200);
  return (await response.json()) as T;
}

type Evidence = {
  source_id: number;
  document_id?: string;
  page_number?: number;
  text?: string;
  asset?: { document_id: string; page_number: number; label: string };
};
type ResearchResult = {
  status: string;
  model?: string;
  answer: string;
  exchange_id: string;
  sources: Evidence[];
  cited_source_ids?: number[];
  tool?: string;
  attempts?: number;
  trace?: { node: string; action: string }[];
};
type ComparisonResult = {
  status: string;
  model: string;
  generation_performed: boolean;
  exchange_id: string;
  sources: Evidence[];
  evidence: {
    document_id: string;
    retrieved_chunks: number;
    context_chunks: number;
    cited_chunks: number;
  }[];
  comparisons: {
    dimension: string;
    comparability: string;
    limitations: string[];
    findings: { document_id: string; status: string; source_ids: number[] }[];
  }[];
  limitations: string[];
};

test("live Gemini workflows, citations and saved results", async ({ page }) => {
  test.skip(
    process.env.RESEARCHLENS_LIVE_AI !== "1",
    "Opt-in free-tier Gemini acceptance",
  );
  test.setTimeout(240_000);
  const browserErrors: string[] = [];
  page.on("pageerror", (error) => browserErrors.push(error.message));
  await page.goto("/discover");
  const resumeUser = process.env.RESEARCHLENS_LIVE_FIXTURE_USER;
  const replayOnly = process.env.RESEARCHLENS_LIVE_REPLAY_ONLY === "1";
  const screenshots = process.env.RESEARCHLENS_ACCEPTANCE_SCREENSHOTS;
  if (screenshots) await page.setViewportSize({ width: 1440, height: 1000 });
  if (replayOnly && !resumeUser)
    throw new Error("Replay requires a prepared fixture account.");
  if (!resumeUser)
    await page.getByRole("button", { name: "Create an account" }).click();
  await page
    .getByLabel("Username")
    .fill(resumeUser ?? "live-review-" + Date.now().toString(36));
  await page.getByLabel("Password").fill("local live verification account");
  await page
    .getByRole("button", { name: resumeUser ? "Sign in" : "Create account" })
    .click();
  await expect(
    page.getByRole("heading", { name: "Discover papers" }),
  ).toBeVisible();

  const navigation = page.getByRole("navigation", {
    name: "Workspace navigation",
  });
  if (!resumeUser) {
    for (const [identifier, includeVisuals] of [
      ["1706.03762", true],
      ["1810.04805", false],
    ] as const) {
      const response = await page.request.post(api + "/research/import", {
        headers: { "X-ResearchLens-Request": "workspace" },
        data: { identifier, include_visuals: includeVisuals },
        timeout: 80_000,
      });
      expect(response.status(), "public arXiv import " + identifier).toBe(200);
    }
  }
  const papers = (await (
    await page.request.get(api + "/workspace/documents")
  ).json()) as {
    arxivId: string;
    document_id: string;
    filename: string;
    metadata: { title: string };
  }[];
  const [first, bert] = ["1706.03762", "1810.04805"].map((identifier) => {
    const paper = papers.find((item) => item.arxivId === identifier);
    if (!paper) throw new Error("Missing public fixture " + identifier);
    return {
      id: paper.document_id,
      title: paper.metadata.title.trim() || paper.filename,
    };
  });
  await page.reload();
  await navigation.getByRole("link", { name: "Research", exact: true }).click();
  await page.getByRole("checkbox", { name: first.title }).check();
  const main = page.getByRole("main");
  const sidebar = page.getByRole("complementary", {
    name: "Evidence inspector",
  });
  async function ask(mode: string, question: string, path: string) {
    await page.getByLabel("Research mode").selectOption(mode);
    await page.getByLabel("Research question").fill(question);
    const pending = page.waitForResponse(
      (response) => response.url().endsWith(api + path),
      { timeout: 90_000 },
    );
    await page.getByRole("button", { name: "Ask question" }).click();
    const result = await liveResult<ResearchResult>(page, pending);
    expect.soft(result.status, mode).toBe("answered");
    expect.soft(result.exchange_id).toBeTruthy();
    expect.soft(result.sources.length).toBeGreaterThan(0);
    await expect
      .soft(main.getByRole("heading", { name: question, exact: true }))
      .toBeVisible();
    console.log(
      JSON.stringify({
        workflow: mode,
        status: result.status,
        model: result.model,
        answer: result.answer,
        sources: result.sources.map(({ source_id, page_number, asset }) => ({
          id: source_id,
          page: page_number ?? asset?.page_number,
          label: asset?.label,
        })),
        cited: result.cited_source_ids,
        tool: result.tool,
        attempts: result.attempts,
        events: result.trace?.map(({ node, action }) => ({ node, action })),
      }),
    );
    return result;
  }
  async function restored<
    T extends ResearchResult | ComparisonResult = ResearchResult,
  >(question: string): Promise<T> {
    const history = (await (
      await page.request.get(api + "/workspace/exchanges")
    ).json()) as {
      id: string;
      input: { query: string };
      answer: T;
    }[];
    const saved = history.find((exchange) => exchange.input.query === question);
    if (!saved || !["answered", "partial"].includes(saved.answer.status))
      throw new Error("No successful saved result: " + question);
    await page
      .getByRole("button", { name: question, exact: true })
      .first()
      .click();
    console.log(
      JSON.stringify({
        workflow: "saved-replay",
        question,
        sources: saved.answer.sources.length,
      }),
    );
    return { ...saved.answer, exchange_id: saved.id };
  }
  const text = resumeUser
    ? await restored(textQuestion)
    : await ask("text", textQuestion, "/rag/ask");
  expect.soft(text.answer).toMatch(/\b(six|6)\b/i);
  const textSource = text.sources.find((source) =>
    text.answer.includes("[" + source.source_id + "]"),
  );
  expect.soft(textSource?.document_id).toBe(first.id);
  if (textSource) {
    await main
      .getByRole("button", {
        name: "Source " + textSource.source_id,
        exact: true,
      })
      .click();
    await expect
      .soft(sidebar.getByLabel("Evidence excerpt"))
      .toHaveText(textSource.text ?? "");
    await sidebar.getByRole("link", { name: "Open cited PDF page" }).click();
    await expect
      .soft(page)
      .toHaveURL(new RegExp("page=" + textSource.page_number + "$"));
    await expect.soft(main.locator(".react-pdf__Page canvas")).toBeVisible();
    await main.getByRole("button", { name: "Zoom in" }).click();
    await expect.soft(main.getByText("125%")).toBeVisible();
    await main.getByRole("button", { name: "Zoom out" }).click();
    await main.getByRole("button", { name: "Next PDF page" }).click();
    await main.getByRole("button", { name: "Previous PDF page" }).click();
    await navigation
      .getByRole("link", { name: "Research", exact: true })
      .click();
  }

  const visual = resumeUser
    ? await restored(visualQuestion)
    : await ask("multimodal", visualQuestion, "/rag/multimodal/ask");
  const figure = visual.sources.find(
    (source) =>
      source.asset && visual.cited_source_ids?.includes(source.source_id),
  );
  expect.soft(figure?.asset?.label).toMatch(/figure\s*1\b/i);
  expect.soft(figure?.asset?.document_id).toBe(first.id);
  if (figure) {
    await main
      .getByRole("button", { name: "Source " + figure.source_id, exact: true })
      .click();
    const image = sidebar.getByRole("img");
    await expect.soft(image).toBeVisible();
    await expect.soft
      .poll(() =>
        image.evaluate((element: HTMLImageElement) => element.naturalWidth),
      )
      .toBeGreaterThan(0);
  }

  const agent = replayOnly
    ? await restored(agentQuestion)
    : await ask("agent", agentQuestion, "/agent/ask");
  expect.soft(agent.answer).toMatch(/\bAdam\b/i);
  expect.soft(agent.trace?.length).toBeGreaterThan(2);
  expect.soft(agent.tool).toBe("text_rag");
  await main.getByText("Completed agent execution report").click();
  await expect
    .soft(main.locator(".agent-report ol li"))
    .toHaveCount(agent.trace?.length ?? 0);

  async function compare() {
    await navigation.getByRole("link", { name: "Compare" }).click();
    await main.getByRole("checkbox", { name: bert.title }).check();
    await main
      .getByRole("checkbox", { name: "architecture", exact: true })
      .check();
    await main
      .getByRole("checkbox", { name: "methodology", exact: true })
      .uncheck();
    await main
      .getByRole("checkbox", { name: "limitations", exact: true })
      .uncheck();
    await main.getByLabel("Comparison question").fill(comparisonQuestion);
    const comparePending = page.waitForResponse(
      (response) => response.url().endsWith(api + "/research/compare"),
      { timeout: 90_000 },
    );
    await main.getByRole("button", { name: "Run comparison" }).click();
    return liveResult<ComparisonResult>(page, comparePending);
  }
  const comparison = replayOnly
    ? await restored<ComparisonResult>(comparisonQuestion)
    : await compare();
  expect.soft(comparison.generation_performed).toBe(true);
  expect.soft(["answered", "partial"]).toContain(comparison.status);
  const architecture = comparison.comparisons.find(
    (item) => item.dimension === "architecture",
  );
  for (const id of [first.id, bert.id]) {
    const finding = architecture?.findings.find(
      (item) => item.document_id === id,
    );
    expect.soft(finding?.status).toBe("supported");
    expect.soft(finding?.source_ids.length).toBeGreaterThan(0);
    expect
      .soft(
        finding?.source_ids.every((citation) =>
          comparison.sources.some(
            (source) =>
              source.source_id === citation && source.document_id === id,
          ),
        ),
      )
      .toBe(true);
  }
  console.log(
    JSON.stringify({
      workflow: "comparison",
      model: comparison.model,
      status: comparison.status,
      papers: comparison.evidence,
      dimensions: comparison.comparisons,
      limitations: comparison.limitations,
      citedPages: comparison.sources.map(
        ({ source_id, document_id, page_number }) => ({
          id: source_id,
          document_id,
          page: page_number,
        }),
      ),
    }),
  );

  await page.reload();
  for (const [question, result] of [
    [textQuestion, text],
    [visualQuestion, visual],
    [agentQuestion, agent],
    [comparisonQuestion, comparison],
  ] as const) {
    await page
      .getByRole("button", { name: question, exact: true })
      .first()
      .click();
    await expect
      .soft(main.getByRole("heading", { name: question, exact: true }))
      .toBeVisible();
    const source = result.sources[0];
    if (source) {
      await main
        .getByRole("button", {
          name: "Source " + source.source_id,
          exact: true,
        })
        .first()
        .click();
      await expect
        .soft(
          sidebar.getByText(
            "Page " + (source.page_number ?? source.asset?.page_number),
            { exact: true },
          ),
        )
        .toBeVisible();
    }
  }
  const history = (await (
    await page.request.get(api + "/workspace/exchanges")
  ).json()) as { id: string }[];
  expect
    .soft(history.map(({ id }) => id))
    .toEqual(
      expect.arrayContaining([
        comparison.exchange_id,
        agent.exchange_id,
        visual.exchange_id,
        text.exchange_id,
      ]),
    );
  if (screenshots) {
    await main
      .getByRole("heading", { name: /^architecture$/i })
      .scrollIntoViewIfNeeded({ timeout: 5000 });
    await page.screenshot({ path: screenshots + "/final-comparison.png" });

    await page
      .getByRole("button", { name: visualQuestion, exact: true })
      .first()
      .click();
    if (!figure)
      throw new Error("Expected a saved figure citation for the screenshot.");
    await main
      .getByRole("button", { name: "Source " + figure.source_id, exact: true })
      .click();
    await expect(sidebar.getByRole("img")).toBeVisible();
    await expect
      .poll(() =>
        sidebar
          .getByRole("img")
          .evaluate((image: HTMLImageElement) => image.naturalWidth),
      )
      .toBeGreaterThan(0);
    await page.screenshot({ path: screenshots + "/final-multimodal.png" });

    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/evaluation");
    await page.getByRole("button", { name: "Switch to dark theme" }).click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    await expect(
      page.getByRole("heading", { name: "Evaluation", exact: true }),
    ).toBeVisible();
    await page.screenshot({
      path: screenshots + "/final-mobile-evaluation.png",
    });
  }
  expect(browserErrors).toEqual([]);
});
