# ResearchLens AI frontend

The workspace includes an overview, a research library, arXiv discovery, grounded text and multimodal research, completed agent execution reports, a citation inspector, a PDF reader, paper comparison, evaluation, and settings.

The final UI pass organized the overview around the next research action and refined the sidebar, composer, typography, citations, evidence inspector, and benchmark charts. All eight routes were checked at 320, 390, and 768 px with fixture responses and existing local PDFs.

## Start the workspace

From the repository root run `./scripts/start-local.sh`. The launcher builds the frontend and starts the existing Python 3.11 backend at `backend/researchai`. It verifies the proxied API and prints the browser URL. Use `./scripts/start-local.sh --check-providers` to check provider metadata without generation.

For frontend development with hot reload, start the backend separately and run `npm run dev -- --host 127.0.0.1 --port 5173` from `frontend/`. The Vite proxy uses `http://127.0.0.1:8000` by default. Set `BACKEND_PROXY_TARGET` to match the local backend if you use a different port. [Interview and startup guide](../docs/interview-demo.md)

## Architecture

- `src/app` and `src/components/layout` own the router, query cache, responsive panel layout, and route error recovery. CSS theme tokens and system font fallbacks keep the app usable offline.
- `src/lib/api` centralizes HTTP behavior and validates consumed FastAPI fields with Zod. TanStack Query caches health, discovery and visual manifest requests, cancels outdated reads, and keeps upload, import and generation under explicit user control.
- `src/features` contains the workspace tools. Research, comparison, evaluation, the inspector and PDF.js load on demand. Markdown disables raw HTML and remote image rendering. Citation controls are generated for IDs in the response's source registry.
- `src/stores/workspace.ts` persists theme in the browser. The authenticated FastAPI catalog and research history hydrate the workspace after sign-in. Paper selection and the active evidence view are temporary. Text, multimodal and agent answers and paper comparisons are saved by FastAPI with their citations. The displayed agent trace comes from the final backend response.
- FastAPI serves stored PDFs by document ID with support for byte ranges. Text is selectable in PDFs with a text layer. Citations navigate to the returned page, with the evidence excerpt shown separately. Figures and tables display from the backend's visual manifest and image endpoints.

## Paper deletion

Open **Library**, choose **Delete paper**, check the title, and confirm or cancel. The dialog supports keyboard focus and Escape. The library reports pending cleanup after an accepted request, refreshes the catalog and removes the paper from active selections. Saved answers remain readable. An unavailable citation can open its saved excerpt or caption without trying to load the original PDF or image. [Retention and API contract](../docs/document-deletion.md)

## Evaluation

The dashboard projects allowlisted fields from the 11 committed v1 benchmark results at Vite load or build time. It displays retrieval and ranking metrics, answer and citation scores, abstention outcomes, visual retrieval with and without reference promotion, agent routing, comparison, latency, and token usage. Raw case records are outside the served frontend. The figures reflect a small measured development benchmark, with assistant-assisted source review and known weaknesses in comparison and strict abstention.

Regenerate the offline report from the repository root:

```bash
cd backend
researchai/bin/python -V
researchai/bin/python ../scripts/generate_evaluation_report.py
researchai/bin/python ../scripts/generate_evaluation_summary.py
```

[Benchmark methodology](../docs/evaluation.md) · [Captured evaluation screen](../docs/images/day3-evaluation.png)

## Tests and production preview

Run inside `frontend/`:

```bash
npm ls --depth=0
npm run typecheck
npm run lint
npm run format:check
npm test
npm run build
PLAYWRIGHT_CHANNEL=chrome npm run test:e2e
npm run preview
```

The deterministic browser suite serves the production bundle and covers all eight routes at phone, tablet and desktop widths. Separate opt-in tests exercise a real local backend and replay saved provider results. See the [final local acceptance record](../docs/day4-progress.md#resumed-closure-verification). An installed Google Chrome works with the command above. For Playwright-managed Chromium, install it with `npx playwright install chromium` and run `npm run test:e2e`. See the [Day 3 progress and verification record](../docs/day3-progress.md) for the distinction between mocked tests and live services.

The separate [live acceptance run](../docs/day3-live-acceptance.md) used Qdrant Cloud, Gemini, and arXiv. It covered upload and duplicate handling, citation-to-PDF navigation, real visual evidence, agent execution, and a partial two-paper comparison.

## Current limitations

- Legacy originals can be uploaded into a signed-in account. Saved research answers remain when a paper is deleted.
- Comparison responses can be partial when evidence is incomplete. The Day 3 comparison returned supported findings for both papers with six sources.
- Request cancellation stops the browser from waiting. The backend may finish a request already in progress. Generation requires configured Gemini access and is subject to provider quota.
- The PDF viewer is the largest lazy JavaScript chunk at about 645 kB minified and triggers Vite's chunk-size warning. The separately loaded PDF.js worker is about 1.27 MB. Scanned PDFs depend on available text, and the browser view can differ for unusual fonts or PDF encodings.

## Deployment

Build with the sibling `evaluation/` directory available. Serve the SPA and `/api/v1` behind one HTTPS origin. The proxy must forward upload bodies, cookies and PDF range requests. The checked-in Compose setup binds to loopback. See the [deployment decision and setup](../docs/deployment.md) and [Day 4 acceptance record](../docs/day4-progress.md).
