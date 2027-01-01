# Day 4 production engineering

**Current phase** — Phases 0–4 and local Phase 6 verification complete. Phase 5 and deployed Phase 6 acceptance are blocked.

**Baseline** — Clean `main` and local `origin/main` matched Day 3 closure at `4f8902289fd614b886a58aa676db34c6a993937f`. Local Git evidence does not verify GitHub independently. Day 1 and Day 2 implementation history is recorded in Git and the architecture and feature guides. [Day 3 verification](day3-progress.md) · [Live results](day3-live-acceptance.md) · [Architecture](architecture.md)

**Runtime** — Apple Silicon, Node 22.24.0, npm 10.9.9 and the existing Python 3.11.18 environment. Frontend dependencies are present. Docker is not on PATH. No production container or hosting configuration exists at the baseline.

## Traceability matrix

VERIFIED denotes an evidenced result in the environment identified in the row. PARTIAL denotes a demonstrated capability with a known gap. UNVERIFIED denotes missing acceptance evidence. BLOCKED denotes an unmet prerequisite. All deployed acceptance remains unverified.

| Capability | Status | Existing evidence | Outstanding limitation | Production acceptance |
|---|---|---|---|---|
| PDF upload, parsing and section-aware chunking | VERIFIED | Day 3 upload indexed a synthetic PDF. Section parser and chunker have backend tests. | No user ownership at baseline | Valid files index by section, invalid and oversized inputs fail, interrupted imports recover |
| Document catalog, duplicate handling and selection | PARTIAL | Day 3 confirmed single entry for repeat upload and library filtering | Browser-local catalog, globally hash-addressed storage | Owner-only server catalog, per-owner duplicates, restart persistence |
| Embeddings and Qdrant indexing and retrieval | VERIFIED | Day 3 live indexing and semantic results | Public route and shared namespace | Live compatible dimensions, scoped writes and retrieval |
| BM25, hybrid and RRF | VERIFIED | Named regression suites and committed development benchmarks | Shared retrieval scope at baseline | Scoped results for all strategies with and without an explicit filter |
| Cross-encoder reranking | VERIFIED | Named reranking tests and recorded benchmark | Production runtime footprint unmeasured | Real CPU reranking with bounded concurrency and acceptable resource use |
| Gemini text, citations and abstention | VERIFIED | Day 3 grounded Transformer answer and PDF citation. Abstention has benchmark and regression evidence. | Provider error handling and prompt boundaries need review | Live supported and unsupported questions, validated citations and recoverable provider errors |
| PDF.js, PDF range delivery and navigation | PARTIAL | Day 3 live cited page and reader, backend range tests | Hash URL lacks owner authorization at baseline | Authorized HTTPS range delivery and cross-user denial |
| Figures, tables, visual indexing and delivery | VERIFIED | Day 3 imported paper reported 26 assets. Live Figure 1 image loaded. | Visual manifests and assets lack ownership at baseline | Real extraction, scoped searches, private assets, correct figure and page |
| Gemini multimodal RAG | VERIFIED | Day 3 live figure answer and citation | Private-provider data terms and production behavior unverified | Live image and text reasoning within authorized scope |
| LangGraph research agent | VERIFIED | Day 3 four-event tool trace and sufficient grounded answer | Production budgets and authorization unverified | Real tool selection, evidence checks, bounded failure and sanitized event trace |
| arXiv discovery and import | VERIFIED | Day 3 real search and 252 indexed chunks from import | Import storage and duplicate semantics shared at baseline | Live discovery, validated download, scoped and repeatable import |
| Multi-paper comparison | PARTIAL | Day 3 partial response with two per-paper findings and six sources | Cause of partial coverage unverified | Authorized documents, supported per-paper attribution, explainable abstention |
| Evaluation dashboard | VERIFIED | Day 3 verified 88 cells, 24 score rows and three aggregates against 11 committed outputs | Offline development evidence | Production bundle renders actual metrics and states experimental context |
| Research history and citation persistence | PARTIAL | Day 3 research UI and history within one session | History clears on reload | Owner-specific answers and citations survive restart |
| Authentication, sessions and isolation | UNVERIFIED | Baseline has no application authentication | All protected workflow acceptance pending | Two users, session expiry and owner-only access to every research surface |
| Workspace, responsive routes and themes | VERIFIED | Day 3 eight routes and 320, 390 and 768 px sweeps | Authenticated UI needs regression | All controls work, keyboard and theme checks, live browser acceptance |
| Free public deployment | BLOCKED | No deployed URL or provisioned services recorded | Feasibility, external authorization and publication approval pending | Complete application verified over HTTPS at zero additional cost |

## Phase 0 decisions and checks

- FastAPI routes and same-origin frontend proxy are existing integration points. The frontend persists its catalog and selections in Zustand. The backend stores hash-addressed PDFs and visual manifests alongside a shared Qdrant collection.
- Existing local data and Qdrant records must stay intact. Private workspaces need explicit ownership and a non-destructive re-ingestion path for legacy PDFs.
- No regression suite was rerun during the audit. Prior counts were 3,549 backend tests with eight warnings, seven Vitest tests and four Playwright tests. Their context is recorded in the Day 3 notes.

## Resume

Run `git status --short --branch` and `git log -5 --oneline`. The Phase 0 commit is the commit introducing this file. Continue with configuration validation and minimal provider probes using `backend/researchai`. Use `frontend/` for npm commands. Keep existing secrets and data in place. Public deployment and pushing require explicit approval.

## Phase 1 provider and configuration results

- Configured Gemini credential authenticated for metadata and the configured model was found. Text and image generation retain Day 3 live evidence. Fresh generation is pending confirmation that the configured project uses unpaid quota. API metadata does not establish billing status.
- Configured Qdrant Cloud credential authenticated. The existing collection uses cosine at dimension 384 and returned a ranked result. No new cloud vectors were written. Readiness checks configuration without contacting AI providers.
- One live arXiv search and a public PDF download completed. Full import was deferred to private-ingestion verification.
- Offline CPU smoke run measured 2.02 s through embedding model initialization, 0.07 s for one embedding, 0.03 s for cross-encoder load, 0.07 s for two pairs and 640 MiB process peak RSS on macOS. Both models used their existing cache. This is a lower bound under a small workload and is not Linux container sizing.
- Targeted backend suite passed 12 tests with five PyMuPDF warnings. Ruff passed on changed files. PyTorch aborts under the default macOS sandbox and ran successfully through approved local execution.
- Phase 1 adds configuration validation, static readiness, managed-client cleanup, HTTPS validation for the cloud endpoint, a persistent local Qdrant option, and bounded transient Gemini retry. Existing quota responses remain immediate.

## Phase 2 persistence foundation

- Added versioned SQLite storage for users, session digests, document ownership and ingestion status, catalog metadata, and research exchanges. A durable local volume hosts SQLite, uploaded PDFs, visual manifests and optionally the local Qdrant index. A future multi-instance service needs shared PostgreSQL and private object storage.
- Private ingestion reserves an owner-specific ID and publishes metadata only after indexing. Identical PDFs submitted by two owners receive independent IDs. Retrying a failed reservation reuses its ID and upserts its vector points. PDF writes use temporary files and atomic replacement. Existing PDFs and vectors remain untouched. Users can re-upload originals from the legacy storage directory into their account.
- Targeted storage, upload and ingestion suite passed 39 tests and six warnings. The new storage test reopened the database, verified failed ingestion recovery and confirmed two independent catalogs and exchange histories. The authenticated API and browser wiring follow in Phase 3.
- Safe hard deletion and orphan cleanup are pending. Failed rows stay hidden and are recoverable by re-uploading their inputs.

## Phase 3 authentication, access control and browser persistence

- Added application-managed passwords with salted scrypt, revocable opaque sessions stored as digests, expiry, same-origin mutation verification, HttpOnly cookie delivery and Secure cookies in production. React restores the session and fetches the user's catalog and latest 100 exchanges. Theme remains a browser preference. Active paper selection is temporary.
- Catalog, metadata, PDF ranges and visual paths require owner access. API retrieval fills an omitted filter with the user's ready document IDs and rejects foreign IDs before running the pipeline. Text, multimodal and agent answers are saved server-side with citations. arXiv imports use owner-scoped ingestion.
- Added body and upload limits, request upload deadline, two concurrent API mutations, IP throttling, sanitized validation and API failures, bounded text indexing and a 20-ready-document workspace limit. These are single-process controls intended for a small deployment.
- Targeted backend suite passed 225 tests with six warnings. The local integration used two real independent accounts, SQLite, the cached embedding model, durable local Qdrant and private PDF byte ranges through a restart. Seven Vitest and four mocked Playwright tests passed. TypeScript, Oxlint and the frontend production build passed. The PDF viewer bundle still raises Vite's size warning.
- Application access controls protect the stored workspace. Google may use unpaid Gemini API inputs and outputs for improvement and human review. Send only material appropriate for those terms. Qdrant Cloud receives text and visual metadata along with vectors. [Gemini API terms](https://aistudio.google.com/docs/terms#data-use-unpaid)

## Phase 4 deployment feasibility

- **Public gate BLOCKED.** Render's free instance is below measured RSS and uses ephemeral disk. New Hugging Face compute Spaces require a paid plan. Static hosting can serve the frontend but leaves the full backend and durable storage unresolved. Oracle A1 is technically plausible for an existing eligible tenancy, which was not established. No provider account, resource, trial or billing arrangement was created.
- Added a CPU backend Dockerfile, a frontend build and Caddy image, a restricted Docker build context, a workspace volume, an interactive account provisioning command and same-origin loopback HTTPS routing. The production configuration closes public registration and leaves the backend port unpublished.
- Verified Compose YAML parsed and checked the provisioning CLI and Ruff. A Docker or Podman runtime was not available. Linux image build, runtime startup, TLS and resource validation are pending. The frontend production bundle built locally.
- Skipped Phase 5 public deployment under the mandatory gate. Continue Phase 6 with live loopback workflow acceptance, dependency checks and full regression. [Deployment decision and setup](deployment.md)

## Phase 6 local acceptance

| Acceptance area | Status | Evidence and remaining work |
|---|---|---|
| Accounts, sessions and persistence | VERIFIED locally | Two real accounts, registration, invalid and valid login, logout, restoration, server-side expiry and cross-user denial. A reopened workspace retained catalog, PDF access and an answer with its exchange ID. |
| Library and private assets | VERIFIED locally | Real PDF upload, duplicate handling, PDF.js rendering, byte ranges, arXiv-imported visuals and owner-only PDF and manifest access. Regression tests cover invalid PDFs and request limits. Deletion is unavailable. |
| arXiv | VERIFIED locally | Real search and import of public paper `1706.03762` through the application. The import populated the catalog and produced an image served through the authorized visual endpoint. |
| Dense, BM25, hybrid, RRF and reranking | VERIFIED locally | Cloud metadata and a ranked query passed. The live loopback service used real 384-dimensional embeddings and persistent local Qdrant. Two-user scope and omitted-filter behavior passed. Automated suites cover sparse, hybrid, fusion, section-aware retrieval and reranking. |
| Grounded text and citations | PARTIAL | Real local abstention and saved history passed. Day 3 verified live Gemini text and source navigation. Fresh paid-status-sensitive Gemini generation and deployed acceptance are pending. |
| Multimodal RAG | PARTIAL | Real local visual extraction, visual indexing and private delivery passed. Day 3 verified Gemini image reasoning and figure attribution. Fresh live model generation remains pending. |
| Agentic execution | PARTIAL | Automated agent, retry, evidence and trace checks passed. Day 3 verified live execution. No fresh quota-consuming agent request was sent. |
| Multi-paper comparison | PARTIAL | Authorization and deterministic tests passed. Day 3 produced a partial result. The v1 benchmark identified retrieval coverage as an observed limitation. It cannot establish the cause of that specific response. [Comparison review](multi-paper-comparison.md#day-4-review) |
| Evaluation | VERIFIED locally | Production Vite build derived metrics from the committed benchmark artifacts. Browser regression covered the benchmark layout and development context. |
| UI and accessibility | VERIFIED for exercised workflows | Browser tested the approved navigation, responsive panels, keyboard, theme, library, reader and research controls. The provider-backed portions of the research flow used deterministic responses in the regression suite. |
| Reliability and dependency checks | PARTIAL | Cross-user access, expired sessions, oversized payloads, SQLite recovery and provider error cases have local coverage. Full production load, cold start and proxy/TLS checks remain unverified. |
| Public deployment | BLOCKED | No approved zero-cost public host was established. No production URLs or deployed screenshots exist. Compose and Dockerfiles are prepared, but no installed container runtime could build or run them here. |

[Local library screenshot showing the verified arXiv import](images/day4-local-library.png)

### Final regression results

- Backend pytest passed **3,551 tests** with **eight warnings**, zero failures and zero skips. The warnings came from PyMuPDF SWIG bindings and local Qdrant's payload-index behavior. Full backend Ruff and `pip check` passed. OSV returned no affected packages in the 112 committed Python pins.
- Frontend TypeScript, Oxlint, Prettier, npm dependency tree, seven Vitest tests and the production bundle passed. Four Playwright regression tests used mocked responses. The separate live loopback Playwright test used the backend, isolated SQLite, local Qdrant and live arXiv. The PDF viewer retains Vite's chunk-size warning.
- npm initially reported four low-severity dependency findings from two transitive KaTeX copies. An npm override deduplicates to the already pinned KaTeX 0.19.8. Re-running the official npm audit reported zero known vulnerabilities. [KaTeX advisory](https://github.com/advisories/GHSA-238p-pmpm-9mq7)
- The repository secret scan found no configured secret values, recognized credential formats or private data paths among Day 4 changes. Existing environment files and Day 3 data were kept in place.
- The live browser check uncovered a visual extraction failure caused by using a workspace ID as a byte digest. The extractors now verify independent content digests while keeping visual assets and vectors scoped to the workspace ID.

### Reproduce local acceptance

Build the frontend with `npm run build` in `frontend/`. From `backend/` use the existing interpreter and an isolated state directory. The development server listens on loopback for this test.

```bash
test_state="$(mktemp -d)"
WORKSPACE_DB="$test_state/workspace.sqlite3" UPLOAD_DIR="$test_state/uploads" \
QDRANT_PATH="$test_state/qdrant" APP_ENV=development ALLOW_REGISTRATION=true \
EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
researchai/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 18040
```

In a second terminal under `frontend/`, run the live test. It creates two test accounts and imports a public PDF. It does not generate Gemini answers.

```bash
BACKEND_PROXY_TARGET=http://127.0.0.1:18040 RESEARCHLENS_LOCAL_ACCEPTANCE=1 \
PLAYWRIGHT_CHANNEL=chrome npm run test:e2e -- e2e/local-acceptance.spec.ts
```

### Local phase commits

| Phase | Commit |
|---|---|
| 0 audit | `12e514b` |
| 1 providers and configuration | `bf6cde2` |
| 2 storage foundation | `12fa833` |
| 3 authentication and workspace integration | `5dc30d7` |
| 4 self-hosting configurations and feasibility | `1c69a74` |
| 5 public deployment | Blocked at feasibility and approval gate |
| 6 local acceptance and fixes | `7223167` |
| Latest local commit | Documentation and screenshot commit containing this table |

### Resume from closure

- Run `git status --short --branch` and `git log --oneline 4f89022..HEAD`. The final documentation commit is the commit recording this closure. Day 4 commits are local and require explicit push approval.
- Confirm the existing Gemini project is on unpaid quota in AI Studio without sharing secrets. Use only public or non-sensitive fixtures for the remaining live text, multimodal, agent and comparison requests. Capture the comparison's per-dimension evidence audit if it remains partial.
- If the owner supplies an eligible host and approves publication, validate the production Linux build and private HTTPS configuration first. Verify providers, browser authentication, persistence and the live acceptance matrix on that host. Use the provider's secret manager. Do not enable billing or a paid trial.
