# Day 4 production engineering

**Current phase** — Phase 4 feasibility reviewed. Phase 5 public deployment is blocked. Phase 6 local acceptance is in progress.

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
