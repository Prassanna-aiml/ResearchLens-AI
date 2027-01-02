# ResearchLens AI

**An evidence-first research intelligence workspace powered by multimodal and agentic RAG.**

ResearchLens AI helps students, researchers and engineers discover, organize, understand and compare scientific papers. Ask a question across selected PDFs, inspect the exact supporting text or scientific figure, and verify the answer against the original document.

**Verified local-first release** · **3,559 backend tests passed** · **50 benchmark questions** · **No additional paid services required for the verified workflow**

[Quick start](#quick-start) · [Features](#features-at-a-glance) · [Architecture](#system-architecture) · [Evaluation](#evaluation-and-benchmarking) · [Interview demo](docs/interview-demo.md) · [Documentation](#documentation)

![ResearchLens AI — live multimodal answer with an original scientific figure in the evidence inspector](docs/images/closure-multimodal.png)

*Actual application capture: a live question about Figure 1 of Attention Is All You Need, with the cited visual, caption and source page displayed alongside the answer.*

> **Release status:** complete for personal research and local technical interview demonstrations. Authentication, private persistent workspaces, document deletion and representative live provider workflows have been verified. Public hosting and deployed acceptance are deferred. See the [final acceptance record](docs/requirements-traceability.md).

---

## Why ResearchLens AI?

Scientific papers combine dense prose, equations, figures, tables and experimental results. A basic PDF chatbot can generate a response without making it easy to inspect the evidence or distinguish incompatible experiments.

ResearchLens AI combines several complementary retrieval strategies with an evidence-focused interface. Text and visual evidence are indexed separately, an adaptive research agent selects the appropriate tool, and the application validates source identifiers before displaying a grounded response. When evidence is insufficient, the system can abstain or return a clearly labelled partial result rather than invent a conclusion.

## Features at a glance

| Capability | What the application does |
|---|---|
| **Research library** | Upload PDFs, discover and import papers from arXiv, search the catalog, select research context, detect duplicate uploads and delete papers safely. |
| **Advanced text RAG** | Parse PDFs and sections; retrieve evidence using dense semantic search, BM25, reciprocal rank fusion and cross-encoder reranking. |
| **Scientific multimodal RAG** | Extract figures and table regions, associate captions and sections, prioritize explicit figure/table references, and send original image evidence to Gemini. |
| **Agentic research** | Use LangGraph to classify intent, select text or multimodal tools, assess evidence, perform bounded corrective retrieval and return execution events. |
| **Multi-paper comparison** | Retrieve evidence independently for each paper and produce structured, paper-specific findings, citations and limitations. |
| **Evidence inspector & PDF reader** | Open cited passages, captions and original images; navigate directly to the source PDF page, zoom and inspect figures or tables. |
| **Private persistent workspace** | Sign in, maintain an owner-scoped catalog and saved research history, and recover data across backend restarts. |
| **Evaluation lab** | Inspect recorded retrieval, ranking, answer, citation, abstention, agent, comparison and performance metrics. |

### 1. Discover and manage research papers

Import from arXiv or upload an existing PDF. Each account has its own catalog, with content-based duplicate detection, metadata, paper selection and recoverable ingestion.

![Research library containing a live arXiv import and indexed papers](docs/images/closure-library.png)

Discovery supports keyword and phrase searches, author/title/abstract/category filters, pagination and sorting, metadata caching and request coalescing. Search and validated PDF downloading share a process-local upstream rate limiter; Atom XML is parsed securely. Imported and manually uploaded papers use the same ingestion service.

[Research discovery implementation](docs/research-discovery.md)

### 2. Research questions with verifiable evidence

Grounded text responses cite retrieved passages. The evidence inspector shows the source, section, page and excerpt, and the integrated PDF reader opens the cited page. Markdown and mathematical expressions are rendered in the research workspace.

The multimodal pipeline additionally retrieves original figures and tables, including explicit references such as “Explain Figure 1.” The agent can select the appropriate research tool and return its completed execution report. These modes share the same authenticated document scope.

[Multimodal RAG](docs/multimodal.md) · [Agentic RAG](docs/agentic-rag.md) · [Frontend guide](frontend/README.md)

### 3. Compare papers without forcing unsupported conclusions

The comparison pipeline retrieves evidence independently for each selected paper, balances its context allocation and validates paper-specific citations. It distinguishes supported findings, limitations and partially comparable results.

![Live comparison of Transformer and BERT with architecture findings and source-specific citations](docs/images/closure-comparison.png)

*Actual acceptance result: both papers contributed evidence, while the answer identified why their reported experimental metrics were not directly comparable.*

[Multi-paper comparison](docs/multi-paper-comparison.md)

### 4. Complete document lifecycle

The library supports owner-scoped deletion, including indexed text and visual evidence, the original PDF and extracted assets. Deletion intent is persisted before cleanup, so the paper stops participating in retrieval even when cleanup requires a retry. Re-uploading after deletion creates a new document ID.

| Confirm the paper before deletion | Library after successful cleanup |
|:---:|:---:|
| ![Named delete confirmation dialog](docs/images/deletion-confirmation.png) | ![Successful deletion with the unrelated paper preserved](docs/images/deletion-cleanup.png) |

Saved research answers retain their excerpts and captions; unavailable sources are marked and their PDF/image navigation is disabled. A real Qdrant Cloud deletion check verified **3 → 0 text points and 1 → 0 visual points** for a disposable paper, while a control paper remained searchable. This measures logical deletion, not immediate physical disk reclamation.

[Deletion API, consistency and retention policy](docs/document-deletion.md)

### 5. A responsive evidence-first workspace

The three-panel interface brings navigation and research history, the research canvas, and source inspection together. Light/dark themes, responsive navigation, accessible controls and a dedicated evaluation lab support both desktop research and mobile browsing.

<p align="center">
  <img src="docs/images/day3-overview.png" alt="Light-theme desktop overview" width="68%">
  <img src="docs/images/closure-mobile-evaluation.png" alt="Dark-theme mobile evaluation dashboard" width="22%">
</p>

*Desktop overview (Day 3 capture) and the final mobile evaluation view. Final acceptance checked all eight routes at 320, 390, 768 and 1440 px.*

---

## Quick start

### Existing local installation

From the repository root:

```bash
./scripts/start-local.sh
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173), sign in or create a local account, and add research papers. Press **Ctrl+C** in the launcher terminal to stop both services.

The launcher reuses `backend/researchai`, builds the frontend, starts both services on loopback, checks API readiness and handles port collisions. It does not overwrite existing workspace data.

### Fresh checkout

Prerequisites: Python 3.11, Node.js 22.24.0, npm 10.9.9, Git, Bash, curl and lsof. The verified local environment is macOS; see [deployment notes](docs/deployment.md) for Linux/container considerations.

```bash
git clone https://github.com/Prassanna-aiml/ResearchLens-AI.git
cd ResearchLens-AI

# Create this environment only on a fresh installation.
cd backend
python3.11 -m venv researchai
researchai/bin/python -m pip install -r requirements.txt
cp -n .env.example .env

# Install locked frontend dependencies.
cd ../frontend
npm ci
cd ..
```

Configure the ignored `backend/.env` file using [the environment template](backend/.env.example). Do not commit credentials.

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Google Gemini generation credential |
| `GEMINI_MODEL` | Configured generation model; verified release uses `gemini-3.5-flash-lite` |
| `QDRANT_URL` and `QDRANT_API_KEY` | Existing Qdrant Cloud endpoint and credential |
| `QDRANT_PATH` | Optional durable local Qdrant directory, taking precedence over Cloud |
| `WORKSPACE_DB` and `UPLOAD_DIR` | Optional private workspace database and PDF storage paths |

Run a provider preflight without generating an answer or writing vectors, then launch:

```bash
./scripts/start-local.sh --check-providers
./scripts/start-local.sh
```

The first model startup may require internet access. Gemini and arXiv, and Qdrant Cloud when configured, require network connectivity. Local Qdrant does not automatically copy an existing Cloud index.

For hot reload, alternative ports, provider outages and a prepared live demonstration, see the [frontend guide](frontend/README.md) and [interview walkthrough](docs/interview-demo.md).

---

## System architecture

ResearchLens AI is a modular, single-backend local-first application. The browser sends requests through a same-origin frontend proxy; authentication and ownership checks are enforced by the FastAPI backend before retrieval or asset delivery.

```mermaid
flowchart TB
    U["React workspace · PDF.js"] --> P["Same-origin proxy"]
    P --> A["FastAPI · sessions · authorization"]

    subgraph Local["Private workspace and local compute"]
        A --> D["SQLite · accounts, catalog, history"]
        A --> S["Private PDF and visual files"]
        A --> R["MiniLM · BM25 · RRF · cross-encoder"]
        R --> W["Text / multimodal / agent / comparison workflows"]
    end

    R <--> Q["Qdrant · text and visual collections"]
    A --> X["arXiv discovery and import"]
    W --> G["Gemini · text and image generation"]
    G --> V["Citation validation · evidence assessment"]
    V --> A
```

*Local execution uses Vite's same-origin proxy; the checked-in private HTTPS deployment configuration uses a reverse proxy. Qdrant may run in Cloud or on a private local volume.*

### Document ingestion

```mermaid
flowchart TD
    A["PDF upload or arXiv import"] --> B["Validate PDF · owner-scoped duplicate check"]
    B --> C["Parse PDF and detect sections"]
    C --> D["Section-aware text chunks"]
    C --> E["Extract figures and table regions"]
    D --> F["MiniLM text embeddings"]
    E --> G["Caption / section association"]
    G --> H["Text-based visual representations"]
    G --> I["Original PNGs and manifests"]
    F --> J["Qdrant text collection"]
    H --> K["MiniLM visual embeddings"]
    K --> L["Qdrant visual collection"]
    J --> M["Publish ready catalog entry"]
    L -.->|Visual index status| M
    I -.->|Visual asset status| M
```

- **Text:** default chunk size of 220 tokens with 40-token overlap; section boundaries preserve context. MiniLM produces 384-dimensional normalized embeddings.
- **Visuals:** raster images, caption-associated vector figures and table regions preserve page, bounding box, caption, section and checksum metadata. Parent-child representations associate multiple searchable text segments with a single original asset.
- **Storage:** opaque owner-scoped document IDs separate identity from the SHA-256 content digest used for duplicate detection. Text and visual points use separate Qdrant collections; original PDFs and images stay in private file storage. An interrupted ingestion is not exposed as ready; visual indexing status and failures are reported separately.

### Hybrid retrieval and grounded generation

```mermaid
flowchart TD
    A["Research question and authorized paper scope"] --> B["Dense semantic retrieval"]
    A --> C["BM25 sparse retrieval"]
    B --> D["Reciprocal Rank Fusion"]
    C --> D
    D --> E["Cross-encoder reranking"]
    E --> F["Build evidence context"]
    A -->|Visual mode| G["Visual retrieval + exact reference lookup"]
    G --> H["Reference-priority merge and original images"]
    H --> F
    F --> I["Gemini generation"]
    I --> J["Normalize and validate source IDs"]
    J --> K{"Evidence outcome"}
    K -->|Supported| L["Cited answer"]
    K -->|Partial| M["Qualified result"]
    K -->|Insufficient / invalid| N["Abstain or reject"]
```

Dense retrieval captures semantic similarity; BM25 catches exact terminology. RRF combines their ranks without treating incompatible score scales as directly comparable. The cross-encoder then scores query–passage pairs to improve evidence ordering. Visual retrieval uses caption/metadata representations rather than native image embeddings, and original image parts are provided to Gemini for multimodal generation.

### Agentic research workflow

```mermaid
flowchart TD
    A["Research request"] --> B["Deterministic intent classification"]
    B --> C{"Selected tool"}
    C -->|Text| D["Text RAG"]
    C -->|Visual| E["Multimodal RAG"]
    D --> F["Assess evidence"]
    E --> F
    F --> G{"Corrective retrieval permitted?"}
    G -->|Yes, within budget| H["Adjust retrieval settings"]
    H --> C
    G -->|No| I["Finalize answer or abstention"]
    I --> J["Citations + execution report"]
```

LangGraph owns request-local state and bounded execution. Routing and corrective retrieval decisions do not require separate orchestration LLM calls. The agent preserves the original question and authorized paper scope, and evaluates structural evidence sufficiency; it does not claim full semantic entailment. The default maximum is two attempts; requests may configure one to three.

See [backend architecture](docs/architecture.md), [multimodal pipeline](docs/multimodal.md) and [agent workflow](docs/agentic-rag.md) for detailed contracts and design decisions.

---

## Technology stack

| Layer | Technologies |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS 4, React Router |
| Frontend state and contracts | TanStack Query, Zustand, Zod |
| Research rendering | React Markdown, KaTeX, React PDF / PDF.js |
| Backend | Python 3.11, FastAPI, Pydantic |
| PDF and visual processing | PyMuPDF |
| Embedding and reranking | Sentence Transformers, all-MiniLM-L6-v2, MS MARCO MiniLM cross-encoder, PyTorch |
| Retrieval | Qdrant, BM25, reciprocal rank fusion (RRF) |
| Generative AI and agents | Google Gemini, LangGraph |
| Research discovery | arXiv API, HTTPX, defusedxml |
| Private persistence | SQLite, owner-scoped file storage, expiring HTTP-only sessions |
| Quality and testing | pytest, pytest-cov, Ruff, Vitest, Playwright, Oxlint, Prettier |
| Deployment configuration | Docker Compose and private HTTPS reverse proxy; public deployment deferred |

## Evaluation and benchmarking

The reproducible evaluation framework uses **50 questions across two papers**, 132 measured retrieval searches, 11 saved benchmark reports and 10 evaluation figures. The frontend displays recorded development results rather than fabricated live statistics.

### Text retrieval: the impact of hybrid search and reranking

![Recorded text retrieval recall across dense, hybrid RRF and reranked strategies](evaluation/reports/figures/01_text_retrieval_recall.png)

| Strategy | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@5 | nDCG@5 | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense semantic | 15% | 30% | 50% | 55% | 0.2425 | 0.3046 | 462.18 ms |
| Hybrid RRF | 20% | 50% | 65% | 85% | 0.3600 | 0.4320 | 802.39 ms |
| Reranked hybrid | **30%** | **70%** | **75%** | 85% | **0.4767** | **0.5455** | 835.62 ms |

**Recall@5 improved by 25 percentage points (50% relative) over dense retrieval** on the 20 text queries. The ranking-quality benefit comes with additional retrieval latency.

| Ranking quality | Retrieval latency |
|:---:|:---:|
| ![Measured MRR and nDCG ranking quality](evaluation/reports/figures/02_text_ranking_quality.png) | ![Measured text retrieval latency](evaluation/reports/figures/03_text_retrieval_latency.png) |

### Visual evidence and answer evaluation

| Metric | Recorded result |
|---|---:|
| Explicit visual-reference Recall@1 after promotion | 100% |
| Citation ID validity | 100% |
| Visual reference-match precision | 41.67% |
| Visual reference evidence recall | 83.33% |
| Strict abstention | 33.33% |
| Safe rejection | 100% |
| Assistant-reviewed comparison correctness | 16.67% |

These measurements describe a small development benchmark with assistant-assisted source review, not independent expert annotation or a production accuracy guarantee. Limited comparison quality, strict abstention and reference precision remain areas for improvement.

![Dark-theme evaluation dashboard with recorded benchmark data](docs/images/day3-evaluation.png)

<details>
<summary><strong>Additional recorded benchmark charts</strong></summary>

| Visual retrieval recall | Exact-reference promotion |
|:---:|:---:|
| ![Visual retrieval recall](evaluation/reports/figures/04_visual_retrieval_recall.png) | ![Visual reference promotion](evaluation/reports/figures/05_visual_reference_promotion.png) |

| Answer correctness | Citation quality |
|:---:|:---:|
| ![Assistant-reviewed answer correctness](evaluation/reports/figures/06_answer_correctness.png) | ![Citation quality](evaluation/reports/figures/07_citation_quality.png) |

| Abstention outcomes | Pipeline latency |
|:---:|:---:|
| ![Abstention safety results](evaluation/reports/figures/08_abstention_safety.png) | ![Measured pipeline latency](evaluation/reports/figures/09_pipeline_latency.png) |

![Reported token consumption](evaluation/reports/figures/10_token_consumption.png)

</details>

[Full evaluation report](evaluation/reports/evaluation_report_v1.md) · [Methodology](docs/evaluation.md) · [Benchmark dataset](evaluation/datasets/research_benchmark_v1.json)

The reports can be regenerated from saved artifacts without additional LLM or retrieval requests using the optional [evaluation tooling](evaluation/requirements.txt). See the [dependency security notes](#security-and-known-limitations) before installing optional reporting packages.

---

## Verification and testing

| Final local release check | Result |
|---|---|
| Backend pytest | **3,559 passed**, 0 failed, 0 skipped; 8 warnings |
| Frontend unit tests | **7 Vitest tests passed** |
| Browser automation | **7 deterministic Playwright tests passed**; 3 separate opt-in live browser checks passed and are skipped in the default run |
| Code quality and build | Ruff, pip check, TypeScript, Oxlint, Prettier and production build passed |
| Live acceptance | Gemini text, multimodal, agent and two-paper comparison; Qdrant Cloud retrieval and deletion; arXiv discovery and import |
| Persistence and authorization | Session restoration, restart persistence, cross-user access denial, file and vector cleanup, deletion recovery |
| Dependency audit | 0 known npm findings; 0 known advisories in 112 backend requirements; one documented advisory in optional local benchmark tooling |

In the observed live two-paper result, the system returned a partial comparison because the papers used incompatible tasks, datasets and metrics. The latest release review reused the verified live acceptance evidence rather than generating additional answers.

### Run the checks

```bash
# Backend — from the repository root
cd backend
researchai/bin/python -m pytest -q
researchai/bin/ruff check app tests
researchai/bin/python -m pip check

# Frontend — continue from backend/
cd ../frontend
npm ls --depth=0
npm run typecheck
npm run lint
npm run format:check
npm test
npm run build
PLAYWRIGHT_CHANNEL=chrome npm run test:e2e
```

[Final acceptance and requirements traceability](docs/requirements-traceability.md) · [Day 3 live acceptance](docs/day3-live-acceptance.md) · [Day 4 verification](docs/day4-progress.md)

---

## API overview

The local FastAPI OpenAPI interface is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) when the backend is running.

| Domain | Endpoints (under `/api/v1`) |
|---|---|
| Health | `GET /health`, `GET /ready` |
| Authentication | `POST /auth/register`, `POST /auth/login`, `POST /auth/logout`, `GET /auth/session` |
| Workspace | `GET /workspace/documents`, `GET /workspace/exchanges` |
| Documents | `POST /documents/upload`, `DELETE /documents/{document_id}` |
| Private assets | `GET /documents/{document_id}/pdf`, `GET /documents/{document_id}/visuals`, `GET /documents/{document_id}/visuals/{asset_id}` |
| Discovery | `POST /research/search`, `POST /research/import` |
| Text and multimodal RAG | `POST /rag/ask`, `POST /rag/multimodal/ask` |
| Agent and comparison | `POST /agent/ask`, `POST /research/compare` |

Mutations require the `X-ResearchLens-Request: workspace` header. Document APIs, PDF ranges, images and retrieval are protected by authenticated ownership checks.

## Repository structure

```text
ResearchLens-AI/
├── backend/       FastAPI services, retrieval, ingestion, workspace and tests
├── frontend/      React research workspace, UI and browser tests
├── evaluation/    Benchmark dataset, recorded results, reports and figures
├── docs/          Architecture, workflows, screenshots and acceptance evidence
├── scripts/       Local launcher and reproducible evaluation utilities
├── deploy/        Private deployment configuration
└── compose.yaml   Single-instance private HTTPS setup
```

## Security and known limitations

- **Local-first delivery:** one backend instance with private persistent data. Public deployment and production load testing are deferred; the verified workspace allows up to 20 ready papers per account and displays the latest 100 saved exchanges. Selections apply to the current workspace session.
- **Evidence quality:** source-ID validation does not prove claim-level entailment. Visual extraction varies by PDF layout, visual retrieval uses text representations, table structures may need visual verification, and identical figure labels across papers can be ambiguous.
- **Provider dependency:** Gemini generation, arXiv discovery and Cloud Qdrant depend on provider availability and quotas. The free-tier development workflow incurred no additional cost; provider terms and quotas can change.
- **Document lifecycle:** deletion removes indexed evidence and private files, not saved historical answers/excerpts. Recoverable cleanup may remain pending after storage failures.
- **Build/performance:** the lazy PDF viewer is about 645 kB minified and triggers a Vite size advisory; the worker loads separately. The benchmark does not represent production concurrency or latency guarantees.
- **Dependency security:** release review found CVE-2026-137940 in Pillow 13.0.0 via optional Matplotlib benchmark tooling, with no affected application call path identified. A runtime-only install omits the optional reporting tooling; 143 targeted tests passed with Pillow and Matplotlib unavailable to Python imports. The documented fixed version was unreleased at review time. See the [reviewed advisory and mitigation](docs/known-limitations.md#pillow-advisory).

**Provider data use:** Gemini receives the question and selected evidence excerpts/images. Unpaid requests may be used for product improvement and human review. If using Qdrant Cloud, text and visual metadata are stored alongside vectors. Use public or otherwise appropriate research material and avoid confidential or personal content in unpaid Gemini requests.

[Known limitations](docs/known-limitations.md) · [Deployment decision](docs/deployment.md) · [Gemini API terms](https://aistudio.google.com/docs/terms#data-use-unpaid) · [Pillow advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)

## Documentation

| Guide | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Backend architecture, ingestion, retrieval, storage, service design |
| [Multimodal RAG](docs/multimodal.md) | Visual representations, exact references, generation and citations |
| [Agentic RAG](docs/agentic-rag.md) | LangGraph routing, corrective retrieval and execution trace |
| [Research discovery](docs/research-discovery.md) | arXiv integration, caching, limits and ingestion |
| [Paper comparison](docs/multi-paper-comparison.md) | Comparison planning, evidence allocation and attribution |
| [Document deletion](docs/document-deletion.md) | Ownership, consistency, cleanup recovery and retention |
| [Frontend](frontend/README.md) | Workspace routes, API layer, testing and deployment |
| [Evaluation](docs/evaluation.md) | Dataset preparation, metrics and reproducibility |
| [Final verification](docs/requirements-traceability.md) | Feature-by-feature acceptance and measured results |
| [Interview walkthrough](docs/interview-demo.md) | Startup, demo questions and provider-outage fallback |
| [Deployment](docs/deployment.md) | Local/private hosting decision and outstanding public constraints |
| [Known limitations](docs/known-limitations.md) | Release caveats and security mitigation |

## Development status

- [x] Project foundation and section-aware ingestion
- [x] Dense, sparse, hybrid and reranked retrieval
- [x] Multimodal and agentic RAG
- [x] arXiv discovery and multi-paper comparison
- [x] Reproducible evaluation framework
- [x] Responsive frontend and evidence inspection
- [x] Authentication, persistence and owner-scoped deletion
- [x] Full local acceptance and one-command startup
- [ ] Public deployment and deployed acceptance

## Author

**Prassanna M.** · [GitHub profile](https://github.com/Prassanna-aiml)

ResearchLens AI is an independent research portfolio project and is not endorsed by arXiv.

