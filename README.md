# ResearchLens AI

> Multimodal and Agentic Research Intelligence Platform

ResearchLens AI is an AI-powered research workspace
designed to help students, researchers, and engineers
understand, analyze, discover, and compare scientific
research papers using advanced Retrieval-Augmented
Generation (RAG).

## Project Status

ResearchLens AI is complete as a local-first project for personal research and technical interview demonstrations. The verified release includes signed-in workspaces, persistent catalogs and research history, recoverable paper deletion, and a one-command launcher. Final acceptance exercised live Gemini text, multimodal, agent and comparison workflows. Public deployment is deferred. [Final verification record](docs/requirements-traceability.md) · [Interview walkthrough](docs/interview-demo.md)

## Implemented Features

### Advanced Text RAG

- PDF ingestion and metadata extraction
- Hierarchical section-aware chunking
- Sentence Transformer embeddings
- Qdrant vector indexing
- Dense semantic retrieval
- BM25 sparse retrieval
- Concurrent hybrid retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Citation-grounded question answering
- Insufficient-evidence handling

### Multimodal RAG

- Embedded raster image extraction
- Vector scientific figure extraction
- Scientific table detection and extraction
- Caption detection and association
- Visual section metadata
- Parent-child visual representations
- Separate visual vector collection
- Dense, BM25, and hybrid visual retrieval
- Exact figure and table reference matching
- Reference-priority evidence merging
- Original image integrity verification
- Native Gemini multimodal generation
- Citation normalization and validation
- Automatic multimodal document ingestion
- Visual manifest and image retrieval APIs

## Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI |
| PDF processing | PyMuPDF |
| Embeddings | Sentence Transformers, MiniLM |
| Vector database | Qdrant |
| Sparse retrieval | BM25 |
| Rank fusion | RRF |
| Reranking | MS MARCO MiniLM Cross-Encoder |
| Generation | Google Gemini |
| Agent orchestration | LangGraph |
| Research discovery | arXiv API, HTTPX |
| Secure XML parsing | defusedxml |
| Testing | pytest, pytest-cov |
| Code quality | Ruff |
| Version control | Git, GitHub |

## Research Workspace

ResearchLens AI now has a responsive, three-panel research workspace. It combines PDF upload and search, arXiv discovery and import, multi-paper context selection, and citation-grounded text, multimodal, and agent research. Citations open server-provided evidence and navigate to the stored PDF page. The workspace also includes structured paper comparison and an evaluation dashboard built from the recorded v1 benchmarks.

Use **Delete paper** in the library to remove an indexed PDF, its visuals and its search data. Saved research answers and citation excerpts remain in history with unavailable-source indicators. [Deletion policy](docs/document-deletion.md)

The frontend uses React 19, TypeScript, Vite, Tailwind CSS 4, React Router, TanStack Query, Zustand, and Zod. React Markdown and KaTeX render answers. React PDF and a locally bundled PDF.js worker render original documents. See the [frontend guide](frontend/README.md) for the architecture, verification and deployment considerations.

The final interface refinement clarified the overview and sidebar, centered the research composer on the question, and improved answer typography, evidence navigation, benchmark charts, and mobile controls.

Final local captures show [multimodal research](docs/images/final-multimodal.png), [paper comparison](docs/images/final-comparison.png), and [mobile evaluation](docs/images/final-mobile-evaluation.png). The [local library](docs/images/day4-local-library.png) shows a public arXiv import. Day 3 captures show the [light overview](docs/images/day3-overview.png) and [dark evaluation dashboard](docs/images/day3-evaluation.png).

## Workspace Architecture

```mermaid
flowchart LR
    Browser["React workspace and PDF.js"] --> Proxy["Same-origin HTTPS proxy"]
    Proxy --> API["FastAPI session and ownership checks"]
    API --> DB["SQLite accounts, catalog and research history"]
    API --> Files["Private PDFs and scientific visual assets"]
    API --> RAG["MiniLM, BM25, RRF and cross-encoder reranking"]
    RAG --> Index["Qdrant text and visual collections"]
    RAG --> Agent["Text, multimodal, LangGraph and comparison workflows"]
    Agent --> Gemini["Gemini generation"]
    Gemini --> Validation["Citation validation and abstention"]
    Validation --> API
```

Registration and login issue an expiring HTTP-only session cookie. The server stores only the session token digest and verifies document ownership before reading files or passing document IDs into any retrieval workflow. SQLite keeps accounts, document state, excerpts and cited answers across restarts. The same private volume holds the original files, visual manifests and optional embedded Qdrant index.

## Local Development

Use Node.js 22.24.0, npm 10.9.9, and the existing Python 3.11 interpreter in `backend/researchai`. Keep the backend's existing `.env`. When configuring a fresh checkout, use `backend/.env.example` as a reference. Set `GEMINI_API_KEY` and use `QDRANT_URL` with `QDRANT_API_KEY` for the existing cloud cluster. Set `QDRANT_PATH` to use a private local Qdrant directory. Credentials are backend-only. Use `backend/.env.example` for model, storage, session and resource settings.

Start both services from the repository root.

```bash
./scripts/start-local.sh
```

Open the printed URL, normally [ResearchLens AI](http://127.0.0.1:5173). Create a local account or sign in to your existing one. Press **Ctrl+C** in the launcher terminal to stop both services. The launcher reuses the existing environment and workspace data. To check Gemini and Qdrant without spending generation quota, run `./scripts/start-local.sh --check-providers`.

For alternative ports, a prepared walkthrough, and provider outage handling, see the [interview demonstration guide](docs/interview-demo.md). [Public hosting and private HTTPS deployment notes](docs/deployment.md)

## Selected API Endpoints

| Method | Endpoint |
|---|---|
| GET | /api/v1/health and /api/v1/ready |
| POST | /api/v1/auth/register, /api/v1/auth/login and /api/v1/auth/logout |
| GET | /api/v1/auth/session |
| GET | /api/v1/workspace/documents and /api/v1/workspace/exchanges |
| POST | /api/v1/documents/upload |
| DELETE | /api/v1/documents/{document_id} |
| POST | /api/v1/research/search |
| POST | /api/v1/research/import |
| POST | /api/v1/research/compare |
| POST | /api/v1/rag/ask |
| POST | /api/v1/agent/ask |
| POST | /api/v1/rag/multimodal/ask |
| GET | /api/v1/documents/{document_id}/pdf |
| GET | /api/v1/documents/{document_id}/visuals |
| GET | /api/v1/documents/{document_id}/visuals/{asset_id} |

The local OpenAPI documentation describes the request and response schemas. Mutating requests require the `X-ResearchLens-Request: workspace` header. Browser clients use the same origin for API calls and private assets.

## Testing

```bash
cd backend
researchai/bin/python -V
researchai/bin/python -m pytest -q
researchai/bin/ruff check app tests
```

Run the frontend checks from the repository root:

```bash
cd frontend
npm ls --depth=0
npm run typecheck
npm run lint
npm run format:check
npm test
npm run build
PLAYWRIGHT_CHANNEL=chrome npm run test:e2e
```

The full Day 3 backend regression passed 3,549 tests with eight warnings. After the final UI refinement, seven Vitest tests and four Playwright tests passed. The separate live acceptance run verified Qdrant Cloud retrieval, Gemini text and multimodal generation, agent execution, arXiv import, citation-to-PDF navigation, and a partial two-paper comparison. [Day 3 verification](docs/day3-progress.md) · [Live acceptance record](docs/day3-live-acceptance.md)

The document-deletion release passed 3,559 backend tests, seven Vitest tests, seven deterministic Playwright tests and three opt-in browser checks against a running backend. See the provider results, responsive coverage, audits and deployment limits. [Final verification](docs/requirements-traceability.md)

## Dependency security

The local audit found CVE-2026-137940 in Pillow 13.0.0, which is installed through the optional Matplotlib benchmark tooling. The backend uses PyMuPDF for PDFs and extracted visuals and has no Pillow `ImageMath` call path. In the release review, 143 upload, deletion and multimodal tests passed with both Pillow and Matplotlib unavailable to Python imports. Keep the application environment scoped to `backend/requirements.txt` where benchmark report generation is unnecessary. Pillow lists 13.1.0 as the fix, and that release was still unpublished at review. [Known limitations](docs/known-limitations.md) · [Upstream advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)

## Documentation

- [Backend architecture](docs/architecture.md)
- [Document deletion, storage and API](docs/document-deletion.md)
- [Final acceptance and requirements traceability](docs/requirements-traceability.md)
- [Known limitations](docs/known-limitations.md)
- [Multimodal RAG](docs/multimodal.md)
- [Evaluation Results](docs/evaluation.md)
- [Agentic RAG](docs/agentic-rag.md)
- [Research Discovery](docs/research-discovery.md)

## Development Roadmap

- [x] Project foundation
- [x] Core RAG pipeline
- [x] Advanced hybrid retrieval
- [x] Section-aware chunking
- [x] Multimodal intelligence
- [x] Agentic research workflows
- [x] arXiv paper discovery
- [x] Multi-paper comparison
- [x] Comprehensive RAG evaluation framework
- [x] Frontend integration
- [x] Local authentication and persistent private workspace
- [x] Owner-scoped document deletion and recoverable cleanup
- [ ] Public deployment and deployed acceptance

## Current Limitations

- The durable deployment uses one backend instance on a private volume. The library allows up to 20 ready papers per account and shows the latest 100 saved research exchanges, including comparisons. Paper selections apply to the current workspace session.
- Deleting a paper removes its files and indexed evidence. Saved research answers retain their excerpts and captions with unavailable-source indicators. Storage cleanup retries after provider or filesystem failures. [Deletion policy](docs/document-deletion.md)
- Comparisons depend on available evidence. The final live comparison cited findings from both papers and explained why their reported experiments could only be compared in part.
- The lazy PDF viewer is about 645 kB minified and triggers Vite's chunk-size warning. PDF.js also loads a separate worker.
- Visual retrieval uses text-based representations,
  not native image embeddings.
- Original scientific images are stored locally.
- Scientific table structures may require visual
  verification.
- Citation validation checks source identifiers,
  not full semantic entailment.
- Multi-document visual label disambiguation remains
  limited.
- Hosted service availability depends on provider
  quotas and configuration.

## Provider Data Use

Gemini receives the research query and selected text excerpts and images for generation. Google may use unpaid Gemini requests and answers for product improvement and human review. Use only material appropriate for those terms and keep sensitive, confidential or personal information out of unpaid Gemini requests. If configured, Qdrant Cloud stores vectors alongside document text and visual metadata. Review provider terms before indexing or generating with third-party content. [Gemini API terms](https://aistudio.google.com/docs/terms#data-use-unpaid) · [Deployment and provider limits](docs/deployment.md)

## Author

Prassanna M.

GitHub: https://github.com/Prassanna-aiml

## Agentic Research Orchestration

ResearchLens AI includes a LangGraph-based adaptive
research workflow with:

- Deterministic research intent classification
- Automatic text or multimodal research tool selection
- Evidence assessment and document-scope validation
- Bounded corrective retrieval
- Alternative visual retrieval strategies
- Citation-grounded responses and safe abstention
- Structured execution traces

**Endpoint:** `POST /api/v1/agent/ask`

The agentic milestone recorded 1,727 passing backend tests and four successful live agentic acceptance scenarios. Final local acceptance verified an actual tool trace and cited answer. [Final verification record](docs/requirements-traceability.md)

See [Agentic RAG Architecture](docs/agentic-rag.md)
for implementation details and limitations.


## Research Discovery

- Keyword and phrase search.
- Author, title, abstract and category filters.
- Pagination and sorting.
- Metadata caching and request coalescing.
- Shared upstream rate limiting.
- Secure XML parsing.
- Validated PDF downloading.
- Shared text and multimodal ingestion.
- Content-based duplicate detection within each account, with opaque document IDs.

Endpoints:

- POST /api/v1/research/search
- POST /api/v1/research/import

## Earlier Research Discovery Verification

The discovery milestone recorded 3,076 passing automated tests, 115 targeted citation regression tests and nine live acceptance checks.

These are development acceptance measurements,
not production accuracy guarantees.

Public deployment requires aggregate rate limiting,
license-aware access and durable visual storage.

ResearchLens AI is independent and is not endorsed
by arXiv.

See [Research Discovery](docs/research-discovery.md).


## Multi-Paper Comparison

Independent paper retrieval, balanced evidence allocation,
structured comparison generation and citation ownership validation.

See [Multi-Paper Comparison](docs/multi-paper-comparison.md).

## Evaluation and Benchmarking

ResearchLens AI includes a reproducible evaluation framework
covering text retrieval, multimodal retrieval, answer correctness,
citation integrity, agentic routing, multi-paper comparison,
abstention, latency and token consumption.

| Development benchmark | Result |
|---|---:|
| Day 2 regression baseline | 3,547 passed |
| Benchmark questions | 50 |
| Measured retrieval searches | 132 |
| Semantic Recall@5 | 50% |
| Hybrid RRF Recall@5 | 65% |
| Reranked Recall@5 | 75% |
| Explicit visual reference Recall@1 | 100% |
| Evaluation reports | 11 |
| Evaluation visualizations | 10 |

These results describe a limited two-paper development benchmark.
Multi-paper comparison and strict abstention remain areas
requiring improvement.

- [Full evaluation report](evaluation/reports/evaluation_report_v1.md)
- [Evaluation methodology](docs/evaluation.md)
- [Benchmark dataset](evaluation/datasets/research_benchmark_v1.json)
