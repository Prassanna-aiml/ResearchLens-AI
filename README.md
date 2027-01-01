# ResearchLens AI

> Multimodal and Agentic Research Intelligence Platform

ResearchLens AI is an AI-powered research workspace
designed to help students, researchers, and engineers
understand, analyze, discover, and compare scientific
research papers using advanced Retrieval-Augmented
Generation (RAG).

## Project Status

Day 3 is complete for local development. The React workspace integrates the FastAPI research, discovery, and comparison APIs and displays recorded evaluation results. Deployment is reserved for Day 4.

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

## Day 3 Frontend

ResearchLens AI now has a responsive, three-panel research workspace. It combines PDF upload and search, arXiv discovery and import, multi-paper context selection, and citation-grounded text, multimodal, and agent research. Citations open server-provided evidence and navigate to the stored PDF page. The workspace also includes structured paper comparison and an evaluation dashboard built from the recorded v1 benchmarks.

The frontend uses React 19, TypeScript, Vite, Tailwind CSS 4, React Router, TanStack Query, Zustand, and Zod. React Markdown and KaTeX render answers. React PDF and a locally bundled PDF.js worker render original documents. See the [frontend guide](frontend/README.md) for the architecture, verification and deployment considerations.

The final interface refinement clarified the overview and sidebar, centered the research composer on the question, and improved answer typography, evidence navigation, benchmark charts, and mobile controls.

Earlier Day 3 captures show the [light overview](docs/images/day3-overview.png) and [dark evaluation dashboard](docs/images/day3-evaluation.png).

## Local Development

Use Node.js 22.24.0, npm 10.9.9, and the existing Python 3.11 interpreter in `backend/researchai`. Keep the backend's existing `.env`. When configuring a fresh checkout, use `backend/.env.example` as a reference. Qdrant is required for indexing and retrieval, and grounded generation requires configured Gemini access. The provider credentials stay in the backend.

Start the backend from the repository root:

```bash
cd backend
researchai/bin/python -c 'import sys; print(sys.executable, sys.version.split()[0]); assert sys.prefix != sys.base_prefix'
researchai/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

In a second terminal at the repository root:

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Open [ResearchLens AI](http://127.0.0.1:5173) and [FastAPI documentation](http://127.0.0.1:8000/docs).

## Selected API Endpoints

| Method | Endpoint |
|---|---|
| POST | /api/v1/documents/upload |
| POST | /api/v1/research/search |
| POST | /api/v1/research/import |
| POST | /api/v1/research/compare |
| POST | /api/v1/rag/ask |
| POST | /api/v1/agent/ask |
| POST | /api/v1/rag/multimodal/ask |
| GET | /api/v1/documents/{document_id}/pdf |
| GET | /api/v1/documents/{document_id}/visuals |
| GET | /api/v1/documents/{document_id}/visuals/{asset_id} |

See the generated OpenAPI documentation for complete
request and response schemas.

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

## Documentation

- [Backend Architecture](docs/architecture.md)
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
- [ ] Deployment

## Current Limitations

- The document library is browser-local, and research history clears on reload.
- Comparisons depend on available evidence. Live acceptance returned a partial comparison with two supported findings and six sources.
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

## Day 4 Requirements

Before public deployment, add authentication and document-level authorization for document retrieval and research operations. Put PDFs and extracted visuals in persistent private storage and verify the deployed app end to end, including SPA routing, upload and PDF range handling, provider connectivity, and access enforcement.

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

**Verification:** 1,727 passing backend tests and
four successful live agentic acceptance scenarios.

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
- Content-based duplicate document identity.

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
