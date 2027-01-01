# ResearchLens AI

> Multimodal and Agentic Research Intelligence Platform

ResearchLens AI is an AI-powered research workspace
designed to help students, researchers, and engineers
understand, analyze, discover, and compare scientific
research papers using advanced Retrieval-Augmented
Generation (RAG).

## Project Status

Under active development.

Advanced text, multimodal and agentic RAG, and arXiv
research discovery have passed development acceptance.

Multi-paper comparison is implemented.
Comprehensive evaluation, frontend integration and deployment remain planned.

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

### Planned Technologies

- React, TypeScript, and Tailwind CSS
- Vercel or equivalent frontend hosting

## Local Development

Requires Python 3.11 and access to configured Qdrant
and Gemini services.

```bash
cd backend
python3.11 -m venv researchai
source researchai/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Configure the required environment variables using
the example configuration.

Never commit API keys or local environment files.

Start the backend:

```bash
uvicorn app.main:app --reload
```

Interactive API documentation:

http://localhost:8000/docs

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
| GET | /api/v1/documents/{document_id}/visuals |
| GET | /api/v1/documents/{document_id}/visuals/{asset_id} |

See the generated OpenAPI documentation for complete
request and response schemas.

## Testing

```bash
cd backend
python -m pytest -q
python -m ruff check app tests
python -m compileall -q app tests
```

At the Step 18 acceptance checkpoint:

- 1,411 automated tests passed
- 9/9 final live multimodal acceptance checks passed
- Both explicitly requested figures were cited
- Scientific table reasoning and abstention were verified

These results describe development experiments, not
general production accuracy guarantees.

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
- [ ] Comprehensive RAG evaluation framework
- [ ] Frontend integration
- [ ] Deployment

## Current Limitations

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

## Latest Backend Verification

- 3,076 passing automated tests.
- 115 targeted citation regression tests.
- 9/9 final live acceptance checks.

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
| Automated regression tests | 3547 passed |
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
