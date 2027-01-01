# ResearchLens AI — Backend Architecture

## Architecture Overview

ResearchLens AI uses a modular FastAPI backend with
separate ingestion, retrieval, generation, validation,
and storage components.

## Text Ingestion

```mermaid
flowchart TD
    A[PDF Upload] --> B[Document Validation]
    B --> C[PDF Parsing]
    C --> D[Section Detection]
    D --> E[Section-aware Chunking]
    E --> F[MiniLM Embeddings]
    F --> G[Qdrant Text Collection]
```

The embedding model is all-MiniLM-L6-v2, producing
384-dimensional normalized vectors.

The default text chunk size is 220 tokens with a
40-token overlap. Section boundaries prevent chunks
from combining unrelated research sections.

## Text Retrieval

```mermaid
flowchart TD
    A[Research Question] --> B[Dense Retrieval]
    A --> C[BM25 Retrieval]
    B --> D[Reciprocal Rank Fusion]
    C --> D
    D --> E[Cross-encoder Reranking]
    E --> F[Context Construction]
    F --> G[Gemini Generation]
    G --> H[Citation Validation]
```

The backend supports semantic, hybrid_rrf, and
reranked text retrieval strategies.

Dense and sparse retrieval can execute concurrently.
RRF combines ranked lists without directly comparing
incompatible dense and BM25 scores.

The cross-encoder evaluates query-passage pairs
to improve final evidence ordering.

## Multimodal Architecture

```mermaid
flowchart TD
    A[Scientific PDF] --> B[Text Pipeline]
    A --> C[Visual Extraction]
    C --> D[Caption and Section Association]
    D --> E[Visual Asset Store]
    D --> F[Visual Representations]
    F --> G[Visual Embeddings]
    G --> H[Qdrant Visual Collection]

    I[Research Query] --> J[Text Retrieval]
    I --> K[Visual Retrieval]
    K --> L[Exact Reference Lookup]
    K --> M[Ranked Visual Search]
    L --> N[Reference-priority Merge]
    M --> N
    J --> O[Multimodal Context]
    N --> O
    E --> O
    O --> P[Gemini]
    P --> Q[Citation Normalization]
    Q --> R[Citation Validation]
    R --> S[Grounded Answer]
```

## Storage

Text and visual representations are indexed in
separate Qdrant collections.

Original scientific images and manifests are stored
locally with deterministic identifiers and SHA-256
integrity checks.

Visual representations retain parent asset metadata,
allowing multiple searchable representations to
refer to one original scientific image.

## Service Design

- Dependency injection for isolated testing
- Lazy initialization of expensive model services
- Reusable service instances within a process
- Thread-pool execution for blocking API operations
- Pydantic request and response validation
- Document-scoped retrieval filters
- Explicit retrieval provenance
- Deterministic identifiers for repeated ingestion

## Error Handling

The system distinguishes insufficient evidence,
invalid citations, upstream service failures, and
visual storage failures.

If visual ingestion fails after successful text
indexing, the upload response reports the visual
failure separately.

## Architectural Limitations

The system does not yet provide distributed ingestion
transactions or cross-process storage locking.

Local visual storage requires a deployment-compatible
persistence strategy before production hosting.

Multi-paper comparative research is implemented.
Comprehensive evaluation remains a subsequent milestone.

External research caching and rate limiting require
coordination before multi-worker deployment.

## Adaptive Research Agent

The research agent provides an orchestration layer above
the existing text and multimodal RAG services.

```mermaid
flowchart TD
    A[FastAPI Agent Endpoint] --> B[ResearchAgentService]
    B --> C[LangGraph]
    C --> D[Intent Classification]
    D --> E[Text RAG]
    D --> F[Multimodal RAG]
    E --> G[Evidence Assessment]
    F --> G
    G -->|Corrective retrieval| I[Adjust Retrieval Settings]
    I -->|Reuse text route| E
    I -->|Reuse multimodal route| F
    G -->|Terminal decision| H[Validated AgentResponse]
```

The corrective path reuses the original routing decision
and research question while modifying retrieval settings.

Each request has independent state and a bounded
execution budget.

See [Agentic RAG](agentic-rag.md) for the detailed
workflow, verification results and limitations.


## External Research Discovery

```mermaid
flowchart TD
    A[Research Search API] --> B[Discovery Service]
    B --> C[Query Builder and Cache]
    C --> D[Shared Rate Limiter]
    D --> E[arXiv Metadata API]
    E --> F[Secure Atom Parser]
    F --> G[Search Response]

    H[Research Import API] --> I[Import Service]
    I --> J[Identifier Validation]
    J --> K[PDF Downloader]
    K --> D
    D --> L[arXiv PDF Endpoint]
    L --> M[PDF Validation and SHA-256]
    M --> N[Shared Document Ingestion]

    O[Manual PDF Upload] --> N
    N --> P[Text Indexing]
    N --> Q[Optional Visual Indexing]
    P --> R[Document Response]
    Q --> R
```

Metadata search and PDF downloading share a
process-local rate limiter.

Manual uploads and arXiv imports share the
same document ingestion service.

## Partial-Evidence Generation

The text RAG generation policy distinguishes
complete evidence, partial evidence and abstention.

Grouped citations are normalized before strict
source identifier validation.

The existing response schema is preserved.

See [Research Discovery](research-discovery.md)
for configuration, security and deployment limitations.


## Multi-Paper Comparison

Comparison API -> Document Resolver -> Query Planner ->
Independent Retrieval -> Evidence Allocation ->
Context Builder -> Gemini Generation ->
Citation Validator -> Evidence Assessor -> Response.

The comparison service reuses existing text retrieval
and validates paper-specific citation ownership.

See [Multi-Paper Comparison](multi-paper-comparison.md).
