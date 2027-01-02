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

## Persistence and authorization

A signed-in account owns each document. The catalog assigns an opaque document ID and tracks the SHA-256 content digest independently for same-owner duplicate detection. Text chunk IDs, visual asset IDs and Qdrant payloads are tied to the opaque ID. PDF and image integrity checks use content checksums. Older content-addressed pipeline inputs remain supported by internal services.

SQLite stores users, session digests, document metadata and ingestion state, and saved answers and comparisons with citation references. An interrupted ingest remains inaccessible until a retry completes and publishes the catalog row. The catalog and private files live on a durable volume alongside the embedded Qdrant index when enabled. The approved data path uses one backend worker. See [deployment and recovery](deployment.md).

An omitted document filter expands to the authenticated owner's ready documents and rejects empty workspaces. Explicit lists must be subsets of that workspace. The scope flows through dense, sparse, hybrid, reranking, multimodal, agent and comparison retrieval. PDF ranges and images use the same ownership check.

## Document deletion and history

An owner-scoped SQLite deletion record hides the paper before cleanup. The backend coordinates ingestion, retrieval and deletion with account-level read and write locks on the local volume. Dense retrieval, BM25 and visual reference lookup use the current ready-document scope. Cleanup verifies exact Qdrant counts for both collections and removes the original PDF and visual directory before finalizing SQLite. Saved answers keep their citation metadata and excerpt text. [Consistency, recovery and retention](document-deletion.md)

## Local startup and readiness

The local launcher validates configuration, builds the production frontend and binds both services to loopback. It checks SQLite readiness directly and through Vite's same-origin proxy. A separate command verifies Gemini model metadata and Qdrant collection dimensions without generating a response. The main app can start while external providers are unavailable, so existing library data and research history remain accessible. [Local startup and demonstration](interview-demo.md)

## Architectural Limitations

Parallel application processes would require coordinated ingestion, shared storage, distributed request limits and a different database strategy. Failed attempts can be recovered by re-uploading the same bytes. Offline benchmarks describe a small development dataset. External generation remains subject to model quota and the provider's data terms.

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
