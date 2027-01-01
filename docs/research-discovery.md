# ResearchLens AI — Research Discovery

## Overview

ResearchLens AI integrates the public arXiv metadata API
with its existing text and multimodal RAG pipeline.

Users can discover, import, index and analyze scientific
papers without manually downloading each PDF.

## Metadata Discovery Workflow

```mermaid
flowchart TD
    A[Research Request] --> B[Request Validation]
    B --> C[Safe Query Builder]
    C --> D[Canonical Cache Key]
    D --> E{Cache Hit}
    E -->|Yes| F[Cached Response]
    E -->|No| G[Request Coalescing]
    G --> H[Shared Rate Limiter]
    H --> I[arXiv Metadata API]
    I --> J[Secure Atom Parser]
    J --> K[Validated Metadata]
    K --> L[Metadata Cache]
    L --> M[Search Response]
```

## PDF Import Workflow

```mermaid
flowchart TD
    A[Selected Paper] --> B[Identifier Validation]
    B --> C[Canonical PDF URL]
    C --> D[Shared Rate Limiter]
    D --> E[Bounded PDF Download]
    E --> F[PDF Validation]
    F --> G[SHA-256 Content Identity]
    G --> H[Shared Document Ingestion]
    H --> I[Section-aware Text Chunking]
    H --> J[Optional Visual Extraction]
    I --> K[Text Embeddings]
    J --> L[Visual Representations]
    K --> M[Qdrant Text Collection]
    L --> N[Qdrant Visual Collection]
    J --> O[Local Visual Storage]
    M --> P[Import Response]
    N --> P
    O --> P
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /api/v1/research/search | Discover papers |
| POST | /api/v1/research/import | Import papers |

## Search Request

```json
{
  "query": "Attention Is All You Need",
  "search_mode": "phrase",
  "search_field": "title",
  "categories": ["cs.CL", "cs.LG"],
  "start": 0,
  "max_results": 5,
  "sort_by": "relevance",
  "sort_order": "descending"
}
```

| Parameter | Default | Supported values |
|---|---|---|
| query | Required | 1–500 characters |
| search_mode | keywords | keywords, phrase |
| search_field | all | all, title, author, abstract |
| categories | Empty list | Up to 10 categories |
| start | 0 | 0–1000 |
| max_results | 10 | 1–50 |
| sort_by | relevance | relevance, submittedDate, lastUpdatedDate |
| sort_order | descending | ascending, descending |

Responses contain normalized metadata, authors,
abstracts, categories, timestamps, canonical URLs,
pagination information, cache status and timing.

## Import Request

```json
{
  "identifier": "1706.03762v7",
  "include_visuals": true
}
```

Supported inputs include modern and legacy arXiv
identifiers, abstract URLs and PDF URLs.

The import response includes content identity,
download size, timings and the shared document
ingestion result.

Use document.document_id for subsequent RAG requests.

## Query Construction

- Unicode normalization and input validation.
- Quoted keywords combined using AND.
- Phrase-based searching.
- Category filters combined using OR.
- No direct execution of raw user query expressions.

## Metadata Cache

- Canonical SHA-256 cache keys.
- Fixed TTL expiration.
- LRU eviction.
- Thread-safe access.
- Defensive response copying.
- Concurrent identical-request coalescing.
- Successful empty results can be cached.
- Failed upstream requests are not cached.

## Rate Limiting

Metadata requests and PDF downloads share a
process-local rate limiter.

Requests are serialized throughout response streaming
and closure, with a minimum interval after completion.

Metadata requests support bounded transient-failure
retries and Retry-After cooldowns.

PDF downloads do not automatically retry.

## Configuration

| Setting | Value |
|---|---|
| Metadata API | https://export.arxiv.org/api/query |
| Minimum request interval | 3 seconds |
| Concurrent requests | 1 per process |
| Metadata attempts | 3 |
| Initial retry backoff | 3 seconds |
| Maximum retry delay | 30 seconds |
| Cache capacity | 128 entries |
| Cache TTL | 900 seconds |
| Metadata response limit | 5 MiB |
| PDF size limit | 25 MiB |
| PDF page limit | 300 |
| PDF timeout configuration | 30 seconds |
| Cooperative download deadline | 90 seconds |

The retry-delay limit does not bound the entire
request-lock acquisition time.

## Security and Reliability

- Trusted arXiv hosts and canonical URLs.
- Arbitrary external download URLs rejected.
- HTTP redirects disabled.
- Secure XML parsing using defusedxml.
- Bounded metadata and PDF response sizes.
- PDF content-type and signature validation.
- Encryption, repair and page-count checks.
- SHA-256 content identity.
- Sanitized upstream error responses.

PDF validation is not complete malware detection
or parser sandboxing.

## Shared Ingestion

Manual uploads and arXiv imports use the same
DocumentIngestionService.

Repeated imports preserve content-based identity,
but may repeat indexing work.

Visual ingestion failures are reported separately
from successful text indexing.

## Error Handling

| HTTP status | Meaning |
|---|---|
| 404 | Paper not found |
| 413 | PDF exceeds size limit |
| 422 | Invalid request or unprocessable PDF |
| 429 | Rate limit or upstream cooldown |
| 502 | Invalid upstream response or download failure |
| 503 | Required upstream service unavailable |

## Citation Reliability

Text and multimodal RAG share canonical citation
normalization and validation.

Grouped citations such as [1, 2] are normalized
to [1][2] before validation.

Partial answers retain supported cited findings
and explicitly describe evidence limitations.

Mixed abstention tokens, malformed citations and
unknown source identifiers are rejected.

Citation validation does not establish full
factual entailment.

## External Service Policy

ResearchLens AI is independent and is not endorsed
by arXiv.

Official references:

- https://info.arxiv.org/help/api/tou.html
- https://info.arxiv.org/help/api/user-manual.html

The published policy was reviewed on 2027-01-01.

The implementation is designed for local,
user-initiated research and discovery.

Public redistribution requires appropriate
licenses or permissions.

Public deployment must address license-aware access,
third-party processing and aggregate rate limiting.

## Verification

- 2,312 automated backend tests passed.
- Eight warnings were reported.
- 115 targeted citation regression tests passed.
- Nine final live acceptance checks passed.
- Real metadata discovery and caching verified.
- PDF import and duplicate identity verified.
- Text, multimodal and agentic RAG verified.
- Unrelated-question abstention verified.

See [Evaluation Results](evaluation.md).

## Current Limitations

- Process-local cache and rate limiter.
- No persistent arXiv import provenance registry.
- No automatic paper license enforcement.
- No distributed ingestion transactions.
- Cooperative PDF download deadline.
- No independent PDF parser sandbox.
- Incomplete retrieval coverage for complex queries.
- Citation validation does not guarantee accuracy.
- Local visual storage requires hosted persistence.
- Public deployment requires security review.
