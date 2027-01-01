# Multi-Paper Comparative Research

## Overview

ResearchLens AI supports structured comparison of two to
five indexed research papers across eight research dimensions.

Endpoint: POST /api/v1/research/compare

## Supported Dimensions

- Architecture
- Methodology
- Contributions
- Experimental results
- Computational complexity
- Memory efficiency
- Limitations
- Research gaps

## Processing Pipeline

1. Document identity resolution.
2. Dimension-specific query planning.
3. Independent paper-scoped retrieval.
4. Balanced evidence allocation.
5. Structured context construction.
6. Gemini structured generation.
7. Citation ownership validation.
8. Evidence and comparability assessment.
9. Validated comparison response.

## Implementation

- Semantic, hybrid RRF and reranked retrieval.
- Bounded concurrent retrieval.
- Equal per-paper evidence budgets.
- Round-robin dimension coverage.
- Evidence deduplication.
- Retrieval provenance preservation.
- Structured paper-specific findings.
- Citation ownership validation.
- Partial evidence handling and safe abstention.
- Thread-safe lazy service initialization.

## Response Statuses

- answered
- partial
- insufficient_evidence
- invalid_citations

## Development Verification

- 3076 automated backend tests passed.
- 764 additional tests since Step 20.
- Nine comparison integration tests passed.
- Four live scenarios returned HTTP 200 across multiple attempts.
- 24 of 24 executed live structural assertions passed.
- The recovered fourth scenario was inspected separately.

## Known Limitations

- Comparison currently uses text evidence only.
- Citation ownership does not establish semantic entailment.
- Generic publication checklist content can be retrieved.
- Background statements can be incorrectly attributed.
- Character budgets are not exact token budgets.
- Maximum-size live workloads remain untested.
- Concurrency limits are per request rather than global.
- Two generation attempts returned HTTP 503 before recovery.
- The underlying provider failure remains unidentified.
- Production load testing remains outstanding.

No additional external services or dependencies were introduced.
