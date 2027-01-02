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

## Day 4 review

The Day 3 live record retained the partial status, two supported per-paper findings and six sources. It did not retain the full response or its per-dimension evidence audit. The exact cause of that request's partial result is unverified.

The separate committed v1 benchmark found all reference passages in the two-paper index, but the original query retrieved half of the reference evidence at 20. Section reordering did not improve recall in that run. Across five completed comparison cases, mean evidence recall was 0.40 and one answer was rated scientifically correct in assistant-assisted review. This identifies retrieval coverage as an observed constraint in the benchmark. It does not establish the cause of the individual Day 3 response. Citation ownership and safe partial responses remain enforced. [Benchmark artifact](../evaluation/results/comparison_benchmark_v1.json)

## Final local verification

The live Transformer/BERT comparison supported both papers in both requested dimensions with seven validated citations. The architecture was partially comparable, and the experimental results were not directly comparable. The API persisted the result, and the browser restored it from research history after restart. [Evidence counts and acceptance record](day4-progress.md#live-generation-evidence)
