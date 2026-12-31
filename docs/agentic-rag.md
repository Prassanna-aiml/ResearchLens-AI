# Agentic RAG Architecture

## Overview

ResearchLens AI implements adaptive research orchestration
using LangGraph.

The agent selects an appropriate research tool, executes
retrieval and generation, assesses the returned evidence,
and performs bounded corrective retrieval when necessary.

The workflow uses deterministic routing and retry policies
rather than additional LLM calls for orchestration.

## Dependencies

- Python 3.11
- LangGraph 1.3.6
- FastAPI
- Qdrant
- Sentence Transformers
- PyTorch
- Google Gen AI SDK

## Workflow

```mermaid
flowchart TD
    A[Research request] --> B[Classify intent]
    B --> C{Research tool}
    C -->|Text| D[Text RAG]
    C -->|Visual| E[Multimodal RAG]
    D --> F[Assess evidence]
    E --> F
    F --> G{Retry permitted?}
    G -->|Yes| H[Correct retrieval]
    H --> C
    G -->|No| I[Finalize]
    I --> J[Validated agent response]
```

## Research tools

### Text RAG

- Dense semantic retrieval
- BM25 sparse retrieval
- Reciprocal rank fusion
- Cross-encoder reranking
- Section-aware evidence
- Citation-grounded generation

### Multimodal RAG

- Text retrieval
- Scientific visual retrieval
- Exact figure and table reference lookup
- Original scientific image evidence
- Multimodal generation
- Citation validation

## Intent classification

The classifier identifies explicit scientific visual
references and visual evidence keywords.

Text research requests use the text RAG tool.
Visual research requests use the multimodal RAG tool
when visual retrieval is enabled.

Classification is deterministic and requires no
additional generation API calls.

## Corrective retrieval

The default maximum number of attempts is two.
Requests may configure between one and three attempts.

For an initial text top_k of five:

| Attempt | Text top_k | Visual strategy |
|---------|------------|-----------------|
| 1 | 5 | Dense |
| 2 | 10 | Hybrid RRF |
| 3 | 20 | BM25 |

Text retrieval is capped at twenty chunks.

The visual strategy schedule applies only to multimodal
research.

Retries are permitted only when evidence is insufficient,
the attempt budget remains available, and a meaningful
retrieval configuration change is possible.

Invalid responses are rejected rather than blindly retried.

The original question and document scope are preserved.

## Evidence assessment

The agent checks:

- Research tool and response consistency
- Original question preservation
- Answer availability
- Citation validation status
- Document scope
- Required scientific visual evidence
- Explicit figure and table references

Evidence assessment is structural and heuristic.
It does not establish semantic entailment for every claim.

## API

POST /api/v1/agent/ask

Example request:

```json
{
  "query": "Using Figures 1 and 2, explain attention.",
  "document_ids": [],
  "top_k": 5,
  "visual_top_k": 3,
  "max_attempts": 2,
  "allow_visuals": true
}
```

The response includes:

- Original research question
- Research answer
- Execution status
- Research intent
- Selected tool
- Routing reason
- Attempt count
- Evidence assessment status
- Cited text and visual sources
- Citation identifiers
- Structured execution trace
- Total execution latency

Terminal execution statuses:

- answered
- insufficient_evidence
- failed

Rejected research responses are not exposed to clients.

## State management

Each research request receives independent graph state.

The compiled graph is reused through a thread-safe
application service provider.

No persistent conversational memory or cross-request
agent state is required.

## Verification

Final backend regression:

- 1,727 passing automated tests
- Zero failed tests
- Eight non-blocking warnings
- Regression runtime: 11.87 seconds
- Agent API coverage: 100%
- Agent service coverage: 100%
- Agent provider coverage: 100%

## Live acceptance

Verified using Attention Is All You Need,
arXiv:1706.03762v7.

| Scenario | Tool | HTTP latency (ms) | Result |
|----------|------|-------------------|--------|
| Positional encoding | Text RAG | 9290.92 | Pass |
| Figure 1 | Multimodal RAG | 7807.42 | Pass |
| Figures 1 and 2 | Multimodal RAG | 6485.14 | Pass |
| Unrelated question | Text RAG | 5201.02 | Pass |

All four requests returned HTTP 200 and satisfied
the structural acceptance checks.

Mean HTTP latency: 7196.13 ms.

Live acceptance used one attempt per request to conserve
generation API quota.

Corrective retrieval was verified through automated tests.

These measurements are integration observations from
a small sample, not a controlled performance benchmark.

## Limitations

- Heuristic intent classification
- No claim-level semantic entailment verification
- No persistent agent memory
- No aggregate token accounting across retries
- Limited live acceptance sample
- Multi-document visual reference ambiguity
- Production concurrency and load testing pending
- External API quotas and availability constraints

## Cost considerations

LangGraph orchestration runs locally.

Routing, evidence assessment and retry decisions do not
require additional LLM calls.

Existing retrieval models and configured generation
services are reused.

No new paid service is introduced by this milestone.
