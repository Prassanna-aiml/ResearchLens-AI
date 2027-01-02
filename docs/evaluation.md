# ResearchLens AI — Development Evaluation

## Evaluation Scope

These measurements describe development experiments
and acceptance tests.

They are not statistically representative production
benchmarks or general scientific accuracy guarantees.

## Automated Regression Testing

| Check | Result |
|---|---:|
| Automated tests passed | 1411 |
| Test failures | 0 |
| Warnings | 8 |
| Recorded execution time | 11.30 seconds |

Ruff, Python compilation, and Git diff validation
also passed.

## Section-aware Chunking

Reference paper: Attention Is All You Need, v7.

| Metric | Legacy | Section-aware |
|---|---:|---:|
| Text chunks | 59 | 66 |
| Mixed-section chunks | 28 | 0 |

Ten-query phrase-based retrieval experiment:

| Strategy | Legacy Hit Rate | Section-aware Hit Rate |
|---|---:|---:|
| Semantic | 60% | 50% |
| Hybrid RRF | 50% | 70% |
| Reranked | 60% | 80% |

The experiment uses phrase-based relevance proxies,
not comprehensive human relevance judgments.

## Visual Ingestion

| Metric | Result |
|---|---:|
| Scientific figures | 5 |
| Scientific tables | 4 |
| Unique visual assets | 9 |
| Visual representations | 15 |
| Embedding dimensions | 384 |
| Original PNG bytes | 767517 |

Repeated ingestion preserved asset identities and
did not introduce duplicate visual vectors.

Qdrant Cloud persistence and document isolation
were verified.

## Visual Retrieval Evaluation

Eighteen direct and paraphrased visual queries:

| Strategy | Hit@1 | Hit@3 | MRR |
|---|---:|---:|---:|
| Dense | 77.78% | 88.89% | 0.8333 |
| BM25 | 72.22% | 72.22% | 0.7361 |
| Hybrid RRF | 66.67% | 77.78% | 0.7222 |

Dense retrieval was retained as the provisional
default based on this limited experiment.

The benchmark used a permissive similarity threshold.
Production threshold calibration remains outstanding.

## Explicit Visual Reference Retrieval

For a combined Figure 1 and Figure 2 question:

| Retrieval Method | Requested Figure Coverage |
|---|---:|
| Original dense retrieval | 1/2 |
| Reference-aware retrieval | 2/2 |

This improvement applies to the tested query.

## Final Multimodal Acceptance

Question: Using Figures 1 and 2 and the research
text, explain how multi-head attention is used
within the Transformer.

| Metric | Result |
|---|---:|
| HTTP status | 200 |
| Acceptance checks | 9/9 |
| Requested figures cited | 2/2 |
| Text evidence cited | Yes |
| Exact reference provenance | Passed |
| Citation ID consistency | Passed |
| Original image payload | Passed |
| Retrieval latency | 4903.87 ms |
| Generation latency | 4783.28 ms |
| End-to-end latency | 9784.40 ms |
| Input tokens | 5434 |
| Output tokens | 447 |
| Total tokens | 5881 |

Individual figure reasoning, scientific table
reasoning, and unrelated-question abstention were
also verified during earlier live experiments.

## Engineering Issues Resolved

1. Floating-point bounding-box precision differences
   between cloud payloads and local manifests.
2. Grouped citations rejected by canonical citation
   validation.
3. Explicit visual references missing from semantic
   retrieval results.
4. Visual evidence discussed without its corresponding
   image citation.

## Evaluation Limitations

- Small query sets and one primary reference paper
- Single-request latency measurements
- No independent citation entailment evaluation
- No comprehensive PDF layout benchmark
- No production concurrency or load testing
- No guarantee of complete prompt-based attribution
- Local image storage durability not yet evaluated
  in a hosted environment

The comprehensive evaluation framework is documented in Step 22 below.


## Step 19 — Agentic RAG Acceptance

| Metric | Result |
|---|---:|
| Automated tests passed | 1727 |
| Live scenarios passed | 4/4 |
| Acceptance assertions passed | 36/36 |

Corrective retrieval was verified through automated
tests. Recorded live scenarios used one attempt.

## Step 20 — Research Discovery Acceptance

### Automated Regression

| Metric | Result |
|---|---:|
| Automated tests passed | 2312 |
| Additional tests since Step 19 | 585 |
| Failures | 0 |
| Warnings | 8 |
| Final regression execution time | 14.90 seconds |
| Targeted citation regression tests | 115 |
| Final live acceptance checks | 9/9 |

Ruff linting and dependency integrity passed.

### Metadata Discovery and Caching

| Metric | Result |
|---|---:|
| Matching papers | 24 |
| Returned papers | 5 |
| Uncached service latency | 54.3443 ms |
| Cached service latency | 0.1603 ms |
| Observed latency ratio | 339.04x |

Query: Attention Is All You Need.
Search mode: phrase.
Search field: title.

The ratio represents one observed cold-cache and
warm-cache request pair, not a general guarantee.

### Indexed Research Corpus

| Paper | arXiv ID | Pages | Text vectors | Visual vectors |
|---|---|---:|---:|---:|
| Attention Is All You Need | 1706.03762v7 | 15 | 66 | 15 |
| Tensor Product Attention Is All You Need | 2501.06425v7 | 46 | 252 | 46 |
| Total | — | 61 | 318 | 61 |

The corpus contained 35 visual assets:
16 figures and 19 tables.

### Final Live Acceptance

| ID | Check | Result |
|---|---|---|
| F01 | Backend health | Passed |
| F02 | Live arXiv discovery | Passed |
| F03 | Metadata caching | Passed |
| F04 | PDF import | Passed |
| F05 | Duplicate document identity | Passed |
| F06 | Text citation integrity | Passed |
| F07 | Multimodal RAG | Passed |
| F08 | Agentic RAG | Passed |
| F09 | Safe abstention | Passed |

### Latest Live HTTP Timings

| Scenario | Latency |
|---|---:|
| Complex text RAG | 6535.53 ms |
| Multimodal Figure 1 reasoning | 5944.36 ms |
| Agentic Table 2 reasoning | 3507.08 ms |
| Unrelated-question abstention | 1692.78 ms |
| Mean | 4419.94 ms |
| Median | 4725.72 ms |

These are individual observations, not production
latency benchmarks.

### Citation Integrity

The final text response retrieved eight chunks
and returned six cited sources.

Cited identifiers matched returned source identifiers.

The multimodal response cited Figure 1 on page 3.

The agentic response selected the multimodal tool
and returned Transformer big model BLEU scores
of 28.4 for English–German and 41.8 for English–French.

The unrelated question returned insufficient_evidence
with zero used chunks and no sources.

### Partial-Evidence Regression

Strict validation rejected a response mixing valid
citations with the reserved abstention token.

The updated generation policy returned supported
findings with six cited sources and an explicit
limitation for positional encoding.

Strict citation validation was preserved.

### Additional Limitations

- Incomplete complex-question retrieval coverage.
- No independent citation entailment evaluation.
- Small evaluation sample.
- No production distributed rate-limit testing.
- No automated paper license enforcement.
- No hosted storage durability evaluation.

Comprehensive evaluation results are documented in Step 22.


## Step 21 - Multi-Paper Comparison

| Metric | Result |
|---|---:|
| Automated tests passed | 3076 |
| Additional tests | 764 |
| Integration tests | 9/9 |
| Failures | 0 |
| Warnings | 8 |
| Regression time | 14.75 seconds |
| Live scenarios successful across attempts | 4/4 |
| Executed structural assertions | 24/24 |
| Indexed papers | 2 |
| Indexed text vectors | 318 |

### Recovered Experimental Comparison

| Metric | Result |
|---|---:|
| Retrieved chunks | 20 |
| Context chunks | 18 |
| Cited sources | 7 |
| Retrieval time | 7589.66 ms |
| Generation time | 4856.43 ms |
| Backend total time | 13445.10 ms |
| Total tokens | 6617 |

Reported successful token usage across four scenarios:
24,157 tokens.

Two earlier generation attempts returned HTTP 503.
The scenario later succeeded, but the cause remains unknown.

The recovered scenario was inspected separately without
rerunning its eight automated acceptance assertions.

Manual inspection identified incorrect attribution of
background statements and retrieval of generic publication
checklist guidelines as research limitations.

Structural citation validation does not establish
scientific correctness or semantic entailment.

## Step 22 — Comprehensive RAG Evaluation

### Evaluation Infrastructure

| Metric | Result |
|---|---:|
| Benchmark questions | 50 |
| Research papers | 2 |
| Research pages | 61 |
| Ground-truth evidence annotations | 50 |
| Expected scientific claims | 50 |
| Measured retrieval searches | 132 |
| Completed pipeline requests | 27 |
| Benchmark reports | 11 |
| Evaluation figures | 10 |
| Automated regression tests | 3547 |

### Text Retrieval Results

| Strategy | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@5 |
|---|---:|---:|---:|---:|---:|
| Semantic | 15% | 30% | 50% | 55% | 0.2425 |
| Hybrid RRF | 20% | 50% | 65% | 85% | 0.3600 |
| Reranked | 30% | 70% | 75% | 85% | 0.4767 |

Reranking achieved a 25 percentage-point improvement
in Recall@5, equivalent to a 50% relative improvement
over semantic retrieval on this development dataset.

### Visual Retrieval

| Strategy | Recall@1 | Recall@3 | Recall@5 |
|---|---:|---:|---:|
| Dense | 33.33% | 66.67% | 83.33% |
| BM25 | 33.33% | 75.00% | 91.67% |
| Hybrid RRF | 41.67% | 83.33% | 83.33% |

Exact-reference promotion recovered the expected visual
asset at rank one in all 36 measured searches involving
explicitly labelled figures and tables.

This does not establish equivalent performance on
unlabelled or image-only questions.

### Generation and Scientific Review

| Pipeline | Assistant-reviewed correct answers |
|---|---:|
| Text RAG | 6/6 |
| Multimodal RAG | 4/4 |
| Agentic RAG | 6/6 |
| Multi-paper comparison | 1/6 attempted |

These are assistant-assisted scientific source reviews,
not independent expert assessments.

### Known Quality Limitations

- Strict abstention succeeded in only 2 of 6 cases.
- Multi-paper comparison remains a major quality bottleneck.
- One comparison request failed during execution.
- No completed comparison passed every strict evaluation criterion.
- Citation identifier validity does not establish semantic entailment.
- Agentic retry behavior was evaluated using controlled offline tests.
- Agentic token consumption is not currently exposed.
- Six historical benchmark reports lack dataset checksums.
- The benchmark is small and uses only two research papers.
- No production load testing or independent scientific review was performed.

### Performance

The benchmark recorded 71,149 reported tokens across
21 requests with available token usage.

Six completed agentic requests lacked token telemetry.
Missing usage must not be interpreted as zero.

### Reproducibility

From the backend directory with the project environment active:

    python -m app.evaluation.runner

Live benchmarks require explicit permission:

    python -m app.evaluation.runner --mode retrieval --allow-live
    python -m app.evaluation.runner --mode visual --allow-live
    python -m app.evaluation.runner --mode answer --allow-live

Generate reports offline:

    python -m pip install -r ../evaluation/requirements.txt
    python ../scripts/generate_evaluation_report.py
    python ../scripts/generate_evaluation_summary.py

### Evaluation Artifacts

- [Consolidated evaluation report](../evaluation/reports/evaluation_report_v1.md)
- [Benchmark dataset](../evaluation/datasets/research_benchmark_v1.json)
- [Raw benchmark results](../evaluation/results/)
- [Evaluation figures](../evaluation/reports/figures/)

## Final local acceptance

The production frontend displayed the committed benchmark results during final browser acceptance. The local two-paper live comparison verified the research workflow with fresh provider evidence. It was not a new benchmark run and does not alter the recorded metrics. [Benchmark report](../evaluation/reports/evaluation_report_v1.md) · [Live acceptance](day4-progress.md#live-generation-evidence)
