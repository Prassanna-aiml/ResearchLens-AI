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

A comprehensive retrieval and generation evaluation
framework is a planned development milestone.
