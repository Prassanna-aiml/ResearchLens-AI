# ResearchLens AI — Evaluation Report

## 1. Executive Summary

This report summarizes measured development benchmarks.
All results are derived from saved evaluation artifacts.
Report generation requires no external API calls.

## 2. Evaluation Dataset

- Dataset version: 1.0.0
- Research papers: 2
- Total pages: 61
- Evaluation questions: 50

| Task | Questions |
|---|---:|
| abstention | 6 |
| agentic | 6 |
| comparison | 6 |
| multimodal | 12 |
| text | 20 |

## 3. Text Retrieval

| Strategy | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@5 | nDCG@5 | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| semantic | 15.00% | 30.00% | 50.00% | 55.00% | 0.2425 | 0.3046 | 462.18 ms |
| hybrid_rrf | 20.00% | 50.00% | 65.00% | 85.00% | 0.3600 | 0.4320 | 802.39 ms |
| reranked | 30.00% | 70.00% | 75.00% | 85.00% | 0.4767 | 0.5455 | 835.62 ms |

Reranking achieved 50.00% relative Recall@5 improvement over semantic retrieval.

![Text retrieval recall](figures/01_text_retrieval_recall.png)

![Ranking quality](figures/02_text_ranking_quality.png)

![Retrieval latency](figures/03_text_retrieval_latency.png)

## 4. Visual Retrieval

| Strategy | Recall@1 | Recall@3 | Recall@5 | Promoted Recall@1 |
|---|---:|---:|---:|---:|
| dense | 33.33% | 66.67% | 83.33% | 100.00% |
| bm25 | 33.33% | 75.00% | 91.67% | 100.00% |
| hybrid_rrf | 41.67% | 83.33% | 83.33% | 100.00% |

Exact-reference promotion was evaluated on explicitly labelled figure and table questions.

![Visual recall](figures/04_visual_retrieval_recall.png)

![Reference promotion](figures/05_visual_reference_promotion.png)

## 5. Answer Correctness

| Pipeline | Assistant-reviewed correctness |
|---|---:|
| Text | 100.00% |
| Multimodal | 100.00% |
| Agentic | 100.00% |
| Comparison | 16.67% |

Scientific reviews are assistant-assisted source reviews, not independent expert annotations.

![Answer correctness](figures/06_answer_correctness.png)

## 6. Citation Evaluation

| Metric | Result |
|---|---:|
| Citation ID validity | 100.00% |
| Reference-match precision | 41.67% |
| Reference evidence recall | 83.33% |
| Reviewed source support | 100.00% |

Citation validity does not establish claim-level entailment.

![Citation evaluation](figures/07_citation_quality.png)

## 7. Abstention and Hallucination

| Metric | Result |
|---|---:|
| Strict abstention | 33.33% |
| Safe rejection | 100.00% |
| False answers | 0.00% |
| False abstention | 0.00% |

![Abstention outcomes](figures/08_abstention_safety.png)

## 8. Latency and Token Consumption

| Pipeline | Requests | Mean latency | Median | P95 | Reported tokens |
|---|---:|---:|---:|---:|---:|
| text_rag | 6 | 3.933 s | 3.249 s | 6.723 s | 12,035 |
| multimodal_rag | 4 | 6.146 s | 5.651 s | 8.385 s | 24,615 |
| agentic_rag | 6 | 5.347 s | 5.145 s | 8.023 s | Unavailable |
| multi_paper_comparison | 5 | 6.663 s | 6.728 s | 9.333 s | 22,599 |
| abstention | 6 | 3.327 s | 3.117 s | 5.774 s | 11,900 |

- Completed generation-pipeline requests: 27
- Measured retrieval searches: 132
- Requests with reported token usage: 21
- Total reported tokens: 71,149

![Pipeline latency](figures/09_pipeline_latency.png)

![Token consumption](figures/10_token_consumption.png)

## 9. Limitations

- Small development benchmark sample sizes.
- Percentiles are descriptive, not production SLAs.
- Failed requests are excluded from latency statistics.
- Agentic response token usage is unavailable.
- Cold and warm requests are not separated.
- Different pipelines answer different questions.
- Reused answerable controls are not counted twice.
- Provider-reported token totals are preserved.
- No concurrency or production load testing.
- Only two research papers are represented.
- Reference annotations are not exhaustive.
- Visual retrieval uses caption and metadata representations.
- Explicit visual labels simplify reference recovery.
- Automated citation checks do not prove scientific entailment.
- Agentic retries were tested offline with controlled responses.
- Multi-paper comparison remains a major quality bottleneck.
- Strict abstention requires further improvement.

## 10. Reproducibility

Run from the backend directory with the project environment active:

    python ../scripts/generate_evaluation_report.py
    python ../scripts/generate_evaluation_summary.py

These commands reuse saved benchmark results.
No additional LLM or retrieval requests are performed.

## 11. Raw Benchmark Artifacts

- [abstention_benchmark_v1.json](../results/abstention_benchmark_v1.json)
- [agent_answer_benchmark_v1.json](../results/agent_answer_benchmark_v1.json)
- [agent_routing_benchmark_v1.json](../results/agent_routing_benchmark_v1.json)
- [answer_benchmark_v1.json](../results/answer_benchmark_v1.json)
- [citation_benchmark_v1.json](../results/citation_benchmark_v1.json)
- [comparison_benchmark_v1.json](../results/comparison_benchmark_v1.json)
- [multimodal_answer_benchmark_v1.json](../results/multimodal_answer_benchmark_v1.json)
- [performance_benchmark_v1.json](../results/performance_benchmark_v1.json)
- [retrieval_benchmark_v1.json](../results/retrieval_benchmark_v1.json)
- [visual_benchmark_v1.json](../results/visual_benchmark_v1.json)
- [visual_production_benchmark_v1.json](../results/visual_production_benchmark_v1.json)
