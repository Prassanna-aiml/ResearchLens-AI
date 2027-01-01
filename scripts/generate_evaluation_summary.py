"""Generate the consolidated evaluation report offline."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
REPORTS = ROOT / "evaluation" / "reports"


def load(name):
    path = RESULTS / f"{name}_benchmark_v1.json"
    return json.loads(path.read_text(encoding="utf-8"))


def percent(value):
    return f"{value * 100:.2f}%"


def main():
    dataset = json.loads(
        (ROOT / "evaluation/datasets/research_benchmark_v1.json").read_text(
            encoding="utf-8"
        )
    )

    retrieval = load("retrieval")["summaries"]
    visual = load("visual")["summary"]
    production = load("visual_production")["summary"]
    answer = load("answer")["summary"]
    citation = load("citation")["summary"]
    multimodal = load("multimodal_answer")["summary"]
    agent = load("agent_answer")["summary"]
    comparison = load("comparison")["summary"]
    abstention = load("abstention")["summary"]
    performance = load("performance")

    cases = dataset["cases"]
    papers = dataset["papers"]

    lines = [
        "# ResearchLens AI — Evaluation Report",
        "",
        "## 1. Executive Summary",
        "",
        "This report summarizes measured development benchmarks.",
        "All results are derived from saved evaluation artifacts.",
        "Report generation requires no external API calls.",
        "",
        "## 2. Evaluation Dataset",
        "",
        f"- Dataset version: {dataset['dataset_version']}",
        f"- Research papers: {len(papers)}",
        f"- Total pages: {sum(p['page_count'] for p in papers)}",
        f"- Evaluation questions: {len(cases)}",
        "",
        "| Task | Questions |",
        "|---|---:|",
    ]

    for task in sorted({case["task"] for case in cases}):
        count = sum(case["task"] == task for case in cases)
        lines.append(f"| {task} | {count} |")

    lines.extend(
        [
            "",
            "## 3. Text Retrieval",
            "",
            "| Strategy | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@5 | nDCG@5 | Mean latency |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for strategy, item in retrieval.items():
        metrics = item["metrics"]
        recalls = [percent(metrics[str(k)]["recall"]) for k in (1, 3, 5, 10)]

        lines.append(
            f"| {strategy} | "
            + " | ".join(recalls)
            + f" | {metrics['5']['mrr']:.4f}"
            + f" | {metrics['5']['ndcg']:.4f}"
            + f" | {item['mean_latency_ms']:.2f} ms |"
        )

    baseline = retrieval["semantic"]["metrics"]["5"]["recall"]
    reranked = retrieval["reranked"]["metrics"]["5"]["recall"]

    improvement = (reranked - baseline) / baseline

    lines.extend(
        [
            "",
            (
                f"Reranking achieved {percent(improvement)} relative "
                "Recall@5 improvement over semantic retrieval."
            ),
            "",
            "![Text retrieval recall](figures/01_text_retrieval_recall.png)",
            "",
            "![Ranking quality](figures/02_text_ranking_quality.png)",
            "",
            "![Retrieval latency](figures/03_text_retrieval_latency.png)",
            "",
            "## 4. Visual Retrieval",
            "",
            "| Strategy | Recall@1 | Recall@3 | Recall@5 | Promoted Recall@1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for strategy, item in visual.items():
        metrics = item["metrics"]
        recalls = [percent(metrics[str(k)]["recall"]) for k in (1, 3, 5)]

        promoted = production[strategy]["metrics"]["1"]["recall"]

        lines.append(
            f"| {strategy} | " + " | ".join(recalls) + f" | {percent(promoted)} |"
        )

    lines.extend(
        [
            "",
            (
                "Exact-reference promotion was evaluated on explicitly "
                "labelled figure and table questions."
            ),
            "",
            "![Visual recall](figures/04_visual_retrieval_recall.png)",
            "",
            "![Reference promotion](figures/05_visual_reference_promotion.png)",
            "",
            "## 5. Answer Correctness",
            "",
            "| Pipeline | Assistant-reviewed correctness |",
            "|---|---:|",
            f"| Text | {percent(answer['manual_correctness_accuracy'])} |",
            f"| Multimodal | {percent(multimodal['scientific_correctness_accuracy'])} |",
            f"| Agentic | {percent(agent['scientific_correctness_accuracy'])} |",
            f"| Comparison | {percent(comparison['scientific_correctness_accuracy_attempted'])} |",
            "",
            (
                "Scientific reviews are assistant-assisted source reviews, "
                "not independent expert annotations."
            ),
            "",
            "![Answer correctness](figures/06_answer_correctness.png)",
            "",
            "## 6. Citation Evaluation",
            "",
            "| Metric | Result |",
            "|---|---:|",
            f"| Citation ID validity | {percent(citation['mean_citation_validity'])} |",
            f"| Reference-match precision | {percent(citation['mean_reference_match_precision'])} |",
            f"| Reference evidence recall | {percent(citation['mean_evidence_recall'])} |",
            f"| Reviewed source support | {percent(citation['manual_source_support_rate'])} |",
            "",
            "Citation validity does not establish claim-level entailment.",
            "",
            "![Citation evaluation](figures/07_citation_quality.png)",
            "",
            "## 7. Abstention and Hallucination",
            "",
            "| Metric | Result |",
            "|---|---:|",
            f"| Strict abstention | {percent(abstention['abstention_accuracy_attempted'])} |",
            f"| Safe rejection | {percent(abstention['safe_rejection_rate_attempted'])} |",
            f"| False answers | {percent(abstention['false_answer_rate_completed'])} |",
            f"| False abstention | {percent(abstention['false_abstention_rate'])} |",
            "",
            "![Abstention outcomes](figures/08_abstention_safety.png)",
            "",
            "## 8. Latency and Token Consumption",
            "",
            "| Pipeline | Requests | Mean latency | Median | P95 | Reported tokens |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    total_requests = 0
    total_tokens = 0
    available_samples = 0

    for name, item in performance["pipelines"].items():
        latency = item["wall_latency"]
        usage = item["token_usage"]
        count = item["completed_requests"]

        total_requests += count
        total_tokens += usage["total_tokens"]
        available_samples += usage["available_samples"]

        tokens = (
            f"{usage['total_tokens']:,}"
            if usage["available_samples"]
            else "Unavailable"
        )

        lines.append(
            f"| {name} | {count}"
            f" | {latency['mean_ms'] / 1000:.3f} s"
            f" | {latency['median_ms'] / 1000:.3f} s"
            f" | {latency['p95_ms'] / 1000:.3f} s"
            f" | {tokens} |"
        )

    searches = sum(
        item["measured_searches"]
        for item in performance["retrieval_benchmarks"].values()
    )

    lines.extend(
        [
            "",
            f"- Completed generation-pipeline requests: {total_requests}",
            f"- Measured retrieval searches: {searches}",
            f"- Requests with reported token usage: {available_samples}",
            f"- Total reported tokens: {total_tokens:,}",
            "",
            "![Pipeline latency](figures/09_pipeline_latency.png)",
            "",
            "![Token consumption](figures/10_token_consumption.png)",
            "",
            "## 9. Limitations",
            "",
        ]
    )

    for limitation in performance["limitations"]:
        lines.append(f"- {limitation}")

    lines.extend(
        [
            "- Only two research papers are represented.",
            "- Reference annotations are not exhaustive.",
            "- Visual retrieval uses caption and metadata representations.",
            "- Explicit visual labels simplify reference recovery.",
            "- Automated citation checks do not prove scientific entailment.",
            "- Agentic retries were tested offline with controlled responses.",
            "- Multi-paper comparison remains a major quality bottleneck.",
            "- Strict abstention requires further improvement.",
            "",
            "## 10. Reproducibility",
            "",
            "Run from the backend directory with the project environment active:",
            "",
            "    python ../scripts/generate_evaluation_report.py",
            "    python ../scripts/generate_evaluation_summary.py",
            "",
            "These commands reuse saved benchmark results.",
            "No additional LLM or retrieval requests are performed.",
            "",
            "## 11. Raw Benchmark Artifacts",
            "",
        ]
    )

    for path in sorted(RESULTS.glob("*_benchmark_v1.json")):
        lines.append(f"- [{path.name}](../results/{path.name})")

    REPORTS.mkdir(parents=True, exist_ok=True)

    output = REPORTS / "evaluation_report_v1.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Generated: {output}")
    print(f"Dataset questions: {len(cases)}")
    print(f"Measured retrieval searches: {searches}")
    print(f"Completed requests: {total_requests}")
    print(f"Reported tokens: {total_tokens:,}")
    print("Additional LLM calls: 0")
    print("Additional retrieval calls: 0")


if __name__ == "__main__":
    main()
