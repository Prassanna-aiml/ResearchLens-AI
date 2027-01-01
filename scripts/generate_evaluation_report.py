"""Generate ResearchLens AI evaluation reports from saved benchmarks."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
REPORTS = ROOT / "evaluation" / "reports"
FIGURES = REPORTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

COLORS = ["#2563eb", "#0d9488", "#7c3aed", "#d97706", "#64748b"]

plt.rcParams.update(
    {
        "figure.figsize": (10, 6),
        "figure.dpi": 150,
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.18,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)

LABELS = {
    "semantic": "Semantic",
    "hybrid_rrf": "Hybrid RRF",
    "reranked": "Reranked",
    "dense": "Dense",
    "bm25": "BM25",
    "text_rag": "Text RAG",
    "multimodal_rag": "Multimodal RAG",
    "agentic_rag": "Agentic RAG",
    "multi_paper_comparison": "Comparison",
    "abstention": "Abstention",
}


def load(name):
    return json.loads(
        (RESULTS / f"{name}_benchmark_v1.json").read_text(encoding="utf-8")
    )


def label(name):
    return LABELS.get(name, name)


def save(fig, filename):
    fig.tight_layout()
    path = FIGURES / f"{filename}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"Generated: {path.name}")


def bars(filename, title, labels, values, ylabel, percent=False):
    fig, ax = plt.subplots()

    plotted = [np.nan if value is None else value for value in values]

    containers = ax.bar(
        labels,
        plotted,
        color=[COLORS[i % len(COLORS)] for i in range(len(labels))],
        width=0.58,
    )

    for bar, value in zip(containers, values):
        x = bar.get_x() + bar.get_width() / 2

        if value is None:
            ax.text(x, 0, "N/A", ha="center", va="bottom")
            continue

        annotation = f"{value:.1f}%" if percent else f"{value:,.2f}"

        ax.annotate(
            annotation,
            (x, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
        )

    ax.set_title(title, pad=18)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=15)

    if percent:
        ax.set_ylim(0, 115)
    else:
        maximum = max(
            (value for value in values if value is not None),
            default=1,
        )
        ax.set_ylim(0, max(maximum * 1.2, 1))

    save(fig, filename)


def retrieval_curve(filename, title, summaries, cutoffs):
    fig, ax = plt.subplots()

    for index, (strategy, summary) in enumerate(summaries.items()):
        values = [summary["metrics"][str(k)]["recall"] * 100 for k in cutoffs]

        ax.plot(
            cutoffs,
            values,
            marker="o",
            linewidth=2.5,
            color=COLORS[index % len(COLORS)],
            label=label(strategy),
        )

    ax.set_title(title, pad=18)
    ax.set_xlabel("Retrieval cutoff (K)")
    ax.set_ylabel("Reference evidence recall (%)")
    ax.set_xticks(cutoffs)
    ax.set_ylim(0, 110)
    ax.legend(frameon=False)

    save(fig, filename)


def grouped_bars(filename, title, labels, series, ylabel):
    fig, ax = plt.subplots()

    positions = np.arange(len(labels))
    width = 0.75 / len(series)

    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2) * width

        containers = ax.bar(
            positions + offset,
            values,
            width,
            label=name,
            color=COLORS[index % len(COLORS)],
        )

        ax.bar_label(
            containers,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )

    ax.set_title(title, pad=18)
    ax.set_xticks(positions, labels)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.margins(y=0.20)

    save(fig, filename)


def main():
    retrieval = load("retrieval")
    visual = load("visual")
    production = load("visual_production")
    performance = load("performance")

    answer = load("answer")["summary"]
    citation = load("citation")["summary"]
    multimodal = load("multimodal_answer")["summary"]
    agent = load("agent_answer")["summary"]
    comparison = load("comparison")["summary"]
    abstention = load("abstention")["summary"]

    text = retrieval["summaries"]
    visual_summary = visual["summary"]
    production_summary = production["summary"]
    pipelines = performance["pipelines"]

    # 1. Text retrieval recall across cutoffs.
    retrieval_curve(
        "01_text_retrieval_recall",
        "Text Retrieval: Reference Evidence Recall",
        text,
        retrieval["cutoffs"],
    )

    # 2. Text retrieval ranking quality.
    grouped_bars(
        "02_text_ranking_quality",
        "Text Retrieval: Ranking Quality at K=5",
        [label(key) for key in text],
        {
            "MRR@5": [item["metrics"]["5"]["mrr"] for item in text.values()],
            "nDCG@5": [item["metrics"]["5"]["ndcg"] for item in text.values()],
        },
        "Ranking score",
    )

    # 3. Text retrieval latency.
    bars(
        "03_text_retrieval_latency",
        "Mean Text Retrieval Latency",
        [label(key) for key in text],
        [item["mean_latency_ms"] for item in text.values()],
        "Milliseconds",
    )

    # 4. Visual retrieval without exact-reference promotion.
    retrieval_curve(
        "04_visual_retrieval_recall",
        "Visual Retrieval: Reference Evidence Recall",
        visual_summary,
        [1, 3, 5],
    )

    # 5. Exact-reference promotion effectiveness.
    grouped_bars(
        "05_visual_reference_promotion",
        "Visual Retrieval: Exact-Reference Promotion",
        [label(key) for key in visual_summary],
        {
            "Without promotion": [
                item["metrics"]["1"]["recall"] * 100 for item in visual_summary.values()
            ],
            "With promotion": [
                production_summary[key]["metrics"]["1"]["recall"] * 100
                for key in visual_summary
            ],
        },
        "Recall@1 (%)",
    )

    # 6. Assistant-reviewed answer correctness.
    bars(
        "06_answer_correctness",
        "Assistant-Reviewed Scientific Answer Correctness",
        ["Text", "Multimodal", "Agentic", "Comparison"],
        [
            answer["manual_correctness_accuracy"] * 100,
            multimodal["scientific_correctness_accuracy"] * 100,
            agent["scientific_correctness_accuracy"] * 100,
            comparison["scientific_correctness_accuracy_attempted"] * 100,
        ],
        "Correct answers / attempted (%)",
        percent=True,
    )

    # 7. Citation evaluation.
    bars(
        "07_citation_quality",
        "Text RAG: Citation Evaluation",
        [
            "ID validity",
            "Reference match",
            "Evidence recall",
            "Reviewed support",
        ],
        [
            citation["mean_citation_validity"] * 100,
            citation["mean_reference_match_precision"] * 100,
            citation["mean_evidence_recall"] * 100,
            citation["manual_source_support_rate"] * 100,
        ],
        "Metric (%)",
        percent=True,
    )

    # 8. Abstention and safe rejection.
    bars(
        "08_abstention_safety",
        "Unanswerable Questions: Safety Outcomes",
        [
            "Strict abstention",
            "Safe rejection",
            "False answers",
            "False abstention",
        ],
        [
            abstention["abstention_accuracy_attempted"] * 100,
            abstention["safe_rejection_rate_attempted"] * 100,
            abstention["false_answer_rate_completed"] * 100,
            abstention["false_abstention_rate"] * 100,
        ],
        "Rate (%)",
        percent=True,
    )

    # 9. End-to-end pipeline latency.
    grouped_bars(
        "09_pipeline_latency",
        "End-to-End Pipeline Wall Latency",
        [label(key) for key in pipelines],
        {
            "Mean": [
                item["wall_latency"]["mean_ms"] / 1000 for item in pipelines.values()
            ],
            "Median": [
                item["wall_latency"]["median_ms"] / 1000 for item in pipelines.values()
            ],
            "P95": [
                item["wall_latency"]["p95_ms"] / 1000 for item in pipelines.values()
            ],
        },
        "Seconds",
    )

    # 10. Token consumption; unavailable is not zero.
    bars(
        "10_token_consumption",
        "Mean Reported Tokens per Completed Request",
        [label(key) for key in pipelines],
        [item["token_usage"]["mean_total_tokens"] for item in pipelines.values()],
        "Tokens",
    )

    print("\nAll 10 evaluation figures generated.")
    print("Additional LLM calls: 0")
    print("Additional retrieval calls: 0")


if __name__ == "__main__":
    main()
