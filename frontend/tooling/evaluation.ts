import { readFileSync } from "node:fs";
import type { Plugin } from "vite";

const moduleId = "virtual:researchlens-evaluation";

export default function evaluation(): Plugin {
  return {
    name: "researchlens-evaluation",
    resolveId(id) {
      if (id === moduleId) return "\0" + moduleId;
    },
    load(id) {
      if (id !== "\0" + moduleId) return;
      const read = (relative: string) => {
        const file = new URL("../../evaluation/" + relative, import.meta.url);
        this.addWatchFile(file.pathname);
        return JSON.parse(readFileSync(file, "utf8"));
      };
      const report = (name: string) =>
        read(`results/${name}_benchmark_v1.json`);
      const pick = (source: Record<string, unknown>, keys: string[]) =>
        Object.fromEntries(
          keys.map((key) => {
            const value = source[key];
            if (typeof value !== "number" || !Number.isFinite(value))
              throw new Error(`Invalid evaluation metric: ${key}`);
            return [key, value];
          }),
        );
      const retrieval = (
        summary: Record<
          string,
          {
            evaluated_queries?: number;
            evaluated_questions?: number;
            mean_latency_ms: number;
            metrics: Record<string, Record<string, number>>;
          }
        >,
        strategies: string[],
      ) =>
        strategies.map((strategy) => {
          const row = summary[strategy];
          return {
            strategy,
            n: row.evaluated_queries ?? row.evaluated_questions,
            latency: row.mean_latency_ms,
            cutoffs: Object.fromEntries(
              Object.entries(row.metrics).map(([k, metrics]) => [
                k,
                pick(metrics, ["recall", "mrr", "ndcg"]),
              ]),
            ),
          };
        });
      const dataset = read("datasets/research_benchmark_v1.json");
      const text = report("retrieval");
      const performance = report("performance");
      const snapshot = {
        version: dataset.dataset_version,
        papers: dataset.papers.length,
        cases: dataset.cases.length,
        retrievalDate: text.generated_at,
        text: retrieval(text.summaries, ["semantic", "hybrid_rrf", "reranked"]),
        visuals: retrieval(report("visual").summary, [
          "dense",
          "bm25",
          "hybrid_rrf",
        ]),
        promoted: retrieval(report("visual_production").summary, [
          "dense",
          "bm25",
          "hybrid_rrf",
        ]),
        metrics: {
          answer: pick(report("answer").summary, [
            "evaluated_questions",
            "manual_correctness_accuracy",
            "mean_token_f1",
            "mean_required_claim_coverage",
          ]),
          citation: pick(report("citation").summary, [
            "evaluated_questions",
            "total_unique_citations",
            "mean_citation_validity",
            "mean_reference_match_precision",
            "mean_evidence_recall",
            "manual_source_support_rate",
          ]),
          abstention: pick(report("abstention").summary, [
            "attempted_cases",
            "answerable_control_cases",
            "abstention_accuracy_attempted",
            "safe_rejection_rate_attempted",
            "false_answer_rate_completed",
            "false_abstention_rate",
          ]),
          multimodal: pick(report("multimodal_answer").summary, [
            "planned_questions",
            "scientific_correctness_accuracy",
            "structural_pass_rate",
            "mean_visual_evidence_recall_completed",
            "mean_visual_reference_precision_completed",
          ]),
          routing: pick(report("agent_routing"), [
            "evaluated_questions",
            "routing_accuracy",
          ]),
          agent: pick(report("agent_answer").summary, [
            "attempted",
            "scientific_correctness_accuracy",
            "evidence_recall",
            "citation_validity",
            "trace_validity",
          ]),
          comparison: pick(report("comparison").summary, [
            "attempted_cases",
            "completed_cases",
            "failed_cases",
            "scientific_correctness_accuracy_attempted",
            "structural_pass_rate",
            "mean_evidence_recall",
            "citation_ownership_accuracy",
          ]),
        },
        pipelines: [
          "text_rag",
          "multimodal_rag",
          "agentic_rag",
          "multi_paper_comparison",
          "abstention",
        ].map((name) => {
          const row = performance.pipelines[name];
          return {
            name,
            n: row.completed_requests,
            ...pick(row.wall_latency, ["mean_ms", "median_ms", "p95_ms"]),
            tokens:
              typeof row.token_usage?.total_tokens === "number"
                ? row.token_usage.total_tokens
                : null,
          };
        }),
        tokenTotals: pick(performance.summary.token_usage, [
          "available_samples",
          "missing_samples",
          "total_tokens",
        ]),
      };
      return "export default " + JSON.stringify(snapshot);
    },
  };
}
