import data from "virtual:researchlens-evaluation";
import type { RetrievalRow } from "virtual:researchlens-evaluation";
import { PageHeading } from "../../components/shared/States";

const percent = (value: number) =>
  new Intl.NumberFormat("en", {
    style: "percent",
    maximumFractionDigits: 2,
  }).format(value);
const ms = (value: number) =>
  `${value.toLocaleString("en", { maximumFractionDigits: 1 })} ms`;
const name = (value: string) =>
  ({
    semantic: "Dense semantic",
    hybrid_rrf: "Hybrid RRF",
    reranked: "Reranked hybrid",
    bm25: "Sparse BM25",
  })[value] ?? value.replaceAll("_", " ");
const groups = [
  [
    "answer",
    "Text answers",
    "evaluated_questions",
    "questions",
    [
      ["manual_correctness_accuracy", "Assistant-reviewed correctness"],
      ["mean_token_f1", "Token F1"],
      ["mean_required_claim_coverage", "Required claim coverage"],
    ],
  ],
  [
    "citation",
    "Citation quality",
    "total_unique_citations",
    "citations across six questions",
    [
      ["mean_citation_validity", "Citation ID validity"],
      ["mean_reference_match_precision", "Reference-match precision"],
      ["mean_evidence_recall", "Reference evidence recall"],
      ["manual_source_support_rate", "Reviewed source support"],
    ],
  ],
  [
    "abstention",
    "Abstention",
    "attempted_cases",
    "unanswerable questions and six answerable controls",
    [
      ["abstention_accuracy_attempted", "Strict abstention"],
      ["safe_rejection_rate_attempted", "Safe rejection"],
      ["false_answer_rate_completed", "False answers"],
      ["false_abstention_rate", "False abstention on controls"],
    ],
  ],
  [
    "multimodal",
    "Multimodal answers",
    "planned_questions",
    "questions",
    [
      ["scientific_correctness_accuracy", "Assistant-reviewed correctness"],
      ["structural_pass_rate", "Structural passes"],
      ["mean_visual_evidence_recall_completed", "Visual evidence recall"],
      [
        "mean_visual_reference_precision_completed",
        "Visual reference precision",
      ],
    ],
  ],
  [
    "routing",
    "Agent routing",
    "evaluated_questions",
    "routing decisions (no LLM calls)",
    [["routing_accuracy", "Routing accuracy"]],
  ],
  [
    "agent",
    "Agent answers",
    "attempted",
    "questions",
    [
      ["scientific_correctness_accuracy", "Assistant-reviewed correctness"],
      ["evidence_recall", "Evidence recall"],
      ["citation_validity", "Citation validity"],
      ["trace_validity", "Trace validity"],
    ],
  ],
  [
    "comparison",
    "Paper comparisons",
    "attempted_cases",
    "attempts (five completed, one failed)",
    [
      [
        "scientific_correctness_accuracy_attempted",
        "Assistant-reviewed correctness per attempt",
      ],
      ["structural_pass_rate", "Structural passes"],
      ["mean_evidence_recall", "Evidence recall"],
      ["citation_ownership_accuracy", "Citation ownership accuracy"],
    ],
  ],
] as const;

function Retrieval({ title, rows }: { title: string; rows: RetrievalRow[] }) {
  const cutoffs = Object.keys(rows[0].cutoffs);
  const rankingK = cutoffs.includes("5") ? "5" : cutoffs.at(-1)!;
  return (
    <section className="surface benchmark-table">
      <h2>{title}</h2>
      <div
        className="table-scroll"
        role="region"
        tabIndex={0}
        aria-label={title}
      >
        <table>
          <thead>
            <tr>
              <th scope="col">Strategy</th>
              <th scope="col">Queries</th>
              {cutoffs.map((k) => (
                <th key={k} scope="col">
                  Recall@{k}
                </th>
              ))}
              <th scope="col">MRR@{rankingK}</th>
              <th scope="col">nDCG@{rankingK}</th>
              <th scope="col">Mean latency</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.strategy}>
                <th scope="row">{name(row.strategy)}</th>
                <td>{row.n}</td>
                {cutoffs.map((k) => (
                  <td key={k}>{percent(row.cutoffs[k].recall)}</td>
                ))}
                <td>{row.cutoffs[rankingK].mrr.toFixed(4)}</td>
                <td>{row.cutoffs[rankingK].ndcg.toFixed(4)}</td>
                <td>{ms(row.latency)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function Evaluation() {
  return (
    <>
      <PageHeading eyebrow="Measured development results" title="Evaluation">
        Recorded benchmarks from dataset v{data.version} · {data.cases}{" "}
        questions · {data.papers} papers
      </PageHeading>
      <section className="surface recall-chart" aria-labelledby="recall-title">
        <h2 id="recall-title">Text evidence recall</h2>
        <p className="muted">
          Recall@5 by recorded retrieval configuration · {data.text[0].n}{" "}
          questions per strategy
        </p>
        <div className="recall-axis" aria-hidden="true">
          <span>0%</span>
          <span>25%</span>
          <span>50%</span>
          <span>75%</span>
          <span>100%</span>
        </div>
        <ul className="plain-list recall-series">
          {data.text.map((row) => (
            <li className="metric-bar" key={row.strategy}>
              <span>{name(row.strategy)}</span>
              <meter
                aria-label={`${name(row.strategy)} Recall at 5`}
                min={0}
                max={1}
                value={row.cutoffs["5"].recall}
              />
              <strong>{percent(row.cutoffs["5"].recall)}</strong>
            </li>
          ))}
        </ul>
      </section>
      <Retrieval title="Text ranking and retrieval" rows={data.text} />
      <Retrieval title="Visual retrieval" rows={data.visuals} />
      <Retrieval
        title="Visual retrieval with exact-reference promotion"
        rows={data.promoted}
      />
      <div className="benchmark-grid">
        {groups.map(([key, title, sample, unit, metrics]) => (
          <section className="benchmark-summary" key={key}>
            <h2>{title}</h2>
            <p className="muted">
              {data.metrics[key][sample]} {unit}
            </p>
            <dl className="score-list">
              {metrics.map(([field, label]) => (
                <div key={field}>
                  <dt>{label}</dt>
                  <dd>{percent(data.metrics[key][field])}</dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
      <section className="surface benchmark-table">
        <h2>Pipeline latency and token usage</h2>
        <p className="muted">
          {data.tokenTotals.total_tokens.toLocaleString()} reported tokens
          across {data.tokenTotals.available_samples} requests. Token usage
          unavailable for {data.tokenTotals.missing_samples} requests.
        </p>
        <div
          className="table-scroll"
          role="region"
          tabIndex={0}
          aria-label="Pipeline latency and token usage"
        >
          <table>
            <thead>
              <tr>
                {[
                  "Pipeline",
                  "Completed",
                  "Mean",
                  "Median",
                  "P95",
                  "Reported tokens",
                ].map((key) => (
                  <th key={key} scope="col">
                    {key}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.pipelines.map((row) => (
                <tr key={row.name}>
                  <th scope="row">{name(row.name)}</th>
                  <td>{row.n}</td>
                  <td>{ms(row.mean_ms)}</td>
                  <td>{ms(row.median_ms)}</td>
                  <td>{ms(row.p95_ms)}</td>
                  <td>{row.tokens?.toLocaleString() ?? "Unavailable"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section className="surface">
        <h2>Definitions and reproducibility</h2>
        <p>
          Recall@K measures the proportion of annotated evidence found in the
          first K results. MRR emphasizes the rank of the first relevant result.
          nDCG discounts relevance at lower ranks. Strict abstention counts
          explicit abstentions. Safe rejection also counts invalid-citation
          responses that withhold the answer.
        </p>
        <p>
          Development samples are small. Scientific correctness used
          assistant-assisted source review. Citation validity measures reference
          integrity. Exact visual labels simplify reference promotion. Failed
          requests are excluded from latency percentiles. Agent retries were
          evaluated offline. These measurements carry no production SLA.
        </p>
        <p>
          Text retrieval was recorded on {data.retrievalDate.slice(0, 10)}. From{" "}
          <code>backend/</code>, regenerate the offline report with{" "}
          <code>
            researchai/bin/python ../scripts/generate_evaluation_report.py
          </code>
          . The dashboard reads aggregate values from the committed v1 artifacts
          at build time.
        </p>
      </section>
    </>
  );
}
