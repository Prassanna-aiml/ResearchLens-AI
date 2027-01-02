import { useMutation } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import {
  Empty,
  Failure,
  PageHeading,
  Pending,
} from "../../components/shared/States";
import type { ResearchInput } from "../../lib/api/contracts";
import { compare } from "../../lib/api/research";
import { useWorkspace } from "../../stores/workspace";
import AnswerMarkdown, {
  CitationButtons,
  HistoricalSourcesNotice,
} from "../citations/AnswerMarkdown";
import PaperPicker from "../library/PaperPicker";

const dimensions = [
  "architecture",
  "methodology",
  "contributions",
  "experimental_results",
  "computational_complexity",
  "memory_efficiency",
  "limitations",
  "research_gaps",
];
const readable = (value: string) => value.replaceAll("_", " ");

export default function Compare() {
  const selected = useWorkspace((state) => state.selected);
  const exchange = useWorkspace((state) =>
    state.exchanges.find((item) => item.id === state.activeExchange),
  );
  const save = useWorkspace((state) => state.saveExchange);
  const [query, setQuery] = useState("");
  const [criteria, setCriteria] = useState([
    "methodology",
    "experimental_results",
    "limitations",
  ]);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const mutation = useMutation({
    mutationFn: (input: ResearchInput & { dimensions: string[] }) => {
      const next = new AbortController();
      controller.current = next;
      return compare(input, next.signal);
    },
    onSuccess: (answer, input) =>
      save({
        id: answer.exchange_id ?? crypto.randomUUID(),
        input,
        mode: "comparison",
        answer,
      }),
  });
  const data = exchange?.mode === "comparison" ? exchange.answer : undefined;
  const canCompare =
    selected.length >= 2 &&
    selected.length <= 5 &&
    Boolean(query.trim()) &&
    criteria.length > 0;
  return (
    <>
      <PageHeading eyebrow="Cross-paper synthesis" title="Compare papers">
        Choose two to five papers and the criteria you want to examine.
      </PageHeading>
      <form
        className="surface composer"
        onSubmit={(event) => {
          event.preventDefault();
          if (canCompare && !mutation.isPending)
            mutation.mutate({
              query: query.trim(),
              document_ids: selected,
              dimensions: dimensions.filter((dimension) =>
                criteria.includes(dimension),
              ),
            });
        }}
      >
        <PaperPicker maximum={5} />
        <label>
          Comparison question
          <textarea
            value={query}
            rows={3}
            maxLength={2000}
            required
            onChange={(event) => setQuery(event.target.value)}
          />
        </label>
        <fieldset className="paper-picker">
          <legend>Comparison criteria</legend>
          <div className="criteria">
            {dimensions.map((dimension) => (
              <label className="choice" key={dimension}>
                <input
                  type="checkbox"
                  checked={criteria.includes(dimension)}
                  onChange={() =>
                    setCriteria((items) =>
                      items.includes(dimension)
                        ? items.filter((item) => item !== dimension)
                        : [...items, dimension],
                    )
                  }
                />
                {readable(dimension)}
              </label>
            ))}
          </div>
        </fieldset>
        <div className="actions">
          <button
            className="primary"
            disabled={!canCompare || mutation.isPending}
          >
            Run comparison
          </button>
          {mutation.isPending && (
            <button
              type="button"
              onClick={() => {
                controller.current?.abort();
                mutation.reset();
              }}
            >
              Cancel request
            </button>
          )}
        </div>
      </form>
      {mutation.isPending && (
        <Pending>Waiting for the comparison results…</Pending>
      )}
      {mutation.isError && mutation.error.name !== "AbortError" && (
        <Failure
          error={mutation.error}
          retry={() => mutation.mutate(mutation.variables!)}
        />
      )}
      {!data && !mutation.isPending && <Empty title="No comparison yet" />}
      {data && (
        <>
          <section className="surface">
            <p className="eyebrow">{readable(data.status)}</p>
            <h2>{data.question}</h2>
            <HistoricalSourcesNotice
              documentIds={exchange?.input.document_ids ?? []}
            />
            <AnswerMarkdown text={data.summary} sources={data.sources} />
            {data.limitations.length > 0 && (
              <>
                <h3>Limitations</h3>
                <ul>
                  {data.limitations.map((item, index) => (
                    <li key={index}>{item}</li>
                  ))}
                </ul>
              </>
            )}
          </section>
          {data.comparisons.map((criterion) => (
            <section className="surface" key={criterion.dimension}>
              <p className="eyebrow">{readable(criterion.comparability)}</p>
              <h2 className="capitalize">{readable(criterion.dimension)}</h2>
              <AnswerMarkdown
                text={criterion.synthesis}
                sources={data.sources}
              />
              <CitationButtons
                sources={data.sources.filter((source) =>
                  criterion.source_ids.includes(source.source_id),
                )}
              />
              <dl className="findings">
                {criterion.findings.map((finding) => (
                  <div key={finding.document_id}>
                    <dt>
                      {data.papers.find(
                        (paper) => paper.document_id === finding.document_id,
                      )?.filename ?? finding.document_id}
                    </dt>
                    <dd>
                      <p className="muted">{readable(finding.status)}</p>
                      <AnswerMarkdown
                        text={finding.finding}
                        sources={data.sources}
                      />
                      <CitationButtons
                        sources={data.sources.filter((source) =>
                          finding.source_ids.includes(source.source_id),
                        )}
                      />
                    </dd>
                  </div>
                ))}
              </dl>
              {criterion.limitations.map((item, index) => (
                <p className="muted" key={index}>
                  {item}
                </p>
              ))}
            </section>
          ))}
          <section className="surface">
            <h2>Evidence by paper</h2>
            {data.evidence.map((row) => (
              <p key={row.document_id}>
                {data.papers.find(
                  (paper) => paper.document_id === row.document_id,
                )?.filename ?? row.document_id}{" "}
                · {row.retrieved_chunks} retrieved · {row.context_chunks} in
                context · {row.cited_chunks} cited
              </p>
            ))}
            <CitationButtons sources={data.sources} />
          </section>
        </>
      )}
    </>
  );
}
