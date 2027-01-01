import { useMutation } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import {
  Empty,
  Failure,
  PageHeading,
  Pending,
} from "../../components/shared/States";
import type { ResearchInput, ResearchMode } from "../../lib/api/contracts";
import { ask } from "../../lib/api/research";
import { useWorkspace } from "../../stores/workspace";
import AgentReport from "../agent-trace/AgentReport";
import AnswerMarkdown, { CitationButtons } from "../citations/AnswerMarkdown";
import PaperPicker from "../library/PaperPicker";

export default function Research() {
  const selected = useWorkspace((state) => state.selected);
  const exchange = useWorkspace((state) =>
    state.exchanges.find((item) => item.id === state.activeExchange),
  );
  const save = useWorkspace((state) => state.saveExchange);
  const open = useWorkspace((state) => state.openExchange);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<ResearchMode>("text");
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const mutation = useMutation({
    mutationFn: async ({
      input,
      mode,
    }: {
      input: ResearchInput;
      mode: ResearchMode;
    }) => {
      const next = new AbortController();
      controller.current = next;
      return ask(mode, input, next.signal);
    },
    onSuccess: (answer, { input, mode }) =>
      save({ id: crypto.randomUUID(), answer, input, mode }),
  });
  const answer = exchange?.answer;
  const canAsk =
    Boolean(question.trim()) && selected.length > 0 && selected.length <= 100;
  return (
    <>
      <PageHeading eyebrow="Evidence-grounded answers" title="Research">
        Ask a question across your selected papers.
      </PageHeading>
      <form
        className="surface composer"
        onSubmit={(event) => {
          event.preventDefault();
          if (canAsk && !mutation.isPending)
            mutation.mutate({
              mode,
              input: { query: question.trim(), document_ids: selected },
            });
        }}
      >
        <PaperPicker />
        <label>
          Research question
          <textarea
            rows={3}
            maxLength={2000}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="What evidence supports the authors’ main conclusion?"
            required
          />
        </label>
        <div className="toolbar">
          <label>
            Research mode
            <select
              value={mode}
              onChange={(event) => setMode(event.target.value as ResearchMode)}
            >
              <option value="text">Grounded text</option>
              <option value="multimodal">Text and visuals</option>
              <option value="agent">Agent research</option>
            </select>
          </label>
          <button className="primary" disabled={!canAsk || mutation.isPending}>
            Ask question
          </button>
          <button
            type="button"
            disabled={!selected.length || mutation.isPending}
            onClick={() =>
              setQuestion(
                "Summarize the selected papers, including their methods, main findings, and limitations.",
              )
            }
          >
            Draft summary question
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
          {exchange && (
            <button
              type="button"
              disabled={mutation.isPending}
              onClick={() => {
                open(null);
                setQuestion("");
                mutation.reset();
              }}
            >
              New question
            </button>
          )}
        </div>
      </form>
      {mutation.isPending && (
        <Pending>Waiting for the research API to return an answer…</Pending>
      )}
      {mutation.isError && mutation.error.name !== "AbortError" && (
        <Failure
          error={mutation.error}
          retry={() => mutation.mutate(mutation.variables!)}
        />
      )}
      {!answer && !mutation.isPending && (
        <Empty title="No answer yet">
          Select your sources and ask a research question.
        </Empty>
      )}
      {answer && (
        <section className="surface answer">
          <p className="eyebrow">
            {answer.status.replaceAll("_", " ")} ·{" "}
            {Math.round(answer.total_time_ms)} ms
          </p>
          <h2>{answer.question}</h2>
          <AnswerMarkdown text={answer.answer} sources={answer.sources} />
          {answer.sources.length > 0 && (
            <>
              <h3>Evidence sources</h3>
              <CitationButtons sources={answer.sources} />
            </>
          )}
        </section>
      )}
      {answer && "trace" in answer && <AgentReport report={answer} />}
    </>
  );
}
