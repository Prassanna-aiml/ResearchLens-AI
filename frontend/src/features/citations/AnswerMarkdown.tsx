import type { Root, Nodes } from "mdast";
import Markdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import type { Source } from "../../lib/api/contracts";
import { sourceDocumentId, useWorkspace } from "../../stores/workspace";

export function HistoricalSourcesNotice({
  documentIds,
}: {
  documentIds: string[];
}) {
  const library = useWorkspace((state) => state.library);
  return documentIds.some(
    (id) => !library.some((paper) => paper.document_id === id),
  ) ? (
    <p className="notice">
      Some original papers are unavailable. This is a saved answer.
    </p>
  ) : null;
}

export function CitationButtons({ sources }: { sources: Source[] }) {
  const inspect = useWorkspace((state) => state.inspect);
  const evidence = useWorkspace((state) => state.evidence);
  const library = useWorkspace((state) => state.library);
  return (
    <div className="actions citation-list">
      {sources.map((source) => (
        <button
          className="citation"
          key={source.source_id}
          aria-controls="evidence-inspector"
          aria-current={evidence === source ? "true" : undefined}
          onClick={() => inspect(source)}
        >
          Source {source.source_id}
          {!library.some(
            (paper) => paper.document_id === sourceDocumentId(source),
          ) && " · unavailable"}
        </button>
      ))}
    </div>
  );
}

export default function AnswerMarkdown({
  text,
  sources,
}: {
  text: string;
  sources: Source[];
}) {
  const inspect = useWorkspace((state) => state.inspect);
  const evidence = useWorkspace((state) => state.evidence);
  const byId = new Map(
    sources.map((source) => [String(source.source_id), source]),
  );
  function citations() {
    return (root: Root) => {
      function visit(node: Nodes) {
        if (
          node.type === "link" ||
          node.type === "linkReference" ||
          !("children" in node)
        )
          return;
        const children = node.children as Nodes[];
        const replace = children.flatMap<Nodes>((child) => {
          if (child.type !== "text") {
            visit(child);
            return [child];
          }
          return child.value
            .split(/(\[[1-9][0-9]*\])/g)
            .filter(Boolean)
            .map((value): Nodes => {
              const id = value.slice(1, -1);
              return value.startsWith("[") && byId.has(id)
                ? {
                    type: "link",
                    url: "#research-source-" + id,
                    children: [{ type: "text", value }],
                  }
                : { type: "text", value };
            });
        });
        children.splice(0, children.length, ...replace);
      }
      visit(root);
    };
  }
  return (
    <div className="markdown">
      <Markdown
        skipHtml
        remarkPlugins={[remarkGfm, remarkMath, citations]}
        rehypePlugins={[rehypeKatex]}
        urlTransform={defaultUrlTransform}
        components={{
          img: ({ alt }) => <span>{alt}</span>,
          a: ({ href, children }) => {
            const source =
              href?.startsWith("#research-source-") &&
              byId.get(href.slice("#research-source-".length));
            return source ? (
              <button
                className="citation citation-inline"
                aria-label={`Inspect source ${source.source_id}`}
                aria-controls="evidence-inspector"
                aria-current={evidence === source ? "true" : undefined}
                onClick={() => inspect(source)}
              >
                {children}
              </button>
            ) : (
              <a href={href} target="_blank" rel="noopener noreferrer">
                {children}
              </a>
            );
          },
        }}
      >
        {text}
      </Markdown>
    </div>
  );
}
