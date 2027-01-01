import { useQuery } from "@tanstack/react-query";
import { ArrowUpRight, BookOpen, FlaskConical, Layers3 } from "lucide-react";
import { Link } from "react-router-dom";
import { Failure, PageHeading, Pending } from "../../components/shared/States";
import { getHealth } from "../../lib/api/research";
import { paperTitle, useWorkspace } from "../../stores/workspace";

export default function Overview() {
  const library = useWorkspace((state) => state.library);
  const selected = useWorkspace((state) => state.selected);
  const health = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => getHealth(signal),
  });
  return (
    <>
      <PageHeading eyebrow="Research workspace" title="Overview">
        Build a paper collection and follow the evidence behind each answer.
      </PageHeading>
      <section className="metrics" aria-label="Workspace status">
        <div>
          <span>Library papers</span>
          <strong>{library.length}</strong>
        </div>
        <div>
          <span>Selected papers</span>
          <strong>{selected.length}</strong>
        </div>
        <div>
          <span>Research API</span>
          <strong className="status-value">
            {health.data?.status ??
              (health.isError ? "Unavailable" : "Checking")}
          </strong>
        </div>
      </section>
      {health.isPending && <Pending>Checking the local research API…</Pending>}
      {health.isError && (
        <Failure error={health.error} retry={() => void health.refetch()} />
      )}
      <h2>Workspace tools</h2>
      <div className="tool-grid">
        {[
          [
            "/library",
            BookOpen,
            "Build your library",
            "Upload and organize PDFs.",
          ],
          [
            "/research",
            FlaskConical,
            "Ask a research question",
            "Read answers alongside cited evidence.",
          ],
          [
            "/evaluation",
            Layers3,
            "Explore the benchmarks",
            "Inspect measured development results.",
          ],
        ].map(([path, Icon, title, detail]) => {
          const ToolIcon = Icon as typeof BookOpen;
          return (
            <Link className="tool-card" key={String(path)} to={String(path)}>
              <ToolIcon size={21} />
              <ArrowUpRight className="tool-arrow" size={16} />
              <h3>{String(title)}</h3>
              <p>{String(detail)}</p>
            </Link>
          );
        })}
      </div>
      <section className="surface">
        <h2>Recent papers</h2>
        {library.length ? (
          <ul className="plain-list">
            {library.slice(0, 5).map((paper) => (
              <li key={paper.document_id}>
                <Link to={`/reader/${paper.document_id}`}>
                  {paperTitle(paper)}
                </Link>
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted">
            Uploaded and imported papers will appear here.
          </p>
        )}
      </section>
    </>
  );
}
