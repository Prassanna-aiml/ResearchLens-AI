import { useQuery } from "@tanstack/react-query";
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Compass,
  FileText,
  FlaskConical,
  Upload,
} from "lucide-react";
import { Link } from "react-router-dom";
import { Failure, PageHeading } from "../../components/shared/States";
import { getHealth } from "../../lib/api/research";
import { paperTitle, useWorkspace } from "../../stores/workspace";

const tools = [
  ["/discover", Compass, "Discover papers", "Find and import arXiv preprints."],
  [
    "/compare",
    BookOpen,
    "Compare papers",
    "Review findings across selected studies.",
  ],
  [
    "/evaluation",
    FlaskConical,
    "Explore the benchmarks",
    "Inspect recorded retrieval and answer quality.",
  ],
] as const;

export default function Overview() {
  const library = useWorkspace((state) => state.library);
  const selected = useWorkspace((state) => state.selected);
  const health = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => getHealth(signal),
  });
  const hasContext = selected.length > 0;
  return (
    <>
      <PageHeading eyebrow="Research workspace" title="Overview">
        Organize your papers, ask research questions, and trace answers to the
        evidence.
      </PageHeading>

      <section className="overview-brief" aria-labelledby="overview-start">
        <div className="overview-start">
          <h2 id="overview-start">
            {hasContext ? "Continue your research" : "Build a research context"}
          </h2>
          <p className="muted">
            {hasContext
              ? "Your selected papers are ready for questions and comparison."
              : "Add papers to your library and select the sources you want to research."}
          </p>
          <div className="actions overview-actions">
            <Link
              className="action-link primary"
              to={hasContext ? "/research" : "/library"}
            >
              {hasContext ? <FlaskConical size={16} /> : <Upload size={16} />}
              {hasContext ? "Open Research" : "Open library"}
            </Link>
            {hasContext && (
              <Link className="quiet-link" to="/library">
                Manage papers <ArrowRight size={15} />
              </Link>
            )}
          </div>
        </div>

        <dl className="workspace-readout" aria-label="Workspace status">
          <div>
            <dt>Library papers</dt>
            <dd>{library.length}</dd>
          </div>
          <div>
            <dt>Selected papers</dt>
            <dd>{selected.length}</dd>
          </div>
          <div>
            <dt>Research API</dt>
            <dd className="service-status" role="status">
              <span
                aria-hidden="true"
                className="status-dot"
                data-status={
                  health.isSuccess
                    ? "ready"
                    : health.isError
                      ? "error"
                      : "pending"
                }
              />
              {health.data?.status ??
                (health.isError ? "Unavailable" : "Checking")}
            </dd>
          </div>
        </dl>
      </section>
      {health.isError && (
        <Failure error={health.error} retry={() => void health.refetch()} />
      )}

      <div className="overview-workbench">
        <section className="overview-library" aria-labelledby="overview-papers">
          <h2 id="overview-papers">Recent papers</h2>
          {library.length ? (
            <ul className="index-list">
              {library.slice(0, 5).map((paper) => (
                <li key={paper.document_id}>
                  <Link to={`/reader/${paper.document_id}`}>
                    <FileText size={16} />
                    <span>
                      <strong>{paperTitle(paper)}</strong>
                      <small>
                        {paper.page_count} pages
                        {paper.arxivId ? ` · arXiv ${paper.arxivId}` : ""}
                      </small>
                    </span>
                    <ArrowUpRight size={14} />
                  </Link>
                </li>
              ))}
            </ul>
          ) : (
            <p className="overview-empty muted">
              Uploaded and imported papers will appear here.
            </p>
          )}
        </section>
        <section className="overview-tools" aria-labelledby="overview-tools">
          <h2 id="overview-tools">Workspace tools</h2>
          <ul className="index-list">
            {tools.map(([path, Icon, title, detail]) => (
              <li key={path}>
                <Link to={path}>
                  <Icon size={17} />
                  <span>
                    <strong>{title}</strong>
                    <small>{detail}</small>
                  </span>
                  <ArrowUpRight size={14} />
                </Link>
              </li>
            ))}
          </ul>
        </section>
      </div>
    </>
  );
}
