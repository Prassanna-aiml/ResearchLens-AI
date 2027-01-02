import { useQuery } from "@tanstack/react-query";
import { lazy, Suspense } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import {
  Empty,
  Failure,
  PageHeading,
  Pending,
} from "../../components/shared/States";
import { ApiError } from "../../lib/api/client";
import { getVisuals } from "../../lib/api/research";
import { paperTitle, useWorkspace } from "../../stores/workspace";
import VisualEvidence from "../multimodal/VisualEvidence";

const PdfViewer = lazy(() => import("./PdfViewer"));
const documentPattern = /^[0-9a-f]{64}$/;

export default function Reader() {
  const { id = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const library = useWorkspace((state) => state.library);
  const paper = library.find((item) => item.document_id === id);
  const valid = documentPattern.test(id);
  const requestedPage = Number(params.get("page") ?? 1);
  const page =
    Number.isSafeInteger(requestedPage) && requestedPage > 0
      ? requestedPage
      : 1;
  const visuals = useQuery({
    queryKey: ["visuals", id],
    enabled: Boolean(paper) && params.get("view") === "visuals",
    queryFn: ({ signal }) => getVisuals(id, signal),
  });
  const showVisuals = params.get("view") === "visuals";
  return (
    <>
      <PageHeading
        eyebrow="Paper reader"
        title={paper ? paperTitle(paper) : "Paper reader"}
      >
        {paper?.metadata.author}
      </PageHeading>
      {!valid && (
        <Empty title="Choose a paper">
          {library.length ? (
            <ul className="plain-list">
              {library.map((item) => (
                <li key={item.document_id}>
                  <Link to={`/reader/${item.document_id}`}>
                    {paperTitle(item)}
                  </Link>
                </li>
              ))}
            </ul>
          ) : (
            <Link to="/library">Open the research library</Link>
          )}
        </Empty>
      )}
      {valid && !paper && (
        <Empty title="Original document unavailable">
          <Link to="/library">Open the research library</Link>
        </Empty>
      )}
      {paper && (
        <>
          <nav className="actions" aria-label="Reader views">
            <Link
              to={`?page=${page}`}
              aria-current={showVisuals ? undefined : "page"}
            >
              PDF
            </Link>
            <Link
              to={`?view=visuals&page=${page}`}
              aria-current={showVisuals ? "page" : undefined}
            >
              Figures and tables
            </Link>
          </nav>
          {!showVisuals && (
            <Suspense fallback={<Pending />}>
              <PdfViewer
                key={id}
                id={id}
                initialPage={page}
                onPageChange={(next) =>
                  setParams({ page: String(next) }, { replace: true })
                }
              />
            </Suspense>
          )}
          {showVisuals && (
            <>
              {visuals.isPending && (
                <Pending>Loading scientific visuals…</Pending>
              )}
              {visuals.error instanceof ApiError &&
              visuals.error.status === 404 ? (
                <Empty title="No visual manifest is available" />
              ) : (
                visuals.isError && (
                  <Failure
                    error={visuals.error}
                    retry={() => void visuals.refetch()}
                  />
                )
              )}
              {visuals.data?.visuals.length === 0 && (
                <Empty title="No figures or tables were extracted" />
              )}
              <div className="visual-grid">
                {visuals.data?.visuals.map(({ asset }) => (
                  <VisualEvidence key={asset.asset_id} asset={asset} />
                ))}
              </div>
            </>
          )}
        </>
      )}
    </>
  );
}
