import { lazy, Suspense } from "react";
import { Link } from "react-router-dom";
import { Empty, Pending } from "../../components/shared/States";
import { paperTitle, useWorkspace } from "../../stores/workspace";
import VisualEvidence from "../multimodal/VisualEvidence";

const PdfViewer = lazy(() => import("../pdf-reader/PdfViewer"));

export default function Inspector() {
  const source = useWorkspace((state) => state.evidence);
  const library = useWorkspace((state) => state.library);
  if (!source)
    return (
      <Empty title="No evidence selected">
        Open a citation to inspect its source.
      </Empty>
    );
  if ("asset" in source)
    return <VisualEvidence key={source.asset.asset_id} asset={source.asset} />;
  const paper = library.find((item) => item.document_id === source.document_id);
  return (
    <article>
      <p className="eyebrow">
        Source {source.source_id} · Page {source.page_number}
      </p>
      <h3>{paper ? paperTitle(paper) : source.filename}</h3>
      <p className="muted">
        {source.section?.path.join(" › ") || "Section unavailable"}
      </p>
      <blockquote className="excerpt">{source.text}</blockquote>
      <Link
        to={`/reader/${encodeURIComponent(source.document_id)}?page=${source.page_number}`}
      >
        Open cited PDF page
      </Link>
      <details
        key={`${source.document_id}:${source.page_number}`}
        className="preview"
      >
        <summary>Preview cited page</summary>
        <Suspense fallback={<Pending />}>
          <PdfViewer id={source.document_id} initialPage={source.page_number} />
        </Suspense>
      </details>
    </article>
  );
}
