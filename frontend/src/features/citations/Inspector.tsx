import { lazy, Suspense, useState } from "react";
import { ArrowUpRight, FileText } from "lucide-react";
import { Link } from "react-router-dom";
import { Empty, Pending } from "../../components/shared/States";
import { paperTitle, useWorkspace } from "../../stores/workspace";
import VisualEvidence from "../multimodal/VisualEvidence";

const PdfViewer = lazy(() => import("../pdf-reader/PdfViewer"));

function PdfPreview({ id, page }: { id: string; page: number }) {
  const [open, setOpen] = useState(false);
  return (
    <details
      className="preview"
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>Preview cited page</summary>
      {open && (
        <Suspense fallback={<Pending />}>
          <PdfViewer id={id} initialPage={page} />
        </Suspense>
      )}
    </details>
  );
}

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
    return (
      <article className="evidence-document">
        <p className="evidence-meta">
          <span>Source {source.source_id}</span>
          <span>Page {source.asset.page_number}</span>
        </p>
        <VisualEvidence key={source.asset.asset_id} asset={source.asset} />
      </article>
    );
  const paper = library.find((item) => item.document_id === source.document_id);
  return (
    <article className="evidence-document">
      <p className="evidence-meta">
        <span>Source {source.source_id}</span>
        <span>
          <FileText size={13} aria-hidden="true" /> Page {source.page_number}
        </span>
      </p>
      <h3 className="evidence-title">
        {paper ? paperTitle(paper) : source.filename}
      </h3>
      {paper?.metadata.author && (
        <p className="muted">{paper.metadata.author}</p>
      )}
      <p className="evidence-section">
        {source.section?.path.join(" › ") || "Section unavailable"}
      </p>
      <div className="evidence-excerpt">
        <h4>Evidence excerpt</h4>
        <blockquote
          className="excerpt"
          tabIndex={0}
          aria-label="Evidence excerpt"
        >
          {source.text}
        </blockquote>
      </div>
      <Link
        className="action-link evidence-link"
        to={`/reader/${encodeURIComponent(source.document_id)}?page=${source.page_number}`}
      >
        Open cited PDF page <ArrowUpRight size={15} aria-hidden="true" />
      </Link>
      <PdfPreview
        key={`${source.document_id}:${source.page_number}`}
        id={source.document_id}
        page={source.page_number}
      />
    </article>
  );
}
