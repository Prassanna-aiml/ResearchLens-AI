import { useEffect, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";
import { Failure, Pending } from "../../components/shared/States";
import { pdfUrl } from "../../lib/api/research";

pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;
const options = { isEvalSupported: false, enableXfa: false };

export default function PdfViewer({
  id,
  initialPage = 1,
  onPageChange,
}: {
  id: string;
  initialPage?: number;
  onPageChange?: (page: number) => void;
}) {
  const [pages, setPages] = useState(0);
  const [page, setPage] = useState(initialPage);
  const [zoom, setZoom] = useState(1);
  const [width, setWidth] = useState(320);
  const [attempt, setAttempt] = useState(0);
  const viewport = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const target = viewport.current;
    if (!target) return;
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.max(100, Math.floor(entry.contentRect.width))),
    );
    observer.observe(target);
    return () => observer.disconnect();
  }, []);
  const currentPage = onPageChange ? initialPage : page;
  const visible = pages ? Math.min(currentPage, pages) : currentPage;
  const changePage = onPageChange ?? setPage;
  return (
    <section aria-label="PDF viewer">
      <div className="actions pdf-controls">
        <button
          aria-label="Previous PDF page"
          disabled={visible <= 1 || !pages}
          onClick={() => changePage(visible - 1)}
        >
          ‹
        </button>
        <span aria-live="polite">
          Page {visible}
          {pages > 0 ? ` / ${pages}` : ""}
        </span>
        <button
          aria-label="Next PDF page"
          disabled={visible >= pages}
          onClick={() => changePage(visible + 1)}
        >
          ›
        </button>
        <button
          aria-label="Zoom out"
          disabled={zoom <= 0.75}
          onClick={() => setZoom(zoom - 0.25)}
        >
          −
        </button>
        <span>{zoom * 100}%</span>
        <button
          aria-label="Zoom in"
          disabled={zoom >= 2.5}
          onClick={() => setZoom(zoom + 0.25)}
        >
          +
        </button>
      </div>
      <div className="pdf-viewport" ref={viewport}>
        <Document
          key={attempt}
          file={pdfUrl(id)}
          options={options}
          onLoadSuccess={({ numPages }) => setPages(numPages)}
          loading={<Pending>Loading stored PDF…</Pending>}
          error={
            <Failure
              error={new Error("The stored PDF could not be opened.")}
              retry={() => {
                setPages(0);
                setAttempt(attempt + 1);
              }}
            />
          }
        >
          {pages > 0 && (
            <Page
              pageNumber={visible}
              width={Math.min(width, 1000)}
              scale={zoom}
              renderAnnotationLayer={false}
              error={
                <Failure
                  error={new Error("This PDF page could not be rendered.")}
                />
              }
            />
          )}
        </Document>
      </div>
    </section>
  );
}
