import { useMutation } from "@tanstack/react-query";
import { Upload } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import {
  Empty,
  Failure,
  PageHeading,
  Pending,
} from "../../components/shared/States";
import { upload } from "../../lib/api/research";
import { paperTitle, useWorkspace } from "../../stores/workspace";
import { validatePdf } from "./validate";

export default function Library() {
  const { library, selected, addPaper, togglePaper } = useWorkspace();
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [drag, setDrag] = useState(false);
  const mutation = useMutation({
    mutationFn: async (file: File) => {
      await validatePdf(file);
      return upload(file);
    },
    onSuccess: (paper) => addPaper(paper),
  });
  const visible = library.filter(
    (paper) =>
      (filter === "all" ||
        (filter === "selected"
          ? selected.includes(paper.document_id)
          : Boolean(paper.arxivId))) &&
      [
        paperTitle(paper),
        paper.filename,
        paper.metadata.author,
        paper.metadata.keywords,
        paper.arxivId,
      ].some((value) =>
        value?.toLowerCase().includes(search.toLowerCase().trim()),
      ),
  );
  function submit(file?: File) {
    if (file && !mutation.isPending) mutation.mutate(file);
  }
  return (
    <>
      <PageHeading eyebrow="Paper collection" title="Library">
        Upload research PDFs or add papers from arXiv.
      </PageHeading>
      <section
        className={`drop-zone ${drag ? "drag-active" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDrag(false);
          submit(event.dataTransfer.files[0]);
        }}
      >
        <Upload size={24} />
        <div>
          <h2>Upload a research PDF</h2>
          <p className="muted">Drop a single PDF here or choose a file.</p>
        </div>
        <label className="upload-label">
          Choose PDF
          <input
            type="file"
            accept=".pdf,application/pdf"
            disabled={mutation.isPending}
            onChange={(event) => {
              submit(event.target.files?.[0]);
              event.target.value = "";
            }}
          />
        </label>
      </section>
      {mutation.isPending && (
        <Pending>Waiting for PDF processing and indexing…</Pending>
      )}
      {mutation.isError && (
        <Failure
          error={mutation.error}
          retry={() => submit(mutation.variables)}
        />
      )}
      {mutation.data && (
        <p className="notice" role="status">
          {mutation.data.duplicate ? "Duplicate PDF detected. " : ""}
          {mutation.data.message}
        </p>
      )}
      <div className="toolbar">
        <label>
          Search library
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Title, author or filename"
          />
        </label>
        <label>
          Filter papers
          <select
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
          >
            <option value="all">All papers</option>
            <option value="selected">Selected</option>
            <option value="arxiv">arXiv imports</option>
          </select>
        </label>
      </div>
      {!visible.length && (
        <Empty
          title={
            library.length ? "No matching papers" : "Your library is empty"
          }
        >
          <Link to="/discover">Search arXiv</Link>
        </Empty>
      )}
      {visible.map((paper) => (
        <article className="surface paper-row" key={paper.document_id}>
          <div>
            <h2>
              <Link to={`/reader/${paper.document_id}`}>
                {paperTitle(paper)}
              </Link>
            </h2>
            <p className="muted">
              {[
                paper.metadata.author,
                paper.arxivId && `arXiv ${paper.arxivId}`,
                `${paper.page_count} pages`,
                `${paper.total_indexed} indexed chunks`,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
            <details>
              <summary>Document details</summary>
              <dl className="metadata">
                <dt>Filename</dt>
                <dd>{paper.filename}</dd>
                <dt>Words</dt>
                <dd>{paper.total_words.toLocaleString()}</dd>
                <dt>Indexing</dt>
                <dd>{paper.indexing_status}</dd>
                <dt>Visual processing</dt>
                <dd>{paper.visual_ingestion.status.replaceAll("_", " ")}</dd>
                {paper.metadata.subject && (
                  <>
                    <dt>Subject</dt>
                    <dd>{paper.metadata.subject}</dd>
                  </>
                )}
                {paper.metadata.keywords && (
                  <>
                    <dt>Keywords</dt>
                    <dd>{paper.metadata.keywords}</dd>
                  </>
                )}
              </dl>
            </details>
          </div>
          <label className="choice">
            <input
              type="checkbox"
              checked={selected.includes(paper.document_id)}
              onChange={() => togglePaper(paper.document_id)}
            />{" "}
            Use in research
          </label>
        </article>
      ))}
    </>
  );
}
