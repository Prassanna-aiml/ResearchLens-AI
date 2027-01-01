import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import {
  Empty,
  Failure,
  PageHeading,
  Pending,
} from "../../components/shared/States";
import { discover, importPaper } from "../../lib/api/research";
import type { DiscoveryInput } from "../../lib/api/contracts";
import { useWorkspace } from "../../stores/workspace";

export default function Discover() {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("");
  const [sort, setSort] = useState<DiscoveryInput["sort_by"]>("relevance");
  const [search, setSearch] = useState<DiscoveryInput | null>(null);
  const addPaper = useWorkspace((state) => state.addPaper);
  const library = useWorkspace((state) => state.library);
  const results = useQuery({
    queryKey: ["arxiv", search],
    enabled: search !== null,
    staleTime: 5 * 60_000,
    queryFn: ({ signal }) => discover(search!, signal),
  });
  const ingestion = useMutation({
    mutationFn: ({ arxiv_id }: { arxiv_id: string; title: string }) =>
      importPaper(arxiv_id),
    onSuccess: (result, input) =>
      addPaper({
        ...result.document,
        arxivId: result.arxiv_id,
        discoveryTitle: input.title,
      }),
  });
  const data = results.data;
  return (
    <>
      <PageHeading eyebrow="arXiv discovery" title="Discover papers">
        Search preprints and import their PDFs into your library.
      </PageHeading>
      <form
        className="toolbar"
        onSubmit={(event) => {
          event.preventDefault();
          if (query.trim())
            setSearch({
              query: query.trim(),
              categories: category.trim() ? [category.trim()] : [],
              sort_by: sort,
              start: 0,
            });
        }}
      >
        <label>
          Topic or keyword
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            maxLength={500}
            required
          />
        </label>
        <label>
          Category
          <input
            value={category}
            onChange={(event) => setCategory(event.target.value)}
            placeholder="e.g. cs.CL"
            maxLength={30}
          />
        </label>
        <label>
          Sort
          <select
            value={sort}
            onChange={(event) =>
              setSort(
                event.target.value === "submittedDate"
                  ? "submittedDate"
                  : "relevance",
              )
            }
          >
            <option value="relevance">Relevance</option>
            <option value="submittedDate">Newest</option>
          </select>
        </label>
        <button className="primary" disabled={!query.trim()}>
          Search arXiv
        </button>
      </form>
      {!search && (
        <Empty title="Search the preprint archive">
          Enter a topic or keyword to find papers.
        </Empty>
      )}
      {search && results.isPending && <Pending>Searching arXiv…</Pending>}
      {results.isError && (
        <Failure error={results.error} retry={() => void results.refetch()} />
      )}
      {ingestion.isPending && (
        <Pending>Downloading and indexing {ingestion.variables.title}…</Pending>
      )}
      {ingestion.isError && (
        <Failure
          error={ingestion.error}
          retry={() => ingestion.mutate(ingestion.variables!)}
        />
      )}
      {ingestion.data && (
        <p role="status" className="notice">
          {ingestion.data.document.duplicate && "Duplicate PDF detected. "}
          {ingestion.data.document.message}{" "}
          <Link to="/library">Open library</Link>
        </p>
      )}
      {data && !data.papers.length && (
        <Empty title="No papers found">
          Try a broader query or another category.
        </Empty>
      )}
      {data && data.papers.length > 0 && (
        <p className="muted" role="status">
          {data.start + 1}–{data.start + data.returned_results} of{" "}
          {data.total_results.toLocaleString()} results
        </p>
      )}
      {data?.papers.map((paper) => {
        const already = library.find((item) => item.arxivId === paper.arxiv_id);
        const original = new URL(paper.abstract_url);
        return (
          <article className="surface" key={paper.arxiv_id}>
            <p className="eyebrow">
              {paper.categories.join(" · ")} · {paper.published_at.slice(0, 10)}
            </p>
            <h2>{paper.title}</h2>
            <p className="muted">
              {paper.authors.map((author) => author.name).join(", ")}
            </p>
            <details>
              <summary>Abstract</summary>
              <p>{paper.abstract}</p>
            </details>
            <div className="actions">
              {["https:", "http:"].includes(original.protocol) && (
                <a
                  href={original.href}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  Original paper ↗
                </a>
              )}
              {already ? (
                <Link to={`/reader/${already.document_id}`}>
                  Open imported paper
                </Link>
              ) : (
                <button
                  disabled={ingestion.isPending}
                  onClick={() => ingestion.mutate(paper)}
                >
                  Import PDF
                </button>
              )}
            </div>
          </article>
        );
      })}
      {data && search && (
        <div className="actions" aria-label="Search pages">
          <button
            disabled={search.start === 0}
            onClick={() =>
              setSearch({
                ...search,
                start: Math.max(0, search.start - data.max_results),
              })
            }
          >
            Previous page
          </button>
          <button
            disabled={
              search.start + data.max_results >= data.total_results ||
              search.start + data.max_results > 1000
            }
            onClick={() =>
              setSearch({ ...search, start: search.start + data.max_results })
            }
          >
            Next page
          </button>
        </div>
      )}
    </>
  );
}
