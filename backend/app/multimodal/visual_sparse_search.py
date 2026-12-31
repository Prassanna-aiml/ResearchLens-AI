from time import perf_counter

from rank_bm25 import BM25Okapi

from app.models.visual_retrieval import (
    VisualChildHit,
    VisualRepresentation,
    VisualSearchRequest,
    VisualSearchResponse,
)
from app.multimodal.parent_aggregation import (
    aggregate_visual_parents,
)
from app.multimodal.search_filters import (
    build_visual_filter,
)
from app.multimodal.visual_vector_store import (
    VisualVectorStore,
)
from app.retrieval.sparse_search import (
    SparseSearchService,
)


class VisualSparseSearchService:
    def __init__(
        self,
        vector_store: VisualVectorStore | None = None,
    ):
        self.vector_store = (
            vector_store
            if vector_store is not None
            else VisualVectorStore()
        )

    def load_corpus(
        self,
        request: VisualSearchRequest,
    ) -> list[tuple[str, VisualRepresentation]]:

        store = self.vector_store

        store.ensure_collection()

        records_by_id = {}

        offset = None

        query_filter = build_visual_filter(
            request
        )

        while True:
            records, next_offset = (
                store.client.scroll(
                    collection_name=store.collection_name,
                    scroll_filter=query_filter,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            )

            for record in records:
                point_id = str(record.id)

                records_by_id[point_id] = (
                    VisualRepresentation.model_validate(
                        record.payload
                    )
                )

            if next_offset is None:
                break

            offset = next_offset

        return sorted(
            records_by_id.items()
        )

    def search(
        self,
        request: VisualSearchRequest,
    ) -> VisualSearchResponse:

        started = perf_counter()

        query_tokens = SparseSearchService.tokenize(
            request.query
        )

        children = []

        if query_tokens:
            corpus = self.load_corpus(
                request
            )

            tokenized = [
                SparseSearchService.tokenize(
                    representation.text
                )
                for _, representation in corpus
            ]

            if corpus and any(tokenized):
                bm25 = BM25Okapi(
                    tokenized,
                    k1=1.5,
                    b=0.75,
                )

                scores = bm25.get_scores(
                    query_tokens
                )

                query_terms = set(
                    query_tokens
                )

                candidates = []

                for index, item in enumerate(
                    corpus
                ):
                    point_id, representation = item

                    if not query_terms.intersection(
                        tokenized[index]
                    ):
                        continue

                    candidates.append((
                        point_id,
                        representation,
                        float(scores[index]),
                    ))

                candidates.sort(
                    key=lambda item: (
                        -item[2],
                        item[0],
                    )
                )

                for rank, item in enumerate(
                    candidates[
                        :request.candidate_top_k
                    ],
                    start=1,
                ):
                    point_id, representation, score = item

                    children.append(
                        VisualChildHit(
                            point_id=point_id,
                            representation=representation,
                            score=score,
                            rank=rank,
                        )
                    )

        parents = aggregate_visual_parents(
            children
        )

        results = parents[:request.top_k]

        return VisualSearchResponse(
            query=request.query,
            retrieval_method="visual_bm25",
            top_k=request.top_k,
            total_child_hits=len(children),
            total_parent_candidates=len(parents),
            total_results=len(results),
            retrieval_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
            results=results,
        )
