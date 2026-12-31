import re
import unicodedata
from time import perf_counter

from qdrant_client import models
from rank_bm25 import BM25Okapi

from app.models.retrieval import (
    RetrievedChunk,
    SparseSearchRequest,
    SparseSearchResponse,
)
from app.retrieval.vector_store import VectorStore


class SparseSearchService:
    """BM25-based lexical retrieval over indexed research chunks."""

    def __init__(
        self,
        vector_store: VectorStore | None = None,
    ):
        self.vector_store = (
            vector_store
            if vector_store is not None
            else VectorStore()
        )

    @staticmethod
    def tokenize(text: str) -> list[str]:
        normalized = unicodedata.normalize(
            "NFKC",
            text,
        ).casefold()

        return re.findall(
            r"[^\W_]+",
            normalized,
            flags=re.UNICODE,
        )

    @staticmethod
    def build_document_filter(
        document_ids: list[str],
    ) -> models.Filter | None:

        if not document_ids:
            return None

        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(
                        any=document_ids,
                    ),
                )
            ]
        )

    def load_corpus(
        self,
        document_ids: list[str],
    ) -> list[RetrievedChunk]:

        self.vector_store.ensure_collection()

        document_filter = self.build_document_filter(
            document_ids
        )

        chunks = {}
        offset = None

        while True:
            records, next_offset = (
                self.vector_store.client.scroll(
                    collection_name=(
                        self.vector_store.collection_name
                    ),
                    scroll_filter=document_filter,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            )

            for record in records:
                payload = record.payload or {}

                filename = payload["filename"]
                page_number = payload["page_number"]

                chunk = RetrievedChunk(
                    point_id=str(record.id),
                    chunk_id=payload["chunk_id"],
                    document_id=payload["document_id"],
                    filename=filename,
                    page_number=page_number,
                    chunk_index=payload["chunk_index"],
                    text=payload["text"],
                    section=payload.get("section"),
                    score=0.0,
                    citation=(
                        f"{filename}, p. {page_number}"
                    ),
                )

                chunks[chunk.point_id] = chunk

            if next_offset is None:
                break

            offset = next_offset

        return sorted(
            chunks.values(),
            key=lambda chunk: chunk.point_id,
        )

    def search(
        self,
        request: SparseSearchRequest,
    ) -> SparseSearchResponse:

        start_time = perf_counter()

        query_tokens = self.tokenize(request.query)

        corpus = []
        results = []

        if query_tokens:
            corpus = self.load_corpus(
                request.document_ids
            )

            indexed_chunks = []

            for chunk in corpus:
                tokens = self.tokenize(chunk.text)

                if tokens:
                    indexed_chunks.append(
                        (chunk, tokens)
                    )

            if indexed_chunks:
                tokenized_corpus = [
                    tokens
                    for _, tokens in indexed_chunks
                ]

                bm25 = BM25Okapi(
                    tokenized_corpus,
                    k1=1.5,
                    b=0.75,
                )

                scores = bm25.get_scores(
                    query_tokens
                )

                query_terms = set(query_tokens)

                candidates = []

                for (chunk, tokens), score in zip(
                    indexed_chunks,
                    scores,
                ):
                    if not query_terms.intersection(tokens):
                        continue

                    candidates.append(
                        chunk.model_copy(
                            update={
                                "score": float(score),
                            }
                        )
                    )

                candidates.sort(
                    key=lambda chunk: (
                        -chunk.score,
                        chunk.point_id,
                    )
                )

                results = candidates[:request.top_k]

        elapsed_ms = (
            perf_counter() - start_time
        ) * 1000

        return SparseSearchResponse(
            query=request.query,
            total_results=len(results),
            top_k=request.top_k,
            corpus_size=len(corpus),
            retrieval_time_ms=round(
                elapsed_ms,
                2,
            ),
            results=results,
        )
