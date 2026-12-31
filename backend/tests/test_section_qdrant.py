import pytest
from qdrant_client import QdrantClient

from app.core.config import settings
from app.models.embedding import EmbeddedChunk, EmbeddingResult
from app.models.retrieval import (
    FusedSearchRequest,
    HybridSearchRequest,
    RerankedSearchRequest,
    SearchRequest,
    SparseSearchRequest,
)
from app.models.section import SectionMetadata
from app.retrieval.fused_search import FusedSearchService
from app.retrieval.hybrid_search import HybridSearchService
from app.retrieval.rank_fusion import ReciprocalRankFusion
from app.retrieval.reranked_search import RerankedSearchService
from app.retrieval.semantic_search import SemanticSearchService
from app.retrieval.sparse_search import SparseSearchService
from app.retrieval.vector_store import VectorStore

DIMENSION = 384
VECTOR = [1.0] + [0.0] * (DIMENSION - 1)


class FakeEmbeddingService:
    def embed_query(self, query):
        return VECTOR.copy()


class FakeCrossEncoder:
    model_name = "test-cross-encoder"

    def score(self, query, passages):
        return [
            10.0 if "positional" in text.lower() else 1.0
            for text in passages
        ]


@pytest.fixture
def section():
    return SectionMetadata(
        title="Positional Encoding",
        number="3.5",
        level=2,
        section_type="methodology",
        path=[
            "Model Architecture",
            "Positional Encoding",
        ],
        start_page=6,
        detection_method="outline",
    )


def make_chunk(
    chunk_id,
    document_id,
    text,
    section=None,
    page_number=6,
):
    token_count = len(text.split())

    return EmbeddedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        filename=f"{document_id}.pdf",
        page_number=page_number,
        chunk_index=0,
        text=text,
        token_count=token_count,
        character_count=len(text),
        start_token=0,
        end_token=token_count,
        section=section,
        embedding=VECTOR.copy(),
    )


def index_chunk(store, chunk):
    result = EmbeddingResult(
        document_id=chunk.document_id,
        filename=chunk.filename,
        model_name=settings.EMBEDDING_MODEL,
        embedding_dimension=DIMENSION,
        total_embeddings=1,
        embeddings=[chunk],
    )

    return store.index_document(result)


@pytest.fixture
def store(section):
    client = QdrantClient(":memory:")

    try:
        vector_store = VectorStore(
            client=client,
            collection_name="section_integration_tests",
        )

        index_chunk(
            vector_store,
            make_chunk(
                "section-chunk",
                "structured",
                "Positional encodings provide token position information.",
                section=section,
            ),
        )

        index_chunk(
            vector_store,
            make_chunk(
                "legacy-chunk",
                "legacy",
                "Attention mechanisms capture token relationships.",
                page_number=3,
            ),
        )

        yield vector_store

    finally:
        client.close()


@pytest.fixture
def dense(store):
    return SemanticSearchService(
        embedding_service=FakeEmbeddingService(),
        vector_store=store,
    )


@pytest.fixture
def sparse(store):
    return SparseSearchService(vector_store=store)


@pytest.fixture
def hybrid(dense, sparse):
    return HybridSearchService(
        dense_service=dense,
        sparse_service=sparse,
    )


@pytest.fixture
def fused(hybrid):
    return FusedSearchService(
        hybrid_service=hybrid,
    )


def retrieve_payload(store, chunk_id):
    points = store.client.retrieve(
        collection_name=store.collection_name,
        ids=[store.generate_point_id(chunk_id)],
        with_payload=True,
        with_vectors=False,
    )

    assert len(points) == 1

    return points[0].payload


def test_exact_point_count(store):
    count = store.client.count(
        collection_name=store.collection_name,
        exact=True,
    ).count

    assert count == 2


def test_nested_section_payload(store, section):
    payload = retrieve_payload(store, "section-chunk")

    assert payload["section"] == section.model_dump(
        mode="json"
    )


def test_original_text_preserved(store):
    payload = retrieve_payload(store, "section-chunk")

    assert payload["text"] == (
        "Positional encodings provide token position information."
    )


def test_original_page_preserved(store):
    payload = retrieve_payload(store, "section-chunk")

    assert payload["page_number"] == 6


def test_embedding_excluded_from_payload(store):
    payload = retrieve_payload(store, "section-chunk")

    assert "embedding" not in payload


def test_legacy_null_section_payload(store):
    payload = retrieve_payload(store, "legacy-chunk")

    assert payload.get("section") is None


def test_dense_restores_section(dense, section):
    response = dense.search(
        SearchRequest(
            query="positional encoding",
            document_ids=["structured"],
            top_k=5,
            score_threshold=0.0,
        )
    )

    assert len(response.results) == 1
    assert response.results[0].section == section


def test_sparse_restores_section(sparse, section):
    response = sparse.search(
        SparseSearchRequest(
            query="positional encodings",
            document_ids=["structured"],
            top_k=5,
        )
    )

    assert len(response.results) == 1
    assert response.results[0].section == section


def test_dense_legacy_compatibility(dense):
    response = dense.search(
        SearchRequest(
            query="attention",
            document_ids=["legacy"],
            top_k=5,
            score_threshold=0.0,
        )
    )

    assert len(response.results) == 1
    assert response.results[0].section is None


def test_sparse_legacy_compatibility(sparse):
    response = sparse.search(
        SparseSearchRequest(
            query="attention",
            document_ids=["legacy"],
            top_k=5,
        )
    )

    assert len(response.results) == 1
    assert response.results[0].section is None


def test_dense_sparse_consistency(dense, sparse):
    dense_result = dense.search(
        SearchRequest(
            query="positional encodings",
            document_ids=["structured"],
            score_threshold=0.0,
        )
    ).results[0]

    sparse_result = sparse.search(
        SparseSearchRequest(
            query="positional encodings",
            document_ids=["structured"],
        )
    ).results[0]

    assert dense_result.point_id == sparse_result.point_id
    assert dense_result.section == sparse_result.section
    assert dense_result.text == sparse_result.text
    assert dense_result.citation == sparse_result.citation


def test_dense_multi_document_retrieval(dense):
    response = dense.search(
        SearchRequest(
            query="research",
            top_k=5,
            score_threshold=0.0,
        )
    )

    assert len(response.results) == 2

    results = {
        chunk.document_id: chunk
        for chunk in response.results
    }

    assert results["structured"].section is not None
    assert results["legacy"].section is None


def test_sparse_multi_document_retrieval(sparse):
    response = sparse.search(
        SparseSearchRequest(
            query="token",
            top_k=5,
        )
    )

    assert {
        chunk.document_id for chunk in response.results
    } == {"structured", "legacy"}


def test_dense_document_isolation(dense):
    response = dense.search(
        SearchRequest(
            query="research",
            document_ids=["structured"],
            score_threshold=0.0,
        )
    )

    assert len(response.results) == 1
    assert response.results[0].document_id == "structured"


def test_sparse_document_isolation(sparse):
    response = sparse.search(
        SparseSearchRequest(
            query="token",
            document_ids=["legacy"],
        )
    )

    assert len(response.results) == 1
    assert response.results[0].document_id == "legacy"


def test_dense_unknown_document(dense):
    response = dense.search(
        SearchRequest(
            query="research",
            document_ids=["missing-document"],
            score_threshold=0.0,
        )
    )

    assert response.results == []


def test_sparse_unknown_document(sparse):
    response = sparse.search(
        SparseSearchRequest(
            query="token",
            document_ids=["missing-document"],
        )
    )

    assert response.results == []


def test_hybrid_preserves_section(hybrid, section):
    response = hybrid.search(
        HybridSearchRequest(
            query="positional encodings",
            document_ids=["structured"],
            score_threshold=0.0,
        )
    )

    assert len(response.candidates) == 1

    candidate = response.candidates[0]

    assert candidate.chunk.section == section
    assert candidate.dense_rank == 1
    assert candidate.sparse_rank == 1


def test_hybrid_deduplication_preserves_metadata(
    hybrid, section
):
    response = hybrid.search(
        HybridSearchRequest(
            query="positional encodings",
            document_ids=["structured"],
            score_threshold=0.0,
        )
    )

    assert response.duplicate_candidates == 1
    assert response.total_candidates == 1
    assert response.candidates[0].chunk.section == section


def test_hybrid_mixed_metadata(hybrid):
    response = hybrid.search(
        HybridSearchRequest(
            query="token",
            score_threshold=0.0,
        )
    )

    candidates = {
        item.chunk.document_id: item.chunk
        for item in response.candidates
    }

    assert set(candidates) == {"structured", "legacy"}
    assert candidates["structured"].section is not None
    assert candidates["legacy"].section is None


def test_rrf_preserves_section(hybrid, section):
    response = hybrid.search(
        HybridSearchRequest(
            query="positional encodings",
            document_ids=["structured"],
            score_threshold=0.0,
        )
    )

    results = ReciprocalRankFusion().fuse(
        candidates=response.candidates,
        top_k=5,
    )

    assert len(results) == 1
    assert results[0].chunk.section == section
    assert results[0].fused_rank == 1
    assert results[0].rrf_score > 0


def test_fused_service_preserves_section(fused, section):
    response = fused.search(
        FusedSearchRequest(
            query="positional encodings",
            document_ids=["structured"],
            score_threshold=0.0,
        )
    )

    assert len(response.results) == 1
    assert response.results[0].chunk.section == section


def test_fused_service_mixed_metadata(fused):
    response = fused.search(
        FusedSearchRequest(
            query="token",
            score_threshold=0.0,
        )
    )

    results = {
        item.chunk.document_id: item.chunk
        for item in response.results
    }

    assert set(results) == {"structured", "legacy"}
    assert results["structured"].section is not None
    assert results["legacy"].section is None


def test_reranking_preserves_section(fused, section):
    service = RerankedSearchService(
        fused_service=fused,
        cross_encoder=FakeCrossEncoder(),
    )

    response = service.search(
        RerankedSearchRequest(
            query="positional encodings",
            top_k=2,
            candidate_top_k=2,
            score_threshold=0.0,
        )
    )

    assert len(response.results) == 2

    first = response.results[0]

    assert first.chunk.document_id == "structured"
    assert first.chunk.section == section
    assert first.reranked_rank == 1


def test_reindex_is_idempotent(store, section):
    chunk = make_chunk(
        "section-chunk",
        "structured",
        "Positional encodings provide token position information.",
        section=section,
    )

    index_chunk(store, chunk)

    assert store.client.count(
        collection_name=store.collection_name,
        exact=True,
    ).count == 2

    payload = retrieve_payload(store, "section-chunk")

    assert payload["section"] == section.model_dump(
        mode="json"
    )
