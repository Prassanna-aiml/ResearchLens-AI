from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient

from app.core.config import settings
from app.models.multimodal_rag import MultimodalRAGRequest
from app.models.visual import VisualType
from app.models.visual_retrieval import (
    EmbeddedVisualRepresentation,
    VisualEmbeddingResult,
)
from app.multimodal.visual_dense_search import (
    VisualDenseSearchService,
)
from app.multimodal.visual_retrieval_router import (
    VisualRetrievalRouter,
)
from app.multimodal.visual_sparse_search import (
    VisualSparseSearchService,
)
from app.multimodal.visual_vector_store import (
    VisualVectorStore,
)

DOC_A = "d" * 64
DOC_B = "e" * 64


def vector(x=1.0, y=0.0):
    return [x, y] + [0.0] * 382


@pytest.fixture
def store():
    client = QdrantClient(":memory:")

    try:
        yield VisualVectorStore(
            client=client,
            collection_name="test_visual_integration",
        )
    finally:
        client.close()


@pytest.fixture
def corpus(visual_asset_factory, visual_child_factory):
    figure = visual_asset_factory(1)

    table = visual_asset_factory(
        2,
        visual_type=VisualType.TABLE,
    )

    other = visual_asset_factory(
        3,
        document_id=DOC_B,
    )

    specifications = [
        (
            figure,
            0,
            "transformer architecture attention",
            vector(),
        ),
        (
            figure,
            1,
            "encoder decoder architecture",
            vector(0.9, 0.1),
        ),
        (
            table,
            0,
            "translation accuracy benchmark",
            vector(0.8, 0.6),
        ),
        (
            other,
            0,
            "transformer attention mechanism",
            vector(0.0, 1.0),
        ),
    ]

    embeddings = []

    for asset, segment, text, values in specifications:
        representation = visual_child_factory(
            asset=asset,
            segment_index=segment,
            text=text,
        ).representation

        embeddings.append(
            EmbeddedVisualRepresentation(
                **representation.model_dump(),
                embedding=values,
            )
        )

    return embeddings


def embedding_result(items, document_id=DOC_A):
    return VisualEmbeddingResult(
        document_id=document_id,
        filename="research.pdf",
        model_name=settings.EMBEDDING_MODEL,
        embedding_dimension=384,
        total_assets=len(
            {item.asset.asset_id for item in items}
        ),
        total_embeddings=len(items),
        max_tokens=220,
        embeddings=items,
    )


@pytest.fixture
def indexed_store(store, corpus):
    for document_id in (DOC_A, DOC_B):
        items = [
            item for item in corpus
            if item.asset.document_id == document_id
        ]

        store.index_document(
            embedding_result(items, document_id)
        )

    return store


@pytest.fixture
def router(indexed_store):
    embedding_service = Mock()
    embedding_service.embed_query.return_value = vector()

    dense = VisualDenseSearchService(
        embedding_service=embedding_service,
        vector_store=indexed_store,
    )

    sparse = VisualSparseSearchService(
        vector_store=indexed_store,
    )

    return VisualRetrievalRouter(
        dense_service=dense,
        sparse_service=sparse,
        vector_store=indexed_store,
    )


def test_collection_creation_is_idempotent(store):
    store.ensure_collection()
    store.ensure_collection()

    assert store.count_points() == 0


def test_index_document(store, corpus):
    result = store.index_document(
        embedding_result(corpus[:3])
    )

    assert result.total_assets == 2
    assert result.total_indexed == 3
    assert result.stale_points_removed == 0
    assert result.embedding_dimension == 384
    assert result.status == "indexed"
    assert store.count_points() == 3


def test_document_isolation(indexed_store):
    assert indexed_store.count_points() == 4
    assert indexed_store.count_document_points(DOC_A) == 3
    assert indexed_store.count_document_points(DOC_B) == 1


def test_repeat_indexing(indexed_store, corpus):
    before = indexed_store.list_document_point_ids(DOC_A)

    result = indexed_store.index_document(
        embedding_result(corpus[:3])
    )

    after = indexed_store.list_document_point_ids(DOC_A)

    assert before == after
    assert result.stale_points_removed == 0
    assert indexed_store.count_points() == 4


def test_stale_representation_removal(
    indexed_store,
    corpus,
):
    result = indexed_store.index_document(
        embedding_result([corpus[0], corpus[2]])
    )

    assert result.total_indexed == 2
    assert result.stale_points_removed == 1
    assert indexed_store.count_document_points(DOC_A) == 2
    assert indexed_store.count_document_points(DOC_B) == 1


def test_empty_reindex_clears_only_target_document(
    indexed_store,
):
    result = indexed_store.index_document(
        embedding_result([])
    )

    assert result.total_indexed == 0
    assert result.stale_points_removed == 3
    assert indexed_store.count_document_points(DOC_A) == 0
    assert indexed_store.count_document_points(DOC_B) == 1


def test_wrong_embedding_model_rejected(store, corpus):
    result = embedding_result(corpus[:3]).model_copy(
        update={"model_name": "wrong-model"}
    )

    with pytest.raises(ValueError):
        store.index_document(result)


def test_wrong_embedding_dimension_rejected(store, corpus):
    items = [
        item.model_copy(update={"embedding": [1.0, 0.0]})
        for item in corpus[:3]
    ]

    result = embedding_result(corpus[:3]).model_copy(
        update={
            "embedding_dimension": 2,
            "embeddings": items,
        }
    )

    with pytest.raises(ValueError):
        store.index_document(result)


@pytest.mark.parametrize(
    "strategy",
    ["dense", "bm25", "hybrid_rrf"],
)
def test_real_retrieval_document_scope(router, strategy):
    result = router.search(
        MultimodalRAGRequest(
            query="transformer architecture",
            document_ids=[DOC_A],
            visual_strategy=strategy,
            visual_top_k=3,
            visual_score_threshold=0.1,
        )
    )

    assert result.total_results > 0

    assert all(
        hit.asset.document_id == DOC_A
        for hit in result.results
    )

    ids = [hit.asset.asset_id for hit in result.results]

    assert len(ids) == len(set(ids))

    assert [hit.rank for hit in result.results] == list(
        range(1, len(ids) + 1)
    )


@pytest.mark.parametrize(
    "strategy",
    ["dense", "bm25", "hybrid_rrf"],
)
def test_real_retrieval_visual_type_filter(
    router,
    strategy,
):
    result = router.search(
        MultimodalRAGRequest(
            query="translation accuracy",
            document_ids=[DOC_A],
            visual_types=[VisualType.TABLE],
            visual_strategy=strategy,
            visual_top_k=3,
            visual_score_threshold=0.1,
        )
    )

    assert result.total_results == 1
    assert result.results[0].asset.visual_type == (
        VisualType.TABLE
    )


@pytest.mark.parametrize(
    "strategy",
    ["dense", "bm25", "hybrid_rrf"],
)
def test_unknown_document_returns_no_results(
    router,
    strategy,
):
    result = router.search(
        MultimodalRAGRequest(
            query="transformer",
            document_ids=["f" * 64],
            visual_strategy=strategy,
        )
    )

    assert result.total_results == 0
    assert result.results == []


def test_hybrid_shared_parent_provenance(router):
    result = router.search(
        MultimodalRAGRequest(
            query="transformer architecture",
            document_ids=[DOC_A],
            visual_strategy="hybrid_rrf",
            visual_top_k=3,
            visual_score_threshold=0.1,
        )
    )

    first = result.results[0]

    assert first.asset.asset_id == f"{1:064x}"
    assert first.dense_hit is not None
    assert first.sparse_hit is not None

    expected = (
        1 / (60 + first.dense_hit.rank)
        + 1 / (60 + first.sparse_hit.rank)
    )

    assert first.rrf_score == pytest.approx(expected)
    assert first.score == pytest.approx(expected)


def test_hybrid_repeatability(router):
    request = MultimodalRAGRequest(
        query="transformer architecture",
        document_ids=[DOC_A],
        visual_strategy="hybrid_rrf",
        visual_score_threshold=0.1,
    )

    first = router.search(request)
    second = router.search(request)

    assert first.results == second.results


def test_hybrid_final_result_limit(router):
    result = router.search(
        MultimodalRAGRequest(
            query="transformer architecture",
            document_ids=[DOC_A],
            visual_strategy="hybrid_rrf",
            visual_top_k=1,
            visual_score_threshold=0.1,
        )
    )

    assert result.total_results == 1
    assert result.total_candidates >= 1
