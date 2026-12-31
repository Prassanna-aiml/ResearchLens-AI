import pytest
from pydantic import ValidationError

from app.models.visual_retrieval import (
    EmbeddedVisualRepresentation,
    VisualChildHit,
    VisualEmbeddingResult,
    VisualFusedParentHit,
    VisualHybridSearchRequest,
    VisualHybridSearchResponse,
    VisualIndexingResult,
    VisualParentHit,
    VisualRepresentation,
    VisualRepresentationResult,
    VisualSearchRequest,
    VisualSearchResponse,
)


@pytest.fixture
def representation(visual_child_factory):
    return visual_child_factory().representation


@pytest.fixture
def representation_data(representation):
    return {
        "document_id": representation.asset.document_id,
        "filename": representation.asset.filename,
        "total_assets": 1,
        "total_representations": 1,
        "max_tokens": 220,
        "representations": [representation.model_dump()],
    }


@pytest.fixture
def parent(
    visual_asset_factory,
    visual_parent_factory,
):
    return visual_parent_factory(
        visual_asset_factory()
    )


@pytest.fixture
def fused_parent(parent):
    return VisualFusedParentHit(
        asset=parent.asset,
        dense_hit=parent,
        dense_contribution=1 / 61,
        sparse_contribution=0,
        rrf_score=1 / 61,
        fused_rank=1,
    )


@pytest.fixture
def search_response_data(parent):
    return {
        "query": "Transformer architecture",
        "retrieval_method": "visual_dense",
        "top_k": 5,
        "total_child_hits": 1,
        "total_parent_candidates": 1,
        "total_results": 1,
        "retrieval_time_ms": 10.0,
        "results": [parent.model_dump()],
    }


@pytest.fixture
def hybrid_response_data(fused_parent):
    return {
        "query": "Transformer architecture",
        "top_k": 5,
        "rrf_k": 60,
        "dense_child_hits": 1,
        "sparse_child_hits": 0,
        "dense_parent_results": 1,
        "sparse_parent_results": 0,
        "shared_parents": 0,
        "total_parent_candidates": 1,
        "total_results": 1,
        "dense_time_ms": 5.0,
        "sparse_time_ms": 3.0,
        "fusion_time_ms": 0.1,
        "retrieval_time_ms": 6.0,
        "results": [fused_parent.model_dump()],
    }


# -------------------------------------------------
# Visual representation validation
# -------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("representation_id", "invalid"),
        ("representation_type", "invalid"),
        ("segment_index", -1),
        ("text", ""),
        ("text", "   "),
        ("text", "\n\t"),
        ("token_count", 0),
        ("token_count", -1),
    ],
)
def test_invalid_representation(
    representation,
    field,
    value,
):
    data = representation.model_dump()
    data[field] = value

    with pytest.raises(ValidationError):
        VisualRepresentation.model_validate(data)


def test_representation_round_trip(representation):
    assert VisualRepresentation.model_validate_json(
        representation.model_dump_json()
    ) == representation


def test_valid_representation_result(
    representation_data,
):
    result = VisualRepresentationResult.model_validate(
        representation_data
    )

    assert result.total_assets == 1
    assert result.total_representations == 1


@pytest.mark.parametrize(
    "field,value,message",
    [
        (
            "total_representations",
            2,
            "Representation count mismatch",
        ),
        (
            "document_id",
            "different-document",
            "Representation document ID mismatch",
        ),
        (
            "filename",
            "different.pdf",
            "Representation filename mismatch",
        ),
        (
            "max_tokens",
            1,
            "Representation exceeds token budget",
        ),
        (
            "total_assets",
            2,
            "Parent asset count mismatch",
        ),
    ],
)
def test_representation_result_mismatch(
    representation_data,
    field,
    value,
    message,
):
    representation_data[field] = value

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        VisualRepresentationResult.model_validate(
            representation_data
        )


def test_duplicate_representation_id(
    representation_data,
):
    representation_data["representations"] *= 2
    representation_data["total_representations"] = 2

    with pytest.raises(
        ValidationError,
        match="Duplicate representation ID",
    ):
        VisualRepresentationResult.model_validate(
            representation_data
        )


def test_inconsistent_parent_metadata(
    representation_data,
    visual_asset_factory,
    visual_child_factory,
):
    changed_asset = visual_asset_factory(
        caption="Different scientific caption"
    )

    second = visual_child_factory(
        asset=changed_asset,
        segment_index=1,
    ).representation

    representation_data["representations"].append(
        second.model_dump()
    )

    representation_data["total_representations"] = 2

    with pytest.raises(
        ValidationError,
        match="Inconsistent parent asset metadata",
    ):
        VisualRepresentationResult.model_validate(
            representation_data
        )


def test_duplicate_parent_segment(
    representation_data,
    visual_child_factory,
):
    second = visual_child_factory(
        segment_index=0,
        text="Different representation text",
    ).representation

    representation_data["representations"].append(
        second.model_dump()
    )

    representation_data["total_representations"] = 2

    with pytest.raises(
        ValidationError,
        match="Duplicate parent segment index",
    ):
        VisualRepresentationResult.model_validate(
            representation_data
        )


@pytest.mark.parametrize("segment_index", [1, 2, 5])
def test_noncontiguous_parent_segments(
    representation_data,
    segment_index,
):
    representation_data["representations"][0][
        "segment_index"
    ] = segment_index

    with pytest.raises(
        ValidationError,
        match="Parent segment indices must be contiguous",
    ):
        VisualRepresentationResult.model_validate(
            representation_data
        )


def test_multiple_valid_parent_assets(
    representation_data,
    visual_asset_factory,
    visual_child_factory,
):
    second = visual_child_factory(
        asset=visual_asset_factory(number=2)
    ).representation

    representation_data["representations"].append(
        second.model_dump()
    )

    representation_data["total_assets"] = 2
    representation_data["total_representations"] = 2

    result = VisualRepresentationResult.model_validate(
        representation_data
    )

    assert result.total_assets == 2


# -------------------------------------------------
# Embedding validation
# -------------------------------------------------


@pytest.mark.parametrize(
    "embedding",
    [
        [],
        [float("nan")],
        [float("inf")],
        [float("-inf")],
    ],
)
def test_invalid_embedded_representation(
    representation,
    embedding,
):
    data = representation.model_dump()
    data["embedding"] = embedding

    with pytest.raises(ValidationError):
        EmbeddedVisualRepresentation.model_validate(
            data
        )


def test_embedding_result_revalidates_identity(
    representation,
):
    embedded = EmbeddedVisualRepresentation(
        **representation.model_dump(),
        embedding=[1.0, 0.0],
    )

    with pytest.raises(
        ValidationError,
        match="Representation document ID mismatch",
    ):
        VisualEmbeddingResult(
            document_id="different-document",
            filename=representation.asset.filename,
            model_name="test-model",
            embedding_dimension=2,
            total_assets=1,
            total_embeddings=1,
            max_tokens=220,
            embeddings=[embedded],
        )


# -------------------------------------------------
# Search request validation
# -------------------------------------------------


def test_query_whitespace_normalized():
    request = VisualSearchRequest(
        query="  Transformer architecture  "
    )

    assert request.query == "Transformer architecture"


@pytest.mark.parametrize(
    "overrides,message",
    [
        (
            {"query": "   "},
            "Visual search query cannot be blank",
        ),
        (
            {"document_ids": ["valid", " "]},
            "Document IDs cannot be blank",
        ),
        (
            {"top_k": 10, "candidate_top_k": 5},
            "Candidate pool must be at least top_k",
        ),
    ],
)
def test_invalid_search_request(
    overrides,
    message,
):
    data = {"query": "Transformer"}
    data.update(overrides)

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        VisualSearchRequest(**data)


@pytest.mark.parametrize(
    "overrides",
    [
        {"query": ""},
        {"query": "x" * 2001},
        {"document_ids": ["paper"] * 101},
        {"visual_types": ["invalid"]},
        {"top_k": 0},
        {"top_k": 21},
        {"candidate_top_k": 0},
        {"candidate_top_k": 201},
        {"score_threshold": -1.1},
        {"score_threshold": 1.1},
        {"score_threshold": float("nan")},
    ],
)
def test_search_request_field_constraints(
    overrides,
):
    data = {"query": "Transformer"}
    data.update(overrides)

    with pytest.raises(ValidationError):
        VisualSearchRequest(**data)


def test_equal_search_candidate_limit():
    request = VisualSearchRequest(
        query="Transformer",
        top_k=5,
        candidate_top_k=5,
    )

    assert request.top_k == request.candidate_top_k


# -------------------------------------------------
# Child and parent hit validation
# -------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("point_id", ""),
        ("rank", 0),
        ("rank", -1),
        ("score", float("nan")),
        ("score", float("inf")),
        ("score", float("-inf")),
    ],
)
def test_invalid_child_hit(
    visual_child_factory,
    field,
    value,
):
    data = visual_child_factory().model_dump()
    data[field] = value

    with pytest.raises(ValidationError):
        VisualChildHit.model_validate(data)


def test_child_parent_mismatch(
    parent,
    visual_asset_factory,
    visual_child_factory,
):
    data = parent.model_dump()

    different_child = visual_child_factory(
        asset=visual_asset_factory(number=2)
    )

    data["matched_children"] = [
        different_child.model_dump()
    ]

    with pytest.raises(
        ValidationError,
        match="Visual child parent mismatch",
    ):
        VisualParentHit.model_validate(data)


def test_best_child_missing(
    parent,
    visual_child_factory,
):
    data = parent.model_dump()

    different_child = visual_child_factory(
        asset=parent.asset,
        point_id="different-point",
    )

    data["matched_children"] = [
        different_child.model_dump()
    ]

    with pytest.raises(
        ValidationError,
        match="Best child is missing",
    ):
        VisualParentHit.model_validate(data)


def test_parent_score_mismatch(parent):
    data = parent.model_dump()
    data["score"] = parent.score + 1

    with pytest.raises(
        ValidationError,
        match="Parent score mismatch",
    ):
        VisualParentHit.model_validate(data)


def test_empty_matched_children(parent):
    data = parent.model_dump()
    data["matched_children"] = []

    with pytest.raises(ValidationError):
        VisualParentHit.model_validate(data)


# -------------------------------------------------
# Search response validation
# -------------------------------------------------


def test_valid_search_response(search_response_data):
    response = VisualSearchResponse.model_validate(
        search_response_data
    )

    assert response.total_results == 1
    assert len(response.results) == 1


def test_empty_search_response(search_response_data):
    search_response_data.update(
        total_child_hits=0,
        total_parent_candidates=0,
        total_results=0,
        results=[],
    )

    response = VisualSearchResponse.model_validate(
        search_response_data
    )

    assert response.results == []


def test_search_result_count_mismatch(
    search_response_data,
):
    search_response_data["total_results"] = 0

    with pytest.raises(
        ValidationError,
        match="Visual result count mismatch",
    ):
        VisualSearchResponse.model_validate(
            search_response_data
        )


def test_search_result_limit_exceeded(
    search_response_data,
):
    search_response_data.update(
        top_k=1,
        total_results=2,
        total_child_hits=2,
        total_parent_candidates=2,
    )

    search_response_data["results"] *= 2

    with pytest.raises(
        ValidationError,
        match="Visual result limit exceeded",
    ):
        VisualSearchResponse.model_validate(
            search_response_data
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"total_parent_candidates": 0},
        {"total_child_hits": 0},
        {"total_parent_candidates": 2},
    ],
)
def test_invalid_search_counts(
    search_response_data,
    overrides,
):
    search_response_data.update(overrides)

    with pytest.raises(
        ValidationError,
        match="Invalid visual retrieval counts",
    ):
        VisualSearchResponse.model_validate(
            search_response_data
        )


def test_duplicate_search_parents(
    search_response_data,
):
    search_response_data.update(
        total_results=2,
        total_parent_candidates=2,
        total_child_hits=2,
    )

    search_response_data["results"] *= 2

    with pytest.raises(
        ValidationError,
        match="Duplicate visual parents",
    ):
        VisualSearchResponse.model_validate(
            search_response_data
        )


# -------------------------------------------------
# Hybrid request validation
# -------------------------------------------------


def test_default_hybrid_request():
    request = VisualHybridSearchRequest(
        query="Transformer"
    )

    assert request.rrf_k == 60
    assert request.parent_candidate_top_k == 20
    assert request.candidate_top_k == 40


def test_invalid_parent_candidate_pool():
    with pytest.raises(
        ValidationError,
        match="Parent candidate pool must be at least top_k",
    ):
        VisualHybridSearchRequest(
            query="Transformer",
            top_k=10,
            parent_candidate_top_k=5,
        )


def test_invalid_child_candidate_pool():
    with pytest.raises(
        ValidationError,
        match="Child candidate pool must be at least",
    ):
        VisualHybridSearchRequest(
            query="Transformer",
            top_k=5,
            candidate_top_k=10,
            parent_candidate_top_k=20,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"parent_candidate_top_k": 0},
        {"parent_candidate_top_k": 21},
        {"rrf_k": 0},
        {"rrf_k": 1001},
    ],
)
def test_hybrid_request_field_constraints(
    overrides,
):
    with pytest.raises(ValidationError):
        VisualHybridSearchRequest(
            query="Transformer",
            **overrides,
        )


def test_equal_hybrid_candidate_limits():
    request = VisualHybridSearchRequest(
        query="Transformer",
        top_k=5,
        candidate_top_k=5,
        parent_candidate_top_k=5,
    )

    assert request.top_k == request.candidate_top_k
    assert request.top_k == request.parent_candidate_top_k


# -------------------------------------------------
# Fused parent validation
# -------------------------------------------------


@pytest.mark.parametrize(
    "overrides,message",
    [
        (
            {"dense_hit": None},
            "At least one retrieval hit is required",
        ),
        (
            {"sparse_contribution": 0.01},
            "Missing hit must contribute zero",
        ),
        (
            {"dense_contribution": 0},
            "Retrieved hit must contribute positively",
        ),
        (
            {"rrf_score": 0.5},
            "Invalid combined RRF score",
        ),
    ],
)
def test_invalid_fused_parent(
    fused_parent,
    overrides,
    message,
):
    data = fused_parent.model_dump()
    data.update(overrides)

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        VisualFusedParentHit.model_validate(data)


def test_fused_parent_metadata_mismatch(
    fused_parent,
    visual_asset_factory,
):
    data = fused_parent.model_dump()

    data["asset"] = visual_asset_factory(
        number=2
    ).model_dump()

    with pytest.raises(
        ValidationError,
        match="Fused parent metadata mismatch",
    ):
        VisualFusedParentHit.model_validate(data)


def test_valid_sparse_only_fusion(parent):
    result = VisualFusedParentHit(
        asset=parent.asset,
        sparse_hit=parent,
        dense_contribution=0,
        sparse_contribution=1 / 61,
        rrf_score=1 / 61,
        fused_rank=1,
    )

    assert result.dense_hit is None
    assert result.sparse_hit == parent


def test_valid_shared_parent_fusion(parent):
    result = VisualFusedParentHit(
        asset=parent.asset,
        dense_hit=parent,
        sparse_hit=parent,
        dense_contribution=1 / 61,
        sparse_contribution=1 / 61,
        rrf_score=2 / 61,
        fused_rank=1,
    )

    assert result.rrf_score == pytest.approx(2 / 61)


# -------------------------------------------------
# Hybrid response validation
# -------------------------------------------------


def test_valid_hybrid_response(
    hybrid_response_data,
):
    result = VisualHybridSearchResponse.model_validate(
        hybrid_response_data
    )

    assert result.total_results == 1
    assert result.retrieval_method == "visual_hybrid_rrf"


def test_empty_hybrid_response(
    hybrid_response_data,
):
    hybrid_response_data.update(
        dense_child_hits=0,
        dense_parent_results=0,
        total_parent_candidates=0,
        total_results=0,
        results=[],
    )

    result = VisualHybridSearchResponse.model_validate(
        hybrid_response_data
    )

    assert result.results == []


@pytest.mark.parametrize(
    "overrides,message",
    [
        (
            {"total_results": 0},
            "Fused result count mismatch",
        ),
        (
            {"total_parent_candidates": 0},
            "Invalid fused candidate count",
        ),
        (
            {"shared_parents": 1},
            "Invalid shared parent count",
        ),
        (
            {"total_parent_candidates": 2},
            "Invalid parent union count",
        ),
    ],
)
def test_invalid_hybrid_response_counts(
    hybrid_response_data,
    overrides,
    message,
):
    hybrid_response_data.update(overrides)

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        VisualHybridSearchResponse.model_validate(
            hybrid_response_data
        )


def test_fused_result_limit_exceeded(
    hybrid_response_data,
):
    hybrid_response_data.update(
        top_k=1,
        total_results=2,
        total_parent_candidates=2,
        dense_parent_results=2,
        dense_child_hits=2,
    )

    hybrid_response_data["results"] *= 2

    with pytest.raises(
        ValidationError,
        match="Fused result limit exceeded",
    ):
        VisualHybridSearchResponse.model_validate(
            hybrid_response_data
        )


def test_duplicate_fused_parents(
    hybrid_response_data,
):
    hybrid_response_data.update(
        total_results=2,
        total_parent_candidates=2,
        dense_parent_results=2,
        dense_child_hits=2,
    )

    hybrid_response_data["results"] *= 2

    with pytest.raises(
        ValidationError,
        match="Duplicate fused visual parents",
    ):
        VisualHybridSearchResponse.model_validate(
            hybrid_response_data
        )


def test_invalid_fused_ranking_sequence(
    hybrid_response_data,
):
    hybrid_response_data["results"][0][
        "fused_rank"
    ] = 2

    with pytest.raises(
        ValidationError,
        match="Invalid fused ranking sequence",
    ):
        VisualHybridSearchResponse.model_validate(
            hybrid_response_data
        )


def test_valid_shared_parent_union(
    hybrid_response_data,
    parent,
):
    hybrid_response_data.update(
        sparse_child_hits=1,
        sparse_parent_results=1,
        shared_parents=1,
    )

    hybrid_response_data["results"][0].update(
        sparse_hit=parent.model_dump(),
        sparse_contribution=1 / 61,
        rrf_score=2 / 61,
    )

    response = VisualHybridSearchResponse.model_validate(
        hybrid_response_data
    )

    assert response.total_parent_candidates == 1
    assert response.shared_parents == 1


def test_hybrid_response_json_round_trip(
    hybrid_response_data,
):
    original = VisualHybridSearchResponse.model_validate(
        hybrid_response_data
    )

    restored = VisualHybridSearchResponse.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


# -------------------------------------------------
# Indexing result field validation
# -------------------------------------------------


@pytest.fixture
def indexing_data():
    return {
        "document_id": "d" * 64,
        "filename": "research.pdf",
        "collection_name": "test_visuals",
        "total_assets": 1,
        "total_indexed": 3,
        "stale_points_removed": 0,
        "embedding_dimension": 384,
        "indexing_time_ms": 10.0,
    }


def test_valid_indexing_result(indexing_data):
    result = VisualIndexingResult(**indexing_data)

    assert result.status == "indexed"
    assert result.total_indexed == 3


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_id", ""),
        ("filename", ""),
        ("collection_name", ""),
        ("total_assets", -1),
        ("total_indexed", -1),
        ("stale_points_removed", -1),
        ("embedding_dimension", 0),
        ("indexing_time_ms", -1),
        ("indexing_time_ms", float("nan")),
        ("indexing_time_ms", float("inf")),
    ],
)
def test_invalid_indexing_result(
    indexing_data,
    field,
    value,
):
    indexing_data[field] = value

    with pytest.raises(ValidationError):
        VisualIndexingResult(**indexing_data)
