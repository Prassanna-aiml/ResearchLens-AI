from threading import Lock
from time import sleep
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.comparison.paper_retrieval import (
    ComparisonRetrievalError,
    ComparisonRetrievalResult,
    IndependentPaperRetriever,
    PaperRetrievalResult,
)
from app.comparison.query_planner import ComparisonQueryPlanner
from app.models.comparison import (
    ComparisonDimension,
    ComparisonRequest,
)
from app.models.retrieval import (
    RetrievalProvenance,
    RetrievedChunk,
    SearchResponse,
)

PAPER_A = "a" * 64
PAPER_B = "b" * 64
PAPER_C = "c" * 64


@pytest.fixture
def request_data():
    return ComparisonRequest(
        query="Compare attention mechanisms.",
        document_ids=[PAPER_A, PAPER_B],
        dimensions=[
            ComparisonDimension.ARCHITECTURE,
            ComparisonDimension.METHODOLOGY,
        ],
        top_k_per_paper=3,
    )


def make_chunk(document_id, index=0):
    return RetrievedChunk(
        point_id=f"{document_id}-point-{index}",
        chunk_id=f"{document_id}-chunk-{index}",
        document_id=document_id,
        filename=f"{document_id[0]}.pdf",
        page_number=index + 1,
        chunk_index=index,
        text=f"Research evidence number {index}.",
        score=0.85,
        citation=f"{document_id[0]}.pdf, p. {index + 1}",
        provenance=RetrievalProvenance(
            dense_rank=index + 1,
            dense_score=0.85,
        ),
    )


def make_response(request, chunks=None):
    if chunks is None:
        chunks = [make_chunk(request.document_ids[0])]

    return SearchResponse(
        query=request.query,
        total_results=len(chunks),
        top_k=request.top_k,
        score_threshold=request.score_threshold,
        retrieval_time_ms=10.0,
        results=chunks,
    )


@pytest.fixture
def router():
    service = Mock()
    service.search.side_effect = make_response
    return service


@pytest.fixture
def retriever(router):
    return IndependentPaperRetriever(
        retrieval_router=router,
    )


@pytest.fixture
def result(retriever, request_data):
    return retriever.retrieve(request_data)


def test_default_configuration():
    service = IndependentPaperRetriever()
    assert service.max_workers == 2
    assert service.retrieval_router is not None
    assert service.query_planner is not None


@pytest.mark.parametrize("workers", [1, 2, 3, 4])
def test_valid_worker_counts(workers):
    service = IndependentPaperRetriever(max_workers=workers)
    assert service.max_workers == workers


@pytest.mark.parametrize(
    "workers",
    [0, -1, 5, 100, True, False, 1.5, "2", None],
)
def test_invalid_worker_counts(workers):
    with pytest.raises(ValueError):
        IndependentPaperRetriever(max_workers=workers)


def test_expected_operation_count(result, router):
    assert result.total_operations == 4
    assert router.search.call_count == 4


def test_requested_paper_order(result):
    assert [item.document_id for item in result.results] == [
        PAPER_A,
        PAPER_A,
        PAPER_B,
        PAPER_B,
    ]


def test_requested_dimension_order(result):
    assert [item.dimension for item in result.results] == [
        ComparisonDimension.ARCHITECTURE,
        ComparisonDimension.METHODOLOGY,
        ComparisonDimension.ARCHITECTURE,
        ComparisonDimension.METHODOLOGY,
    ]


def test_independent_document_filters(retriever, request_data, router):
    retriever.retrieve(request_data)

    for call in router.search.call_args_list:
        request = call.args[0]

        assert len(request.document_ids) == 1
        assert request.document_ids[0] in [
            PAPER_A,
            PAPER_B,
        ]


@pytest.mark.parametrize(
    "strategy",
    ["semantic", "hybrid_rrf", "reranked"],
)
def test_strategy_forwarded(retriever, request_data, router, strategy):
    request_data.retrieval_strategy = strategy

    result = retriever.retrieve(request_data)

    assert result.retrieval_strategy == strategy

    for call in router.search.call_args_list:
        assert call.args[0].retrieval_strategy == strategy


def test_parameters_forwarded(retriever, request_data, router):
    request_data.top_k_per_paper = 7
    request_data.score_threshold = 0.45

    retriever.retrieve(request_data)

    for call in router.search.call_args_list:
        request = call.args[0]
        assert request.top_k == 7
        assert request.score_threshold == 0.45


def test_query_plan_forwarded(retriever, request_data, router):
    plan = ComparisonQueryPlanner().plan(request_data)

    retriever.retrieve(request_data, plan)

    expected = {item.query for item in plan.queries}

    actual = {call.args[0].query for call in router.search.call_args_list}

    assert actual == expected


def test_raw_and_unique_chunk_counts(result):
    assert result.total_retrieved_chunks == 4
    assert result.total_unique_chunks == 2


def test_paper_result_lookup(result):
    items = result.results_for_paper(PAPER_A)

    assert len(items) == 2
    assert all(item.document_id == PAPER_A for item in items)


def test_unknown_paper_lookup(result):
    with pytest.raises(ValueError):
        result.results_for_paper(PAPER_C)


def test_dimension_result_lookup(result):
    items = result.results_for_dimension(ComparisonDimension.ARCHITECTURE)

    assert len(items) == 2

    assert [item.document_id for item in items] == [PAPER_A, PAPER_B]


def test_unknown_dimension_lookup(result):
    with pytest.raises(ValueError):
        result.results_for_dimension(ComparisonDimension.RESEARCH_GAPS)


def test_provenance_preserved(result):
    chunk = result.results[0].chunks[0]

    assert chunk.provenance.dense_rank == 1
    assert chunk.provenance.dense_score == 0.85


def test_retrieval_timing(result):
    assert result.retrieval_time_ms >= 0

    assert all(item.retrieval_time_ms == 10 for item in result.results)


def test_empty_evidence(retriever, request_data, router):
    router.search.side_effect = lambda request: make_response(request, [])

    result = retriever.retrieve(request_data)

    assert result.total_operations == 4
    assert result.total_retrieved_chunks == 0
    assert result.total_unique_chunks == 0


def test_one_paper_without_evidence(retriever, request_data, router):
    def search(request):
        if request.document_ids == [PAPER_B]:
            return make_response(request, [])

        return make_response(request)

    router.search.side_effect = search

    result = retriever.retrieve(request_data)

    assert all(item.retrieved_chunks == 0 for item in result.results_for_paper(PAPER_B))

    assert result.total_retrieved_chunks == 2


def test_cross_document_evidence_rejected(retriever, request_data, router):
    router.search.side_effect = lambda request: make_response(
        request,
        [make_chunk(PAPER_C)],
    )

    with pytest.raises(
        ComparisonRetrievalError,
        match="Cross-document",
    ):
        retriever.retrieve(request_data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("query", "Incorrect query"),
        ("top_k", 9),
        ("score_threshold", 0.99),
        ("total_results", 99),
    ],
)
def test_invalid_response_metadata(retriever, request_data, router, field, value):
    def search(request):
        return make_response(request).model_copy(update={field: value})

    router.search.side_effect = search

    with pytest.raises(ComparisonRetrievalError):
        retriever.retrieve(request_data)


def test_excessive_results_rejected(retriever, request_data, router):
    def search(request):
        chunks = [
            make_chunk(request.document_ids[0], index)
            for index in range(request.top_k + 1)
        ]
        return make_response(request, chunks)

    router.search.side_effect = search

    with pytest.raises(
        ComparisonRetrievalError,
        match="exceeds",
    ):
        retriever.retrieve(request_data)


def test_infrastructure_failure_propagates(retriever, request_data, router):
    router.search.side_effect = RuntimeError("Qdrant unavailable")

    with pytest.raises(
        RuntimeError,
        match="Qdrant unavailable",
    ):
        retriever.retrieve(request_data)


def test_mismatched_plan_question(retriever, request_data, router):
    plan = ComparisonQueryPlanner().plan(request_data)

    plan.original_query = "Different question."

    with pytest.raises(ValueError, match="question"):
        retriever.retrieve(request_data, plan)

    router.search.assert_not_called()


def test_mismatched_plan_dimensions(retriever, request_data, router):
    plan = ComparisonQueryPlanner().plan(request_data)

    plan.queries.reverse()

    with pytest.raises(ValueError, match="dimensions"):
        retriever.retrieve(request_data, plan)

    router.search.assert_not_called()


def test_outside_paper_scope(retriever, request_data):
    plan = ComparisonQueryPlanner().plan(request_data)

    with pytest.raises(ValueError, match="scope"):
        retriever.retrieve_one(
            request_data,
            PAPER_C,
            plan.queries[0],
        )


def test_outside_dimension_scope(retriever, request_data):
    planned_query = ComparisonQueryPlanner().build_query(
        request_data.query,
        ComparisonDimension.RESEARCH_GAPS,
    )

    with pytest.raises(ValueError, match="scope"):
        retriever.retrieve_one(
            request_data,
            PAPER_A,
            planned_query,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_id", PAPER_C),
        ("text", "   "),
        ("score", float("nan")),
        ("score", float("inf")),
        ("score", float("-inf")),
    ],
)
def test_invalid_chunk_rejected(result, field, value):
    item = result.results[0]

    chunk = item.chunks[0].model_copy(update={field: value})

    data = item.model_dump()
    data["chunks"] = [chunk]

    with pytest.raises(ValidationError):
        PaperRetrievalResult.model_validate(data)


@pytest.mark.parametrize(
    "field",
    ["point_id", "chunk_id"],
)
def test_duplicate_chunk_identifiers(result, field):
    item = result.results[0]

    first = item.chunks[0]

    second = make_chunk(PAPER_A, 1).model_copy(update={field: getattr(first, field)})

    data = item.model_dump()
    data["chunks"] = [first, second]

    with pytest.raises(ValidationError, match="Duplicate"):
        PaperRetrievalResult.model_validate(data)


def test_result_chunk_limit(result):
    data = result.results[0].model_dump()

    data["top_k"] = 1
    data["chunks"] = [
        make_chunk(PAPER_A, 0),
        make_chunk(PAPER_A, 1),
    ]

    with pytest.raises(ValidationError):
        PaperRetrievalResult.model_validate(data)


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf")],
)
def test_invalid_duration(result, duration):
    data = result.results[0].model_dump()
    data["retrieval_time_ms"] = duration

    with pytest.raises(ValidationError):
        PaperRetrievalResult.model_validate(data)


def test_missing_result_rejected(result):
    data = result.model_dump()
    data["results"].pop()

    with pytest.raises(ValidationError):
        ComparisonRetrievalResult.model_validate(data)


def test_duplicate_result_rejected(result):
    data = result.model_dump()
    data["results"][1] = data["results"][0]

    with pytest.raises(ValidationError):
        ComparisonRetrievalResult.model_validate(data)


def test_reordered_results_rejected(result):
    data = result.model_dump()
    data["results"].reverse()

    with pytest.raises(ValidationError):
        ComparisonRetrievalResult.model_validate(data)


def test_duplicate_paper_ids_rejected(result):
    data = result.model_dump()
    data["document_ids"] = [PAPER_A, PAPER_A]

    with pytest.raises(ValidationError):
        ComparisonRetrievalResult.model_validate(data)


def test_duplicate_dimensions_rejected(result):
    data = result.model_dump()
    data["dimensions"] = [
        ComparisonDimension.ARCHITECTURE,
        ComparisonDimension.ARCHITECTURE,
    ]

    with pytest.raises(ValidationError):
        ComparisonRetrievalResult.model_validate(data)


def test_inconsistent_strategy_rejected(result):
    data = result.model_dump()
    data["results"][0]["retrieval_strategy"] = "semantic"

    with pytest.raises(ValidationError):
        ComparisonRetrievalResult.model_validate(data)


def test_maximum_comparison_workload(retriever):
    request = ComparisonRequest(
        query="Compare all selected research papers.",
        document_ids=[character * 64 for character in "abcde"],
        dimensions=list(ComparisonDimension),
        top_k_per_paper=10,
    )

    result = retriever.retrieve(request)

    assert result.total_operations == 40
    assert len(result.document_ids) == 5
    assert len(result.dimensions) == 8


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_bounded_concurrency(request_data, router, workers):
    lock = Lock()
    active = 0
    peak = 0

    def search(request):
        nonlocal active, peak

        with lock:
            active += 1
            peak = max(peak, active)

        try:
            sleep(0.02)
            return make_response(request)
        finally:
            with lock:
                active -= 1

    router.search.side_effect = search

    service = IndependentPaperRetriever(
        retrieval_router=router,
        max_workers=workers,
    )

    result = service.retrieve(request_data)

    assert result.total_operations == 4
    assert 1 <= peak <= workers
    assert active == 0


def test_completion_order_does_not_change_output(request_data, router):
    def search(request):
        if request.document_ids == [PAPER_A]:
            sleep(0.02)

        return make_response(request)

    router.search.side_effect = search

    service = IndependentPaperRetriever(
        retrieval_router=router,
        max_workers=4,
    )

    result = service.retrieve(request_data)

    assert [item.document_id for item in result.results] == [
        PAPER_A,
        PAPER_A,
        PAPER_B,
        PAPER_B,
    ]


def test_json_serialization(result):
    payload = result.model_dump(mode="json")

    assert payload["retrieval_strategy"] == "reranked"

    assert payload["results"][0]["dimension"] == "architecture"

    restored = ComparisonRetrievalResult.model_validate(payload)

    assert restored == result
