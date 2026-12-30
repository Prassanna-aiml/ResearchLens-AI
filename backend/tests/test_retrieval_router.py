from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.core.config import settings
from app.models.rag import LLMResult, RAGRequest
from app.models.retrieval import (
    FusedCandidate,
    FusedSearchRequest,
    FusedSearchResponse,
    RerankedCandidate,
    RerankedSearchRequest,
    RerankedSearchResponse,
    RetrievedChunk,
    SearchRequest,
    SearchResponse,
)
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.retrieval_router import RetrievalRouter
from app.services.rag_service import RAGService


@pytest.fixture
def chunk():
    return RetrievedChunk(
        point_id="point-1",
        chunk_id="chunk-1",
        document_id="doc-1",
        filename="transformer.pdf",
        page_number=6,
        chunk_index=0,
        text="Positional encoding represents token positions.",
        score=0.85,
        citation="transformer.pdf, p. 6",
    )


@pytest.fixture
def fused_candidate(chunk):
    return FusedCandidate(
        chunk=chunk,
        dense_rank=2,
        dense_score=0.85,
        sparse_rank=1,
        sparse_score=4.5,
        dense_contribution=1 / 62,
        sparse_contribution=1 / 61,
        rrf_score=(1 / 62) + (1 / 61),
        fused_rank=1,
    )


@pytest.fixture
def reranked_candidate(fused_candidate):
    return RerankedCandidate(
        **fused_candidate.model_dump(),
        reranker_score=8.5,
        reranked_rank=1,
    )


@pytest.fixture
def services(chunk, fused_candidate, reranked_candidate):
    semantic = Mock()
    fused = Mock()
    reranked = Mock()

    semantic.search.return_value = SearchResponse(
        query="Explain positional encoding.",
        total_results=1,
        top_k=5,
        score_threshold=0.3,
        retrieval_time_ms=100,
        results=[chunk],
    )

    fused.search.return_value = FusedSearchResponse(
        query="Explain positional encoding.",
        top_k=5,
        rrf_k=60,
        dense_results=1,
        sparse_results=1,
        total_candidates=1,
        duplicate_candidates=1,
        total_results=1,
        dense_time_ms=100,
        sparse_time_ms=80,
        hybrid_time_ms=110,
        fusion_time_ms=0.2,
        retrieval_time_ms=111,
        results=[fused_candidate],
    )

    reranked.search.return_value = RerankedSearchResponse(
        query="Explain positional encoding.",
        top_k=5,
        candidate_top_k=20,
        rrf_k=60,
        dense_results=1,
        sparse_results=1,
        total_candidates=1,
        duplicate_candidates=1,
        reranked_candidates=1,
        total_results=1,
        dense_time_ms=100,
        sparse_time_ms=80,
        hybrid_time_ms=110,
        fusion_time_ms=0.2,
        fused_retrieval_time_ms=111,
        reranking_time_ms=10,
        retrieval_time_ms=121,
        reranker_model=settings.RERANKER_MODEL,
        results=[reranked_candidate],
    )

    return semantic, fused, reranked


@pytest.fixture
def router(services):
    semantic, fused, reranked = services

    return RetrievalRouter(
        semantic_service=semantic,
        fused_service=fused,
        reranked_service=reranked,
    )


def make_request(strategy="semantic", **kwargs):
    return RAGRequest(
        query="Explain positional encoding.",
        retrieval_strategy=strategy,
        **kwargs,
    )


def test_default_strategy():
    assert RAGRequest(query="Attention").retrieval_strategy == "semantic"


@pytest.mark.parametrize(
    "strategy",
    ["semantic", "hybrid_rrf", "reranked"],
)
def test_valid_strategies(strategy):
    assert make_request(strategy).retrieval_strategy == strategy


@pytest.mark.parametrize(
    "strategy",
    ["unknown", "bm25", "invalid"],
)
def test_invalid_strategies(strategy):
    with pytest.raises(ValidationError):
        make_request(strategy)


def test_lazy_initialization():
    router = RetrievalRouter()

    assert router._semantic_service is None
    assert router._fused_service is None
    assert router._reranked_service is None


@pytest.mark.parametrize(
    "strategy,index",
    [
        ("semantic", 0),
        ("hybrid_rrf", 1),
        ("reranked", 2),
    ],
)
def test_correct_strategy_selected(
    router, services, strategy, index
):
    response = router.search(make_request(strategy))

    assert response.total_results == 1

    for position, service in enumerate(services):
        if position == index:
            service.search.assert_called_once()
        else:
            service.search.assert_not_called()


@pytest.mark.parametrize(
    "strategy,index,request_type",
    [
        ("semantic", 0, SearchRequest),
        ("hybrid_rrf", 1, FusedSearchRequest),
        ("reranked", 2, RerankedSearchRequest),
    ],
)
def test_request_parameters_forwarded(
    router, services, strategy, index, request_type
):
    router.search(
        make_request(
            strategy,
            document_ids=["doc-1", "doc-2"],
            top_k=3,
            score_threshold=0.4,
        )
    )

    forwarded = services[index].search.call_args.args[0]

    assert type(forwarded) is request_type
    assert forwarded.query == "Explain positional encoding."
    assert forwarded.document_ids == ["doc-1", "doc-2"]
    assert forwarded.top_k == 3
    assert forwarded.score_threshold == 0.4


@pytest.mark.parametrize(
    "strategy,index",
    [("hybrid_rrf", 1), ("reranked", 2)],
)
def test_advanced_candidate_pool(
    router, services, strategy, index
):
    router.search(make_request(strategy))

    forwarded = services[index].search.call_args.args[0]

    assert forwarded.dense_top_k == 20
    assert forwarded.sparse_top_k == 20

    if strategy == "reranked":
        assert forwarded.candidate_top_k == 20


def test_semantic_provenance(router):
    result = router.search(make_request()).results[0]

    assert result.provenance.dense_rank == 1
    assert result.provenance.dense_score == 0.85
    assert result.provenance.sparse_rank is None
    assert result.provenance.reranker_score is None


def test_fused_provenance(router):
    result = router.search(
        make_request("hybrid_rrf")
    ).results[0]

    provenance = result.provenance

    assert provenance.dense_rank == 2
    assert provenance.sparse_rank == 1
    assert provenance.sparse_score == 4.5
    assert provenance.fused_rank == 1
    assert provenance.rrf_score > 0
    assert provenance.reranker_score is None


def test_reranked_provenance(router):
    result = router.search(
        make_request("reranked")
    ).results[0]

    assert result.provenance.reranker_score == 8.5
    assert result.provenance.reranked_rank == 1
    assert result.provenance.fused_rank == 1


@pytest.mark.parametrize(
    "strategy",
    ["semantic", "hybrid_rrf", "reranked"],
)
def test_original_evidence_preserved(router, chunk, strategy):
    result = router.search(
        make_request(strategy)
    ).results[0]

    assert result.point_id == chunk.point_id
    assert result.chunk_id == chunk.chunk_id
    assert result.document_id == chunk.document_id
    assert result.text == chunk.text
    assert result.score == chunk.score
    assert result.citation == chunk.citation
    assert result.page_number == chunk.page_number

    assert chunk.provenance is None


def test_negative_reranker_score_preserved(
    router, services
):
    candidate = services[2].search.return_value.results[0]
    candidate.reranker_score = -8.5

    result = router.search(
        make_request("reranked")
    ).results[0]

    assert result.provenance.reranker_score == -8.5


def test_context_preserves_provenance(router):
    response = router.search(make_request("reranked"))

    context, sources = ContextBuilder().build(
        response.results
    )

    assert len(sources) == 1
    assert sources[0].source_id == 1
    assert sources[0].provenance.reranker_score == 8.5

    assert "Positional encoding" in context
    assert "reranker_score" not in context


def test_reranked_evidence_order(
    router, services, reranked_candidate
):
    second = reranked_candidate.model_copy(
        update={
            "chunk": reranked_candidate.chunk.model_copy(
                update={"chunk_id": "chunk-2"}
            ),
            "reranker_score": 3.0,
            "reranked_rank": 2,
        }
    )

    services[2].search.return_value.results = [
        reranked_candidate,
        second,
    ]

    response = router.search(make_request("reranked"))

    assert [chunk.chunk_id for chunk in response.results] == [
        "chunk-1",
        "chunk-2",
    ]


@pytest.mark.parametrize(
    "strategy,index",
    [
        ("semantic", 0),
        ("hybrid_rrf", 1),
        ("reranked", 2),
    ],
)
def test_empty_retrieval(
    router, services, strategy, index
):
    services[index].search.return_value.results = []
    services[index].search.return_value.total_results = 0

    response = router.search(make_request(strategy))

    assert response.results == []
    assert response.total_results == 0


def test_retrieval_failure_has_no_silent_fallback(
    router, services
):
    services[2].search.side_effect = RuntimeError(
        "Reranker unavailable"
    )

    with pytest.raises(RuntimeError, match="Reranker unavailable"):
        router.search(make_request("reranked"))

    services[0].search.assert_not_called()
    services[1].search.assert_not_called()


@pytest.mark.parametrize(
    "strategy",
    ["semantic", "hybrid_rrf", "reranked"],
)
def test_complete_rag_pipeline(router, strategy):
    llm = Mock()

    llm.generate.return_value = LLMResult(
        text="Positional encoding represents token positions [1].",
        model="mock-model",
        generation_time_ms=50,
    )

    service = RAGService(
        search_service=router,
        llm_service=llm,
    )

    response = service.ask(make_request(strategy))

    assert response.status == "answered"
    assert response.retrieval_strategy == strategy
    assert response.used_chunks == 1
    assert response.sources[0].provenance is not None

    llm.generate.assert_called_once()


@pytest.mark.parametrize(
    "strategy,index",
    [
        ("semantic", 0),
        ("hybrid_rrf", 1),
        ("reranked", 2),
    ],
)
def test_no_evidence_skips_generation(
    router, services, strategy, index
):
    services[index].search.return_value.results = []
    services[index].search.return_value.total_results = 0

    llm = Mock()

    service = RAGService(
        search_service=router,
        llm_service=llm,
    )

    response = service.ask(make_request(strategy))

    assert response.status == "insufficient_evidence"
    assert response.retrieval_strategy == strategy
    assert response.sources == []
    assert response.generation_time_ms == 0

    llm.generate.assert_not_called()


@pytest.mark.parametrize(
    "strategy",
    ["semantic", "hybrid_rrf", "reranked"],
)
def test_invalid_citations_rejected(router, strategy):
    llm = Mock()

    llm.generate.return_value = LLMResult(
        text="Unsupported evidence [99].",
        model="mock-model",
        generation_time_ms=50,
    )

    service = RAGService(
        search_service=router,
        llm_service=llm,
    )

    response = service.ask(make_request(strategy))

    assert response.status == "invalid_citations"
    assert response.sources == []


def test_reranked_response_serialization(router):
    llm = Mock()

    llm.generate.return_value = LLMResult(
        text="Token positions are represented [1].",
        model="mock-model",
        generation_time_ms=50,
    )

    response = RAGService(
        search_service=router,
        llm_service=llm,
    ).ask(make_request("reranked"))

    payload = response.model_dump(mode="json")

    assert payload["retrieval_strategy"] == "reranked"
    assert (
        payload["sources"][0]["provenance"]["reranker_score"]
        == 8.5
    )
