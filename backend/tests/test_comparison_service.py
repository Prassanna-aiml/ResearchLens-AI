import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.comparison.evidence_assessor import (
    ComparisonEvidenceAssessor,
)
from app.comparison.generation_models import (
    ComparisonGenerationResult,
)
from app.models.comparison import (
    ComparabilityStatus,
    ComparisonPaper,
    ComparisonRequest,
    ComparisonStatus,
)
from app.models.rag import TokenUsage
from app.services.comparison_service import (
    INSUFFICIENT_COMPARISON_EVIDENCE,
    INVALID_COMPARISON_CITATIONS,
    ComparisonService,
)

helpers = runpy.run_path("tests/test_comparison_evidence_assessor.py")

PAPER_A = helpers["PAPER_A"]
PAPER_B = helpers["PAPER_B"]
ARCH = helpers["ARCH"]

make_context = helpers["make_context"]
make_generation = helpers["make_generation"]


@pytest.fixture
def request_data():
    return ComparisonRequest(
        query="Compare the research papers.",
        document_ids=[PAPER_A, PAPER_B],
        dimensions=[ARCH],
    )


def build_service(context=None, generated=None):
    if context is None:
        context = make_context()

    if generated is None:
        generated = make_generation()

    resolver = Mock()
    planner = Mock()
    retriever = Mock()
    allocator = Mock()
    builder = Mock()
    generator = Mock()

    resolver.resolve.return_value = [
        ComparisonPaper(
            document_id=PAPER_A,
            filename="a.pdf",
            indexed_chunks=10,
        ),
        ComparisonPaper(
            document_id=PAPER_B,
            filename="b.pdf",
            indexed_chunks=20,
        ),
    ]

    planner.plan.return_value = object()

    retriever.retrieve.return_value = SimpleNamespace(
        retrieval_time_ms=12.5,
    )

    allocator.allocate.return_value = SimpleNamespace(
        allocations=[
            SimpleNamespace(
                document_id=PAPER_A,
                raw_chunks=5,
                retrieval_time_ms=6.0,
            ),
            SimpleNamespace(
                document_id=PAPER_B,
                raw_chunks=5,
                retrieval_time_ms=7.0,
            ),
        ],
    )

    builder.build.return_value = context

    generator.generate.return_value = ComparisonGenerationResult(
        generated=generated,
        model="test-model",
        generation_time_ms=20.0,
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        ),
    )

    service = ComparisonService(
        document_resolver=resolver,
        query_planner=planner,
        paper_retriever=retriever,
        evidence_allocator=allocator,
        context_builder=builder,
        generation_service=generator,
        evidence_assessor=ComparisonEvidenceAssessor(),
    )

    return service


def test_complete_comparison(request_data):
    service = build_service()

    response = service.compare(request_data)

    assert response.status == ComparisonStatus.ANSWERED
    assert response.question == request_data.query
    assert response.generation_performed
    assert response.model == "test-model"
    assert len(response.papers) == 2
    assert len(response.comparisons) == 1
    assert len(response.sources) == 2
    assert response.usage.total_tokens == 150
    assert response.retrieval_time_ms == 12.5
    assert response.generation_time_ms == 20.0
    assert response.total_time_ms >= 0


def test_pipeline_dependencies(request_data):
    service = build_service()

    service.compare(request_data)

    service.document_resolver.resolve.assert_called_once_with(request_data.document_ids)

    service.query_planner.plan.assert_called_once_with(request_data)

    service.paper_retriever.retrieve.assert_called_once_with(
        request_data,
        service.query_planner.plan.return_value,
    )

    service.evidence_allocator.allocate.assert_called_once_with(
        service.paper_retriever.retrieve.return_value
    )

    service.context_builder.build.assert_called_once_with(
        request_data,
        service.document_resolver.resolve.return_value,
        service.evidence_allocator.allocate.return_value,
    )

    service.generation_service.generate.assert_called_once_with(
        request_data,
        service.context_builder.build.return_value,
    )


@pytest.mark.parametrize(
    "comparability",
    [
        ComparabilityStatus.PARTIALLY_COMPARABLE,
        ComparabilityStatus.NOT_COMPARABLE,
        ComparabilityStatus.INSUFFICIENT_EVIDENCE,
    ],
)
def test_partial_comparison(request_data, comparability):
    service = build_service(generated=make_generation(comparability=comparability))

    response = service.compare(request_data)

    assert response.status == ComparisonStatus.PARTIAL
    assert response.generation_performed
    assert len(response.sources) == 2
    assert response.limitations


def test_no_context_skips_generation(request_data):
    service = build_service(
        context=make_context(
            include_a=False,
            include_b=False,
        )
    )

    response = service.compare(request_data)

    assert response.status == ComparisonStatus.INSUFFICIENT_EVIDENCE
    assert not response.generation_performed
    assert response.summary == INSUFFICIENT_COMPARISON_EVIDENCE
    assert response.sources == []
    assert response.comparisons == []
    assert response.generation_time_ms == 0
    assert response.usage.total_tokens == 0

    service.generation_service.generate.assert_not_called()


def test_generation_abstention(request_data):
    service = build_service(
        generated=make_generation(
            supported_a=False,
            supported_b=False,
            comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
        )
    )

    response = service.compare(request_data)

    assert response.status == ComparisonStatus.INSUFFICIENT_EVIDENCE
    assert response.generation_performed
    assert response.sources == []
    assert response.comparisons == []
    assert response.usage.total_tokens == 150


def test_invalid_citations_discard_generation(request_data):
    generated = make_generation()

    generated.comparisons[0].findings[0].source_ids = [2]

    service = build_service(generated=generated)

    response = service.compare(request_data)

    assert response.status == ComparisonStatus.INVALID_CITATIONS
    assert response.summary == INVALID_COMPARISON_CITATIONS
    assert response.sources == []
    assert response.comparisons == []
    assert response.generation_performed
    assert response.usage.total_tokens == 150


def test_only_cited_sources_returned(request_data):
    service = build_service(
        generated=make_generation(
            supported_b=False,
            comparability=ComparabilityStatus.INSUFFICIENT_EVIDENCE,
        )
    )

    response = service.compare(request_data)

    assert response.status == ComparisonStatus.PARTIAL

    assert [source.source_id for source in response.sources] == [1]

    assert response.evidence[0].cited_chunks == 1
    assert response.evidence[1].cited_chunks == 0


def test_evidence_summary_counts(request_data):
    service = build_service()

    response = service.compare(request_data)

    for item in response.evidence:
        assert item.retrieved_chunks == 5
        assert item.context_chunks == 1
        assert item.cited_chunks == 1


@pytest.mark.parametrize(
    ("dependency", "method", "next_dependency", "next_method"),
    [
        (
            "document_resolver",
            "resolve",
            "query_planner",
            "plan",
        ),
        (
            "query_planner",
            "plan",
            "paper_retriever",
            "retrieve",
        ),
        (
            "paper_retriever",
            "retrieve",
            "evidence_allocator",
            "allocate",
        ),
        (
            "evidence_allocator",
            "allocate",
            "context_builder",
            "build",
        ),
        (
            "context_builder",
            "build",
            "generation_service",
            "generate",
        ),
    ],
)
def test_pipeline_failure_stops_execution(
    request_data,
    dependency,
    method,
    next_dependency,
    next_method,
):
    service = build_service()

    failing_method = getattr(
        getattr(service, dependency),
        method,
    )

    failing_method.side_effect = RuntimeError("Simulated pipeline failure")

    with pytest.raises(
        RuntimeError,
        match="Simulated pipeline failure",
    ):
        service.compare(request_data)

    getattr(
        getattr(service, next_dependency),
        next_method,
    ).assert_not_called()


def test_generation_failure_propagates(request_data):
    service = build_service()

    service.generation_service.generate.side_effect = RuntimeError("Generation failed")

    with pytest.raises(
        RuntimeError,
        match="Generation failed",
    ):
        service.compare(request_data)


def test_assessment_failure_propagates(request_data):
    service = build_service()

    service.evidence_assessor = Mock()

    service.evidence_assessor.assess.side_effect = RuntimeError("Assessment failed")

    with pytest.raises(
        RuntimeError,
        match="Assessment failed",
    ):
        service.compare(request_data)


def test_response_serialization(request_data):
    service = build_service()

    response = service.compare(request_data)

    restored = type(response).model_validate_json(response.model_dump_json())

    assert restored == response


def test_source_selection_preserves_order():
    context = make_context()

    sources = ComparisonService.select_cited_sources(
        context,
        [2, 1],
    )

    assert [source.source_id for source in sources] == [1, 2]


def test_source_selection_returns_independent_objects():
    context = make_context()

    sources = ComparisonService.select_cited_sources(
        context,
        [1],
    )

    sources[0].text = "Modified response."

    assert context.sources[0].text != sources[0].text


def test_request_not_mutated(request_data):
    service = build_service()

    before = request_data.model_dump()

    service.compare(request_data)

    assert request_data.model_dump() == before
