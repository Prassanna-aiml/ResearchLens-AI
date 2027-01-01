from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.models.rag import RAGRequest, RAGResponse
from app.models.retrieval import RetrievedChunk, SearchResponse
from app.services.rag_service import RAGService


@pytest.fixture
def research_chunks():
    return [
        RetrievedChunk(
            point_id=f"point-{index}",
            chunk_id=f"chunk-{index}",
            document_id="research-document",
            filename="research-paper.pdf",
            page_number=index,
            chunk_index=index - 1,
            text=f"Research evidence from passage {index}.",
            score=0.95,
            citation=f"research-paper.pdf, page {index}",
        )
        for index in range(1, 5)
    ]


@pytest.fixture
def service_factory(research_chunks):
    def create(answer, chunks=None):
        selected_chunks = research_chunks if chunks is None else chunks

        search_service = Mock()

        search_service.search.return_value = SearchResponse(
            query="Explain the research findings.",
            total_results=len(selected_chunks),
            top_k=5,
            score_threshold=0.3,
            retrieval_time_ms=12.5,
            results=selected_chunks,
        )

        llm_service = Mock()

        llm_service.generate.return_value = SimpleNamespace(
            text=answer,
            model="mock-research-model",
            generation_time_ms=25.0,
            usage=RAGResponse.model_fields["usage"].default_factory(),
        )

        service = RAGService(
            search_service=search_service,
            llm_service=llm_service,
        )

        return service, search_service, llm_service

    return create


@pytest.mark.parametrize(
    ("generated_answer", "expected_answer", "expected_ids"),
    [
        (
            "Finding [1].",
            "Finding [1].",
            [1],
        ),
        (
            "Finding [1, 2, 3, 4].",
            "Finding [1][2][3][4].",
            [1, 2, 3, 4],
        ),
        (
            "Finding [1, 2] and [3].",
            "Finding [1][2] and [3].",
            [1, 2, 3],
        ),
        (
            "Finding [2, 2, 4].",
            "Finding [2][2][4].",
            [2, 4],
        ),
        (
            "Finding [4, 1].",
            "Finding [4][1].",
            [1, 4],
        ),
        (
            "Finding [1][3].",
            "Finding [1][3].",
            [1, 3],
        ),
        (
            "Finding [1, 2] and another finding [3, 4].",
            "Finding [1][2] and another finding [3][4].",
            [1, 2, 3, 4],
        ),
    ],
)
def test_valid_citations_return_all_referenced_sources(
    service_factory,
    generated_answer,
    expected_answer,
    expected_ids,
):
    service, search_service, llm_service = service_factory(generated_answer)

    request = RAGRequest(query="Explain the research findings.")

    response = service.ask(request)

    assert response.status == "answered"
    assert response.answer == expected_answer

    assert [source.source_id for source in response.sources] == expected_ids

    assert response.used_chunks == len(expected_ids)
    assert response.retrieved_chunks == 4

    search_service.search.assert_called_once_with(request)
    llm_service.generate.assert_called_once()


@pytest.mark.parametrize(
    "generated_answer",
    [
        "Finding [99].",
        "Finding [1, 99].",
        "Finding [1][99].",
        "Finding [1, x][2].",
        "Finding [01][2].",
        "Finding [0].",
        "Finding [-1][2].",
        "Finding [+1][2].",
        "Finding [1-3][2].",
        "Finding [1.5][2].",
        "Finding [1,,2][3].",
        "Finding without citations.",
        "",
        "   ",
        "INSUFFICIENT_EVIDENCE [1].",
        "Finding [1]. INSUFFICIENT_EVIDENCE",
    ],
)
def test_invalid_citations_reject_complete_answer(
    service_factory,
    generated_answer,
):
    service, _, llm_service = service_factory(generated_answer)

    response = service.ask(RAGRequest(query="Explain the research findings."))

    assert response.status == "invalid_citations"
    assert response.sources == []
    assert response.used_chunks == 0
    assert response.retrieved_chunks == 4

    assert "could not be validated" in response.answer

    llm_service.generate.assert_called_once()


@pytest.mark.parametrize(
    "generated_answer",
    [
        "INSUFFICIENT_EVIDENCE",
        "  INSUFFICIENT_EVIDENCE  ",
        "\nINSUFFICIENT_EVIDENCE\n",
    ],
)
def test_model_abstention_preserved(
    service_factory,
    generated_answer,
):
    service, _, llm_service = service_factory(generated_answer)

    response = service.ask(RAGRequest(query="Explain the research findings."))

    assert response.status == "insufficient_evidence"
    assert response.sources == []
    assert response.used_chunks == 0
    assert response.retrieved_chunks == 4

    llm_service.generate.assert_called_once()


def test_no_retrieved_evidence_skips_generation(
    service_factory,
):
    service, search_service, llm_service = service_factory(
        "Finding [1].",
        chunks=[],
    )

    response = service.ask(RAGRequest(query="Explain the research findings."))

    assert response.status == "insufficient_evidence"
    assert response.sources == []
    assert response.retrieved_chunks == 0
    assert response.used_chunks == 0

    search_service.search.assert_called_once()
    llm_service.generate.assert_not_called()


def test_generation_metadata_preserved(service_factory):
    service, _, _ = service_factory("Finding [1, 2].")

    response = service.ask(RAGRequest(query="Explain the research findings."))

    assert response.status == "answered"
    assert response.model == "mock-research-model"
    assert response.retrieval_time_ms == 12.5
    assert response.generation_time_ms == 25.0
    assert response.total_time_ms >= 0


def test_grouped_citations_reject_missing_context_source(
    service_factory,
    research_chunks,
):
    service, _, _ = service_factory(
        "Finding [1, 2, 3, 4].",
        chunks=research_chunks[:2],
    )

    response = service.ask(RAGRequest(query="Explain the research findings."))

    assert response.status == "invalid_citations"
    assert response.sources == []
    assert response.used_chunks == 0
    assert response.retrieved_chunks == 2


def test_returned_sources_preserve_original_evidence(
    service_factory,
    research_chunks,
):
    service, _, _ = service_factory("Finding [2, 4].")

    response = service.ask(RAGRequest(query="Explain the research findings."))

    assert response.status == "answered"

    for source in response.sources:
        original = research_chunks[source.source_id - 1]

        assert source.chunk_id == original.chunk_id
        assert source.document_id == original.document_id
        assert source.filename == original.filename
        assert source.page_number == original.page_number
        assert source.text == original.text
        assert source.citation == original.citation


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Finding [1].", {1}),
        ("Finding [1, 2, 3, 4].", {1, 2, 3, 4}),
        ("Finding [2][2][4].", {2, 4}),
        ("Finding [1, 2] and [3].", {1, 2, 3}),
        ("Finding without citations.", set()),
        ("Finding [01][0][2].", {2}),
        ("INSUFFICIENT_EVIDENCE", set()),
        ("Finding [1-3].", set()),
    ],
)
def test_extract_citation_ids_compatibility(answer, expected):
    assert RAGService.extract_citation_ids(answer) == expected


@pytest.mark.parametrize(
    ("generated_answer", "expected_ids"),
    [
        (
            (
                "The architecture uses attention [1]. "
                "The supplied passages do not provide enough "
                "evidence to explain positional encoding."
            ),
            [1],
        ),
        (
            (
                "The encoder uses attention [1][2]. "
                "Residual connections are described [3]. "
                "The supplied evidence does not establish "
                "the training cost."
            ),
            [1, 2, 3],
        ),
        (
            (
                "The architecture is described [1, 2]. "
                "The retrieved passages do not establish "
                "the experimental results."
            ),
            [1, 2],
        ),
    ],
)
def test_partial_evidence_answer_preserves_valid_findings(
    service_factory,
    generated_answer,
    expected_ids,
):
    service, search_service, llm_service = service_factory(generated_answer)

    response = service.ask(RAGRequest(query="Explain multiple research concepts."))

    assert response.status == "answered"
    assert response.used_chunks == len(expected_ids)

    assert [source.source_id for source in response.sources] == expected_ids

    assert "INSUFFICIENT_EVIDENCE" not in response.answer

    search_service.search.assert_called_once()
    llm_service.generate.assert_called_once()


def test_partial_evidence_with_reserved_token_is_rejected(
    service_factory,
):
    generated_answer = (
        "The Transformer architecture uses attention [1]. "
        "**Positional Encoding:** "
        "The supplied evidence is "
        "**INSUFFICIENT_EVIDENCE** to explain this concept."
    )

    service, _, _ = service_factory(generated_answer)

    response = service.ask(RAGRequest(query="Explain multiple research concepts."))

    assert response.status == "invalid_citations"
    assert response.sources == []
    assert response.used_chunks == 0


def test_partial_evidence_with_unknown_citation_is_rejected(
    service_factory,
):
    service, _, _ = service_factory(
        "The architecture uses attention [99]. "
        "Other aspects are not supported by the passages."
    )

    response = service.ask(RAGRequest(query="Explain multiple research concepts."))

    assert response.status == "invalid_citations"
    assert response.sources == []
    assert response.used_chunks == 0


def test_partial_evidence_policy_is_sent_to_llm(
    service_factory,
):
    service, _, llm_service = service_factory("The architecture uses attention [1].")

    service.ask(RAGRequest(query="Explain the research findings."))

    instruction = llm_service.generate.call_args.kwargs["system_instruction"]

    assert "supports only part" in instruction
    assert "complete abstention" in instruction
    assert "Never include it inside" in instruction
    assert "Do not fill evidence gaps" in instruction
    assert "Do not copy bibliography reference numbers" in instruction
