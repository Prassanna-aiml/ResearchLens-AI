from copy import deepcopy

import pytest
from pydantic import ValidationError

from app.models.comparison import (
    ComparisonRequest,
    ComparisonResponse,
    DimensionComparison,
    PaperEvidenceSummary,
    PaperFinding,
)

PAPER_A = "a" * 64
PAPER_B = "b" * 64
PAPER_C = "c" * 64


def request_data():
    return {
        "query": "Compare the attention mechanisms.",
        "document_ids": [PAPER_A, PAPER_B],
    }


def finding_data(document_id=PAPER_A, source_id=1):
    return {
        "document_id": document_id,
        "status": "supported",
        "finding": "The paper describes an attention mechanism.",
        "source_ids": [source_id],
    }


def dimension_data():
    return {
        "dimension": "architecture",
        "findings": [
            finding_data(PAPER_A, 1),
            finding_data(PAPER_B, 2),
        ],
        "comparability": "comparable",
        "synthesis": "The papers describe different architectures.",
        "source_ids": [1, 2],
    }


def source_data(document_id, source_id):
    return {
        "source_id": source_id,
        "chunk_id": f"chunk-{source_id}",
        "document_id": document_id,
        "filename": f"paper-{source_id}.pdf",
        "page_number": 1,
        "text": "Research evidence.",
        "score": 0.8,
        "citation": f"Paper {source_id}, page 1",
    }


def response_data():
    return {
        "question": "Compare the architectures.",
        "status": "answered",
        "model": "test-model",
        "retrieval_strategy": "reranked",
        "papers": [
            {
                "document_id": PAPER_A,
                "filename": "paper-a.pdf",
                "indexed_chunks": 66,
            },
            {
                "document_id": PAPER_B,
                "filename": "paper-b.pdf",
                "indexed_chunks": 252,
            },
        ],
        "dimensions": ["architecture"],
        "comparisons": [dimension_data()],
        "evidence": [
            {
                "document_id": document_id,
                "retrieved_chunks": 5,
                "context_chunks": 3,
                "cited_chunks": 1,
            }
            for document_id in [PAPER_A, PAPER_B]
        ],
        "sources": [
            source_data(PAPER_A, 1),
            source_data(PAPER_B, 2),
        ],
        "summary": "Both papers describe attention mechanisms.",
        "generation_performed": True,
    }


def test_valid_request():
    request = ComparisonRequest(**request_data())

    assert request.document_ids == [PAPER_A, PAPER_B]
    assert request.retrieval_strategy == "reranked"
    assert request.top_k_per_paper == 5
    assert len(request.dimensions) == 4


def test_query_is_trimmed():
    data = request_data()
    data["query"] = "  Compare architectures.  "

    request = ComparisonRequest(**data)

    assert request.query == "Compare architectures."


@pytest.mark.parametrize(
    "query",
    ["", "   ", "x" * 2001, None, 123],
)
def test_invalid_queries(query):
    data = request_data()
    data["query"] = query

    with pytest.raises(ValidationError):
        ComparisonRequest(**data)


@pytest.mark.parametrize(
    "document_ids",
    [
        [],
        [PAPER_A],
        [PAPER_A, PAPER_A],
        [PAPER_A, "invalid"],
        [PAPER_A, "B" * 64],
        [PAPER_A, "../paper.pdf"],
        [PAPER_A, "b" * 63],
        [PAPER_A, "b" * 65],
        [str(i) * 64 for i in range(6)],
    ],
)
def test_invalid_document_ids(document_ids):
    data = request_data()
    data["document_ids"] = document_ids

    with pytest.raises(ValidationError):
        ComparisonRequest(**data)


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_supported_paper_counts(count):
    data = request_data()
    data["document_ids"] = [str(i) * 64 for i in range(count)]

    request = ComparisonRequest(**data)

    assert len(request.document_ids) == count


@pytest.mark.parametrize(
    "dimensions",
    [
        [],
        ["unknown"],
        ["architecture", "architecture"],
    ],
)
def test_invalid_dimensions(dimensions):
    data = request_data()
    data["dimensions"] = dimensions

    with pytest.raises(ValidationError):
        ComparisonRequest(**data)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 11, True, 1.5, "5"],
)
def test_invalid_top_k(top_k):
    data = request_data()
    data["top_k_per_paper"] = top_k

    with pytest.raises(ValidationError):
        ComparisonRequest(**data)


@pytest.mark.parametrize(
    "threshold",
    [-1.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_threshold(threshold):
    data = request_data()
    data["score_threshold"] = threshold

    with pytest.raises(ValidationError):
        ComparisonRequest(**data)


@pytest.mark.parametrize(
    "strategy",
    ["semantic", "hybrid_rrf", "reranked"],
)
def test_supported_strategies(strategy):
    data = request_data()
    data["retrieval_strategy"] = strategy

    request = ComparisonRequest(**data)

    assert request.retrieval_strategy == strategy


def test_unknown_strategy_rejected():
    data = request_data()
    data["retrieval_strategy"] = "unknown"

    with pytest.raises(ValidationError):
        ComparisonRequest(**data)


def test_extra_request_field_rejected():
    data = request_data()
    data["unexpected"] = True

    with pytest.raises(ValidationError):
        ComparisonRequest(**data)


def test_valid_evidence_summary():
    summary = PaperEvidenceSummary(
        document_id=PAPER_A,
        retrieved_chunks=5,
        context_chunks=3,
        cited_chunks=2,
    )

    assert summary.cited_chunks == 2


@pytest.mark.parametrize(
    ("retrieved", "context", "cited"),
    [
        (1, 2, 0),
        (3, 1, 2),
        (-1, 0, 0),
        (3, -1, 0),
        (3, 2, -1),
    ],
)
def test_invalid_evidence_counts(
    retrieved,
    context,
    cited,
):
    with pytest.raises(ValidationError):
        PaperEvidenceSummary(
            document_id=PAPER_A,
            retrieved_chunks=retrieved,
            context_chunks=context,
            cited_chunks=cited,
        )


def test_valid_supported_finding():
    finding = PaperFinding(**finding_data())

    assert finding.source_ids == [1]
    assert finding.status == "supported"


def test_supported_finding_requires_citations():
    data = finding_data()
    data["source_ids"] = []

    with pytest.raises(ValidationError):
        PaperFinding(**data)


def test_valid_unsupported_finding():
    finding = PaperFinding(
        document_id=PAPER_A,
        status="insufficient_evidence",
        finding="The retrieved passages are insufficient.",
    )

    assert finding.source_ids == []


def test_unsupported_finding_cannot_cite_sources():
    data = finding_data()
    data["status"] = "insufficient_evidence"

    with pytest.raises(ValidationError):
        PaperFinding(**data)


@pytest.mark.parametrize(
    "source_ids",
    [[0], [-1], [True], ["1"], [1, 1]],
)
def test_invalid_finding_source_ids(source_ids):
    data = finding_data()
    data["source_ids"] = source_ids

    with pytest.raises(ValidationError):
        PaperFinding(**data)


def test_blank_finding_rejected():
    data = finding_data()
    data["finding"] = "   "

    with pytest.raises(ValidationError):
        PaperFinding(**data)


def test_valid_dimension_comparison():
    comparison = DimensionComparison(**dimension_data())

    assert len(comparison.findings) == 2
    assert comparison.source_ids == [1, 2]


def test_duplicate_paper_findings_rejected():
    data = dimension_data()
    data["findings"][1]["document_id"] = PAPER_A

    with pytest.raises(ValidationError):
        DimensionComparison(**data)


def test_unknown_synthesis_source_rejected():
    data = dimension_data()
    data["source_ids"] = [1, 99]

    with pytest.raises(ValidationError):
        DimensionComparison(**data)


def test_synthesis_must_cite_two_papers():
    data = dimension_data()
    data["source_ids"] = [1]

    with pytest.raises(ValidationError):
        DimensionComparison(**data)


def test_noncomparable_requires_limitations():
    data = dimension_data()
    data["comparability"] = "not_comparable"

    with pytest.raises(ValidationError):
        DimensionComparison(**data)


def test_valid_noncomparable_dimension():
    data = dimension_data()
    data["comparability"] = "not_comparable"
    data["limitations"] = ["The experimental datasets are different."]

    comparison = DimensionComparison(**data)

    assert comparison.comparability == "not_comparable"


def test_valid_response():
    response = ComparisonResponse(**response_data())

    assert response.status == "answered"
    assert len(response.papers) == 2
    assert len(response.sources) == 2


def test_cross_paper_citation_rejected():
    data = response_data()

    data["comparisons"][0]["findings"][0]["source_ids"] = [2]
    data["comparisons"][0]["findings"][1]["source_ids"] = [1]

    with pytest.raises(
        ValidationError,
        match="another paper",
    ):
        ComparisonResponse(**data)


def test_unselected_paper_source_rejected():
    data = response_data()
    data["sources"][0]["document_id"] = PAPER_C

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_missing_source_rejected():
    data = response_data()
    data["sources"].pop()

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_uncited_source_rejected():
    data = response_data()
    data["sources"].append(source_data(PAPER_A, 3))

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_duplicate_source_rejected():
    data = response_data()
    data["sources"].append(deepcopy(data["sources"][0]))

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_missing_evidence_summary_rejected():
    data = response_data()
    data["evidence"].pop()

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_incorrect_citation_count_rejected():
    data = response_data()
    data["evidence"][0]["cited_chunks"] = 2

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_missing_requested_dimension_rejected():
    data = response_data()
    data["dimensions"].append("methodology")

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_duplicate_dimensions_rejected():
    data = response_data()
    data["dimensions"].append("architecture")

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_duplicate_comparisons_rejected():
    data = response_data()
    data["comparisons"].append(deepcopy(data["comparisons"][0]))

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_answer_requires_generation():
    data = response_data()
    data["generation_performed"] = False

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_valid_partial_response():
    data = response_data()
    data["status"] = "partial"

    comparison = data["comparisons"][0]

    comparison["comparability"] = "insufficient_evidence"
    comparison["source_ids"] = []
    comparison["limitations"] = ["Evidence is missing for the second paper."]

    comparison["findings"][1] = {
        "document_id": PAPER_B,
        "status": "insufficient_evidence",
        "finding": "Insufficient retrieved evidence.",
        "source_ids": [],
    }

    data["sources"] = [source_data(PAPER_A, 1)]
    data["evidence"][1]["cited_chunks"] = 0

    response = ComparisonResponse(**data)

    assert response.status == "partial"
    assert len(response.sources) == 1


def test_fully_comparable_cannot_be_partial():
    data = response_data()
    data["status"] = "partial"

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


@pytest.mark.parametrize(
    "status",
    ["insufficient_evidence", "invalid_citations"],
)
def test_unsuccessful_response(status):
    data = response_data()
    data["status"] = status
    data["comparisons"] = []
    data["sources"] = []

    for item in data["evidence"]:
        item["cited_chunks"] = 0

    response = ComparisonResponse(**data)

    assert response.status == status
    assert response.sources == []


@pytest.mark.parametrize(
    "status",
    ["insufficient_evidence", "invalid_citations"],
)
def test_unsuccessful_response_cannot_expose_findings(status):
    data = response_data()
    data["status"] = status

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


@pytest.mark.parametrize(
    "duration",
    [-1, float("nan"), float("inf")],
)
def test_invalid_response_duration(duration):
    data = response_data()
    data["total_time_ms"] = duration

    with pytest.raises(ValidationError):
        ComparisonResponse(**data)


def test_explicit_unique_dimensions_accepted():
    data = request_data()

    data["dimensions"] = [
        "architecture",
        "memory_efficiency",
        "limitations",
    ]

    request = ComparisonRequest(**data)

    assert request.dimensions == [
        "architecture",
        "memory_efficiency",
        "limitations",
    ]


def test_duplicate_synthesis_source_ids_rejected():
    data = dimension_data()
    data["source_ids"] = [1, 2, 2]

    with pytest.raises(
        ValidationError,
        match="Synthesis source IDs must be unique",
    ):
        DimensionComparison(**data)


def unsupported_finding(document_id):
    return {
        "document_id": document_id,
        "status": "insufficient_evidence",
        "finding": "Insufficient retrieved evidence.",
        "source_ids": [],
    }


def test_comparable_requires_all_papers_supported():
    data = dimension_data()

    data["findings"][1] = unsupported_finding(PAPER_B)
    data["source_ids"] = [1]

    with pytest.raises(
        ValidationError,
        match="Comparable dimensions require evidence for every paper",
    ):
        DimensionComparison(**data)


def test_partially_comparable_requires_two_supported_papers():
    data = dimension_data()

    data["comparability"] = "partially_comparable"
    data["findings"][1] = unsupported_finding(PAPER_B)
    data["source_ids"] = [1]
    data["limitations"] = ["Evidence is missing for the second paper."]

    with pytest.raises(
        ValidationError,
        match="Comparison requires two supported findings",
    ):
        DimensionComparison(**data)


def test_insufficient_comparability_rejects_synthesis_citations():
    data = dimension_data()

    data["comparability"] = "insufficient_evidence"
    data["limitations"] = ["There is insufficient comparative evidence."]

    with pytest.raises(
        ValidationError,
        match="Insufficient comparison evidence cannot contain",
    ):
        DimensionComparison(**data)


def test_duplicate_response_paper_identities_rejected():
    data = response_data()

    data["papers"][1]["document_id"] = PAPER_A

    with pytest.raises(
        ValidationError,
        match="Duplicate paper identities",
    ):
        ComparisonResponse(**data)


@pytest.mark.parametrize(
    "incorrect_document_id",
    [PAPER_A, PAPER_C],
)
def test_incorrect_evidence_summary_identity_rejected(
    incorrect_document_id,
):
    data = response_data()

    data["evidence"][1]["document_id"] = incorrect_document_id

    with pytest.raises(
        ValidationError,
        match="Evidence summaries must cover every paper exactly once",
    ):
        ComparisonResponse(**data)


def test_missing_evidence_summary_for_third_paper():
    data = response_data()

    data["papers"].append(
        {
            "document_id": PAPER_C,
            "filename": "paper-c.pdf",
            "indexed_chunks": 10,
        }
    )

    with pytest.raises(
        ValidationError,
        match="Evidence summaries must cover every paper exactly once",
    ):
        ComparisonResponse(**data)


def test_unrequested_comparison_dimension_rejected():
    data = response_data()

    data["comparisons"][0]["dimension"] = "methodology"

    with pytest.raises(
        ValidationError,
        match="Unexpected comparison dimension",
    ):
        ComparisonResponse(**data)


def test_dimension_with_unselected_paper_rejected():
    data = response_data()

    data["comparisons"][0]["findings"][1]["document_id"] = PAPER_C

    with pytest.raises(
        ValidationError,
        match="Each dimension must cover every selected paper",
    ):
        ComparisonResponse(**data)


def unsupported_dimension_data():
    data = dimension_data()

    data["findings"] = [
        unsupported_finding(PAPER_A),
        unsupported_finding(PAPER_B),
    ]

    data["comparability"] = "insufficient_evidence"
    data["source_ids"] = []
    data["synthesis"] = "Insufficient comparative evidence."
    data["limitations"] = ["Neither paper has sufficient retrieved evidence."]

    return data


@pytest.mark.parametrize(
    "status",
    ["answered", "partial"],
)
def test_successful_response_requires_supported_findings(status):
    data = response_data()

    data["status"] = status
    data["comparisons"] = [unsupported_dimension_data()]
    data["sources"] = []

    for item in data["evidence"]:
        item["cited_chunks"] = 0

    with pytest.raises(
        ValidationError,
        match="Answered comparisons require supported findings",
    ):
        ComparisonResponse(**data)


def test_answered_response_requires_complete_comparability():
    data = response_data()

    data["comparisons"][0]["comparability"] = "partially_comparable"

    data["comparisons"][0]["limitations"] = ["The experimental conditions differ."]

    with pytest.raises(
        ValidationError,
        match="Complete answers require comparable dimensions",
    ):
        ComparisonResponse(**data)


def test_invalid_citations_response_discards_comparisons():
    data = response_data()

    data["status"] = "invalid_citations"
    data["comparisons"] = [unsupported_dimension_data()]
    data["sources"] = []

    for item in data["evidence"]:
        item["cited_chunks"] = 0

    with pytest.raises(
        ValidationError,
        match="Invalid generated comparisons must be discarded",
    ):
        ComparisonResponse(**data)


def test_insufficient_evidence_can_preserve_unsupported_dimensions():
    data = response_data()

    data["status"] = "insufficient_evidence"
    data["comparisons"] = [unsupported_dimension_data()]
    data["sources"] = []

    for item in data["evidence"]:
        item["cited_chunks"] = 0

    response = ComparisonResponse(**data)

    assert response.status == "insufficient_evidence"
    assert len(response.comparisons) == 1
    assert response.sources == []


def test_valid_partially_comparable_response():
    data = response_data()

    data["status"] = "partial"
    data["comparisons"][0]["comparability"] = "partially_comparable"

    data["comparisons"][0]["limitations"] = [
        "The reported experiments use different conditions."
    ]

    response = ComparisonResponse(**data)

    assert response.status == "partial"
    assert len(response.sources) == 2
