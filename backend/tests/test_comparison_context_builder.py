import json

import pytest
from pydantic import ValidationError

from app.comparison.context_builder import (
    ComparisonContextBuilder,
    ComparisonContextError,
    ComparisonContextResult,
    PaperContextSummary,
)
from app.comparison.evidence_allocator import (
    BalancedEvidenceAllocator,
)
from app.comparison.paper_retrieval import (
    ComparisonRetrievalResult,
    PaperRetrievalResult,
)
from app.models.comparison import (
    ComparisonDimension,
    ComparisonPaper,
    ComparisonRequest,
)
from app.models.retrieval import (
    RetrievalProvenance,
    RetrievedChunk,
)

PAPER_A = "a" * 64
PAPER_B = "b" * 64

ARCHITECTURE = ComparisonDimension.ARCHITECTURE
METHODOLOGY = ComparisonDimension.METHODOLOGY


def make_chunk(
    document_id,
    identifier,
    text="Research evidence.",
):
    return RetrievedChunk(
        point_id=f"{document_id}-{identifier}",
        chunk_id=identifier,
        document_id=document_id,
        filename=f"{document_id[0]}.pdf",
        page_number=1,
        chunk_index=0,
        text=text,
        score=0.8,
        citation="Page 1",
        provenance=RetrievalProvenance(
            dense_rank=1,
            dense_score=0.8,
            reranked_rank=1,
            reranker_score=2.0,
        ),
    )


@pytest.fixture
def request_data():
    return ComparisonRequest(
        query="Compare both research papers.",
        document_ids=[PAPER_A, PAPER_B],
        dimensions=[ARCHITECTURE, METHODOLOGY],
    )


@pytest.fixture
def papers():
    return [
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


def make_allocation(
    request_data,
    evidence,
):
    results = []

    for document_id in request_data.document_ids:
        for dimension in request_data.dimensions:
            results.append(
                PaperRetrievalResult(
                    document_id=document_id,
                    dimension=dimension,
                    query=f"Research {dimension.value}",
                    retrieval_strategy="reranked",
                    top_k=10,
                    retrieval_time_ms=5.0,
                    chunks=evidence.get(
                        (document_id, dimension),
                        [],
                    ),
                )
            )

    retrieval = ComparisonRetrievalResult(
        document_ids=request_data.document_ids,
        dimensions=request_data.dimensions,
        retrieval_strategy="reranked",
        results=results,
        retrieval_time_ms=20.0,
    )

    return BalancedEvidenceAllocator(
        max_context_chars=100000,
    ).allocate(retrieval)


@pytest.fixture
def allocation(request_data):
    shared = make_chunk(PAPER_A, "a1")

    return make_allocation(
        request_data,
        {
            (PAPER_A, ARCHITECTURE): [shared],
            (PAPER_A, METHODOLOGY): [
                shared,
                make_chunk(PAPER_A, "a2"),
            ],
            (PAPER_B, ARCHITECTURE): [
                make_chunk(PAPER_B, "b1"),
            ],
            (PAPER_B, METHODOLOGY): [
                make_chunk(PAPER_B, "b2"),
            ],
        },
    )


@pytest.fixture
def result(
    request_data,
    papers,
    allocation,
):
    return ComparisonContextBuilder().build(
        request_data,
        papers,
        allocation,
    )


def test_default_configuration():
    assert ComparisonContextBuilder().max_context_chars > 0


@pytest.mark.parametrize(
    "limit",
    [0, -1, True, False, 1.5, "100"],
)
def test_invalid_context_limit(limit):
    with pytest.raises(ValueError):
        ComparisonContextBuilder(
            max_context_chars=limit,
        )


def test_valid_json(result):
    payload = json.loads(result.context)

    assert payload["question"] == ("Compare both research papers.")


def test_dimension_order(result):
    payload = json.loads(result.context)

    assert payload["dimensions"] == [
        "architecture",
        "methodology",
    ]


def test_paper_order(result):
    payload = json.loads(result.context)

    assert [paper["document_id"] for paper in payload["papers"]] == [PAPER_A, PAPER_B]


def test_paper_labels(result):
    payload = json.loads(result.context)

    assert [paper["paper_id"] for paper in payload["papers"]] == ["P1", "P2"]


def test_source_count(result):
    assert result.total_context_chunks == 4
    assert result.total_allocated_chunks == 4
    assert result.total_skipped_chunks == 0
    assert result.has_evidence


def test_global_source_ids(result):
    assert [source.source_id for source in result.sources] == [1, 2, 3, 4]


def test_mapping_ids(result):
    assert [mapping.source_id for mapping in result.source_mappings] == [1, 2, 3, 4]


def test_paper_ownership(result):
    assert [source.document_id for source in result.sources] == [
        PAPER_A,
        PAPER_A,
        PAPER_B,
        PAPER_B,
    ]


def test_dimension_matches_preserved(result):
    mapping = result.source_mappings[0]

    assert mapping.dimensions == [
        ARCHITECTURE,
        METHODOLOGY,
    ]

    assert len(mapping.matches) == 2


def test_retrieval_provenance_preserved(result):
    assert result.sources[0].provenance.reranker_score == 2.0


def test_source_text_matches_json(result):
    payload = json.loads(result.context)

    sources = {source.source_id: source for source in result.sources}

    for paper in payload["papers"]:
        for evidence in paper["evidence"]:
            source = sources[evidence["source_id"]]

            assert source.text == evidence["text"]
            assert source.page_number == evidence["page"]
            assert source.document_id == paper["document_id"]


def test_exact_character_count(result):
    assert result.total_context_characters == len(result.context)

    assert result.total_context_characters <= result.max_context_chars


def test_balanced_budgets(result):
    first, second = result.paper_summaries

    assert abs(first.character_budget - second.character_budget) <= 1


def test_complete_dimension_coverage(result):
    for paper in result.paper_summaries:
        assert paper.covered_dimensions == [
            ARCHITECTURE,
            METHODOLOGY,
        ]

        assert paper.missing_dimensions == []


def test_empty_evidence(request_data, papers):
    allocation = make_allocation(
        request_data,
        {},
    )

    result = ComparisonContextBuilder().build(
        request_data,
        papers,
        allocation,
    )

    assert not result.has_evidence
    assert result.sources == []
    assert result.source_mappings == []

    for paper in result.paper_summaries:
        assert paper.context_chunks == 0
        assert paper.missing_dimensions == [
            ARCHITECTURE,
            METHODOLOGY,
        ]


def test_one_paper_without_evidence(
    request_data,
    papers,
):
    allocation = make_allocation(
        request_data,
        {
            (PAPER_A, ARCHITECTURE): [
                make_chunk(PAPER_A, "a1"),
            ],
        },
    )

    result = ComparisonContextBuilder().build(
        request_data,
        papers,
        allocation,
    )

    assert result.total_context_chunks == 1

    assert result.paper_summaries[0].missing_dimensions == [
        METHODOLOGY,
    ]

    assert result.paper_summaries[1].context_chunks == 0


def test_oversized_metadata(
    request_data,
    papers,
    allocation,
):
    with pytest.raises(
        ComparisonContextError,
        match="metadata exceeds",
    ):
        ComparisonContextBuilder(
            max_context_chars=10,
        ).build(
            request_data,
            papers,
            allocation,
        )


def test_oversized_evidence_skipped(
    request_data,
    papers,
):
    allocation = make_allocation(
        request_data,
        {
            (PAPER_A, ARCHITECTURE): [
                make_chunk(
                    PAPER_A,
                    "large",
                    text="x" * 10000,
                ),
                make_chunk(
                    PAPER_A,
                    "small",
                    text="Short evidence.",
                ),
            ],
        },
    )

    result = ComparisonContextBuilder(
        max_context_chars=2000,
    ).build(
        request_data,
        papers,
        allocation,
    )

    assert result.total_context_chunks == 1
    assert result.total_skipped_chunks == 1
    assert result.sources[0].chunk_id == "small"
    assert result.sources[0].source_id == 1


def test_serialized_escaping(
    request_data,
    papers,
):
    text = 'Research "quotation"\nTamil: தமிழ்\\test'

    allocation = make_allocation(
        request_data,
        {
            (PAPER_A, ARCHITECTURE): [
                make_chunk(
                    PAPER_A,
                    "escaped",
                    text=text,
                ),
            ],
        },
    )

    result = ComparisonContextBuilder().build(
        request_data,
        papers,
        allocation,
    )

    payload = json.loads(result.context)

    assert payload["papers"][0]["evidence"][0]["text"] == text

    assert result.total_context_characters == len(result.context)


def test_exact_budget_accounting(result):
    payload = json.loads(result.context)

    for paper in payload["papers"]:
        paper["evidence"] = []

    base_size = len(ComparisonContextBuilder.serialize(payload))

    evidence_size = sum(paper.used_characters for paper in result.paper_summaries)

    assert base_size + evidence_size == len(result.context)


def test_no_input_mutation(
    request_data,
    papers,
    allocation,
):
    original = allocation.model_dump()

    ComparisonContextBuilder().build(
        request_data,
        papers,
        allocation,
    )

    assert allocation.model_dump() == original


def test_deterministic_output(
    request_data,
    papers,
    allocation,
):
    builder = ComparisonContextBuilder()

    first = builder.build(
        request_data,
        papers,
        allocation,
    )

    second = builder.build(
        request_data,
        papers,
        allocation,
    )

    assert first.model_dump(exclude={"context_build_time_ms"}) == second.model_dump(
        exclude={"context_build_time_ms"}
    )


def test_reversed_paper_order(
    request_data,
    papers,
    allocation,
):
    with pytest.raises(
        ComparisonContextError,
        match="Resolved papers",
    ):
        ComparisonContextBuilder().build(
            request_data,
            list(reversed(papers)),
            allocation,
        )


def test_filename_mismatch(
    request_data,
    papers,
    allocation,
):
    papers[0] = papers[0].model_copy(update={"filename": "wrong.pdf"})

    with pytest.raises(
        ComparisonContextError,
        match="filename",
    ):
        ComparisonContextBuilder().build(
            request_data,
            papers,
            allocation,
        )


def test_allocation_dimension_mismatch(
    request_data,
    papers,
    allocation,
):
    allocation = allocation.model_copy(
        update={
            "dimensions": [ARCHITECTURE],
        }
    )

    with pytest.raises(
        ComparisonContextError,
        match="dimensions",
    ):
        ComparisonContextBuilder().build(
            request_data,
            papers,
            allocation,
        )


def test_invalid_source_id(result):
    data = result.model_dump()
    data["sources"][0]["source_id"] = 99

    with pytest.raises(
        ValidationError,
        match="contiguous",
    ):
        ComparisonContextResult.model_validate(data)


def test_invalid_mapping_id(result):
    data = result.model_dump()
    data["source_mappings"][0]["source_id"] = 99

    with pytest.raises(
        ValidationError,
        match="mapping IDs",
    ):
        ComparisonContextResult.model_validate(data)


def test_invalid_mapping_ownership(result):
    data = result.model_dump()
    data["source_mappings"][0]["document_id"] = PAPER_B

    with pytest.raises(
        ValidationError,
        match="ownership",
    ):
        ComparisonContextResult.model_validate(data)


def test_invalid_serialized_limit(result):
    data = result.model_dump()
    data["max_context_chars"] = 1

    with pytest.raises(
        ValidationError,
        match="Serialized context",
    ):
        ComparisonContextResult.model_validate(data)


def test_invalid_summary_count():
    with pytest.raises(ValidationError):
        PaperContextSummary(
            document_id=PAPER_A,
            allocated_chunks=1,
            context_chunks=2,
            character_budget=100,
            used_characters=50,
        )


def test_invalid_summary_budget():
    with pytest.raises(ValidationError):
        PaperContextSummary(
            document_id=PAPER_A,
            allocated_chunks=1,
            context_chunks=1,
            character_budget=100,
            used_characters=101,
        )


def test_overlapping_dimensions():
    with pytest.raises(ValidationError):
        PaperContextSummary(
            document_id=PAPER_A,
            allocated_chunks=1,
            context_chunks=1,
            character_budget=100,
            used_characters=50,
            covered_dimensions=[ARCHITECTURE],
            missing_dimensions=[ARCHITECTURE],
        )


def test_json_round_trip(result):
    restored = ComparisonContextResult.model_validate_json(result.model_dump_json())

    assert restored == result


def test_valid_build_timing(result):
    assert result.context_build_time_ms >= 0


def test_paper_skipped_count(result):
    assert all(paper.skipped_chunks == 0 for paper in result.paper_summaries)


def test_allocator_duplicate_and_omitted_properties(
    allocation,
):
    first, second = allocation.allocations

    assert first.duplicate_chunks == 1
    assert second.duplicate_chunks == 0

    assert first.omitted_chunks == 0
    assert second.omitted_chunks == 0


@pytest.mark.parametrize(
    "field",
    ["covered_dimensions", "missing_dimensions"],
)
def test_duplicate_summary_dimensions(field):
    data = {
        "document_id": PAPER_A,
        "allocated_chunks": 1,
        "context_chunks": 1,
        "character_budget": 100,
        "used_characters": 50,
        field: [ARCHITECTURE, ARCHITECTURE],
    }

    with pytest.raises(
        ValidationError,
        match="Duplicate",
    ):
        PaperContextSummary(**data)


def test_duplicate_paper_summaries(result):
    data = result.model_dump()

    data["paper_summaries"][1]["document_id"] = PAPER_A

    with pytest.raises(
        ValidationError,
        match="Duplicate paper summaries",
    ):
        ComparisonContextResult.model_validate(data)


def test_source_belongs_to_unknown_paper(result):
    data = result.model_dump()

    unknown = "c" * 64

    data["sources"][0]["document_id"] = unknown

    data["source_mappings"][0]["document_id"] = unknown

    with pytest.raises(
        ValidationError,
        match="unknown paper",
    ):
        ComparisonContextResult.model_validate(data)


def test_inconsistent_paper_source_count(result):
    data = result.model_dump()

    data["paper_summaries"][0]["context_chunks"] = 0

    with pytest.raises(
        ValidationError,
        match="Paper source count mismatch",
    ):
        ComparisonContextResult.model_validate(data)


def test_allocation_document_identity_mismatch(
    request_data,
    papers,
    allocation,
):
    invalid = allocation.model_copy(
        update={
            "document_ids": [PAPER_B, PAPER_A],
        }
    )

    with pytest.raises(
        ComparisonContextError,
        match="Allocation paper identities",
    ):
        ComparisonContextBuilder().build(
            request_data,
            papers,
            invalid,
        )


def test_paper_allocation_ownership_mismatch(
    request_data,
    papers,
    allocation,
):
    invalid = allocation.model_copy(deep=True)

    invalid.allocations[0].document_id = PAPER_B

    with pytest.raises(
        ComparisonContextError,
        match="Paper allocation ownership",
    ):
        ComparisonContextBuilder().build(
            request_data,
            papers,
            invalid,
        )


def test_cross_paper_evidence_contamination(
    request_data,
    papers,
    allocation,
):
    invalid = allocation.model_copy(deep=True)

    invalid.allocations[0].evidence[0].chunk.document_id = PAPER_B

    with pytest.raises(
        ComparisonContextError,
        match="Evidence belongs to a different paper",
    ):
        ComparisonContextBuilder().build(
            request_data,
            papers,
            invalid,
        )


def test_unexpected_evidence_dimension(
    request_data,
    papers,
    allocation,
):
    invalid = allocation.model_copy(deep=True)

    invalid.allocations[0].evidence[0].matches[
        0
    ].dimension = ComparisonDimension.LIMITATIONS

    with pytest.raises(
        ComparisonContextError,
        match="unexpected dimension",
    ):
        ComparisonContextBuilder().build(
            request_data,
            papers,
            invalid,
        )


def test_section_metadata_serialization(
    request_data,
    papers,
    allocation,
):
    data = allocation.model_dump()

    data["allocations"][0]["evidence"][0]["chunk"]["section"] = {
        "title": "Model Architecture",
        "number": "3",
        "level": 1,
        "section_type": "methodology",
        "path": ["Model Architecture"],
        "start_page": 3,
        "detection_method": "numbered",
    }

    restored = type(allocation).model_validate(data)

    result = ComparisonContextBuilder().build(
        request_data,
        papers,
        restored,
    )

    payload = json.loads(result.context)

    section = payload["papers"][0]["evidence"][0]["section"]

    assert section["title"] == "Model Architecture"
    assert section["number"] == "3"
    assert section["section_type"] == "methodology"
    assert section["path"] == ["Model Architecture"]

    assert result.sources[0].section is not None

    assert result.sources[0].section.title == "Model Architecture"
