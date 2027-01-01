import pytest
from pydantic import ValidationError

from app.comparison.evidence_allocator import (
    AllocatedEvidence,
    BalancedEvidenceAllocator,
    DimensionEvidenceMatch,
    EvidenceAllocationError,
    EvidenceAllocationResult,
    PaperEvidenceAllocation,
)
from app.comparison.paper_retrieval import (
    ComparisonRetrievalResult,
    PaperRetrievalResult,
)
from app.models.comparison import ComparisonDimension
from app.models.retrieval import (
    RetrievalProvenance,
    RetrievedChunk,
)

PAPER_A = "a" * 64
PAPER_B = "b" * 64

ARCHITECTURE = ComparisonDimension.ARCHITECTURE
METHODOLOGY = ComparisonDimension.METHODOLOGY
MEMORY = ComparisonDimension.MEMORY_EFFICIENCY


def make_chunk(
    document_id=PAPER_A,
    identifier="c1",
    text=None,
    score=0.8,
    reranker_score=2.0,
):
    return RetrievedChunk(
        point_id=f"{document_id}-{identifier}",
        chunk_id=identifier,
        document_id=document_id,
        filename=f"{document_id[0]}.pdf",
        page_number=1,
        chunk_index=0,
        text=text if text is not None else f"Evidence {identifier}",
        score=score,
        citation="Page 1",
        provenance=RetrievalProvenance(
            dense_rank=1,
            dense_score=0.8,
            reranked_rank=1,
            reranker_score=reranker_score,
        ),
    )


def make_result(
    document_id,
    dimension,
    chunks,
):
    return PaperRetrievalResult(
        document_id=document_id,
        dimension=dimension,
        query=f"Research {dimension.value}",
        retrieval_strategy="reranked",
        top_k=10,
        retrieval_time_ms=10.0,
        chunks=chunks,
    )


def make_retrieval(
    paper_a=None,
    paper_b=None,
    dimensions=None,
):
    dimensions = dimensions if dimensions is not None else [ARCHITECTURE, METHODOLOGY]

    paper_a = paper_a or {}
    paper_b = paper_b or {}

    results = []

    for document_id, evidence in [
        (PAPER_A, paper_a),
        (PAPER_B, paper_b),
    ]:
        for dimension in dimensions:
            results.append(
                make_result(
                    document_id,
                    dimension,
                    evidence.get(dimension, []),
                )
            )

    return ComparisonRetrievalResult(
        document_ids=[PAPER_A, PAPER_B],
        dimensions=dimensions,
        retrieval_strategy="reranked",
        results=results,
        retrieval_time_ms=20.0,
    )


@pytest.fixture
def sample_retrieval():
    return make_retrieval(
        paper_a={
            ARCHITECTURE: [
                make_chunk(PAPER_A, "c1"),
                make_chunk(PAPER_A, "c2"),
            ],
            METHODOLOGY: [
                make_chunk(PAPER_A, "c1"),
                make_chunk(PAPER_A, "c3"),
            ],
        },
        paper_b={
            ARCHITECTURE: [
                make_chunk(PAPER_B, "c1"),
            ],
            METHODOLOGY: [
                make_chunk(PAPER_B, "c2"),
            ],
        },
    )


def test_default_configuration():
    allocator = BalancedEvidenceAllocator()

    assert allocator.max_chunks_per_paper == 10
    assert allocator.max_context_chars > 0


@pytest.mark.parametrize(
    "value",
    [0, -1, 11, True, 2.5, "5"],
)
def test_invalid_chunk_budget(value):
    with pytest.raises(ValueError):
        BalancedEvidenceAllocator(
            max_chunks_per_paper=value,
        )


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 1.5, "100"],
)
def test_invalid_character_budget(value):
    with pytest.raises(ValueError):
        BalancedEvidenceAllocator(
            max_context_chars=value,
        )


def test_basic_allocation(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    assert result.total_raw_chunks == 6
    assert result.total_unique_chunks == 5
    assert result.total_duplicate_chunks == 1
    assert result.total_selected_chunks == 5
    assert result.total_omitted_chunks == 0


def test_preserves_paper_order(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    assert [item.document_id for item in result.allocations] == [PAPER_A, PAPER_B]


def test_preserves_dimension_order(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    assert result.dimensions == [
        ARCHITECTURE,
        METHODOLOGY,
    ]


def test_preserves_dimension_matches(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    evidence = result.allocations[0].evidence[0]

    assert evidence.chunk.chunk_id == "c1"
    assert evidence.dimensions == [
        ARCHITECTURE,
        METHODOLOGY,
    ]

    assert len(evidence.matches) == 2


def test_preserves_dimension_specific_scores():
    first = make_chunk(
        score=0.9,
        reranker_score=3.0,
    )

    second = make_chunk(
        score=0.4,
        reranker_score=-2.0,
    )

    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [first],
            METHODOLOGY: [second],
        }
    )

    result = BalancedEvidenceAllocator().allocate(retrieval)

    matches = result.allocations[0].evidence[0].matches

    assert matches[0].score == 0.9
    assert matches[1].score == 0.4

    assert matches[0].provenance.reranker_score == 3.0
    assert matches[1].provenance.reranker_score == -2.0


def test_preserves_dimension_specific_ranks():
    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [
                make_chunk(identifier="c1"),
                make_chunk(identifier="c2"),
            ],
            METHODOLOGY: [
                make_chunk(identifier="c2"),
                make_chunk(identifier="c1"),
            ],
        }
    )

    result = BalancedEvidenceAllocator().allocate(retrieval)

    evidence = result.allocations[0].evidence[0]

    assert evidence.chunk.chunk_id == "c1"

    assert [match.rank for match in evidence.matches] == [1, 2]


def test_missing_provenance():
    chunk = make_chunk().model_copy(update={"provenance": None})

    retrieval = make_retrieval(paper_a={ARCHITECTURE: [chunk]})

    result = BalancedEvidenceAllocator().allocate(retrieval)

    match = result.allocations[0].evidence[0].matches[0]

    assert match.provenance is None


def test_same_chunk_id_across_papers():
    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [
                make_chunk(PAPER_A, "shared"),
            ],
        },
        paper_b={
            ARCHITECTURE: [
                make_chunk(PAPER_B, "shared"),
            ],
        },
    )

    result = BalancedEvidenceAllocator().allocate(retrieval)

    assert result.total_unique_chunks == 2
    assert result.total_selected_chunks == 2


def test_round_robin_selection():
    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [
                make_chunk(identifier="c1"),
                make_chunk(identifier="c2"),
                make_chunk(identifier="c3"),
            ],
            METHODOLOGY: [
                make_chunk(identifier="c4"),
                make_chunk(identifier="c5"),
            ],
            MEMORY: [
                make_chunk(identifier="c6"),
            ],
        },
        dimensions=[
            ARCHITECTURE,
            METHODOLOGY,
            MEMORY,
        ],
    )

    result = BalancedEvidenceAllocator().allocate(retrieval)

    selected = [item.chunk.chunk_id for item in result.allocations[0].evidence]

    assert selected == ["c1", "c4", "c6", "c2", "c5", "c3"]


def test_round_robin_skips_duplicates(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    selected = [item.chunk.chunk_id for item in result.allocations[0].evidence]

    assert selected == ["c1", "c3", "c2"]


def test_chunk_budget(sample_retrieval):
    result = BalancedEvidenceAllocator(
        max_chunks_per_paper=1,
    ).allocate(sample_retrieval)

    assert result.total_selected_chunks == 2
    assert result.total_omitted_chunks == 3

    assert all(item.selected_chunks <= 1 for item in result.allocations)


def test_equal_character_budgets(sample_retrieval):
    result = BalancedEvidenceAllocator(
        max_context_chars=100,
    ).allocate(sample_retrieval)

    assert [item.character_budget for item in result.allocations] == [50, 50]


def test_remainder_character_budget(sample_retrieval):
    result = BalancedEvidenceAllocator(
        max_context_chars=101,
    ).allocate(sample_retrieval)

    assert [item.character_budget for item in result.allocations] == [51, 50]


def test_character_budget_enforcement():
    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [
                make_chunk(text="a" * 20),
                make_chunk(
                    identifier="c2",
                    text="b" * 20,
                ),
            ],
        },
        paper_b={
            ARCHITECTURE: [
                make_chunk(
                    PAPER_B,
                    text="c" * 20,
                ),
            ],
        },
    )

    result = BalancedEvidenceAllocator(
        max_context_chars=50,
    ).allocate(retrieval)

    assert result.total_selected_chunks == 2
    assert result.total_used_characters == 40


def test_oversized_chunk_is_skipped():
    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [
                make_chunk(text="a" * 100),
                make_chunk(
                    identifier="small",
                    text="short",
                ),
            ],
        }
    )

    result = BalancedEvidenceAllocator(
        max_context_chars=20,
    ).allocate(retrieval)

    evidence = result.allocations[0].evidence

    assert len(evidence) == 1
    assert evidence[0].chunk.chunk_id == "small"


def test_exact_character_budget():
    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [
                make_chunk(text="a" * 10),
            ],
        }
    )

    result = BalancedEvidenceAllocator(
        max_context_chars=20,
    ).allocate(retrieval)

    assert result.total_used_characters == 10
    assert result.total_selected_chunks == 1


def test_empty_retrieval():
    result = BalancedEvidenceAllocator().allocate(make_retrieval())

    assert result.total_raw_chunks == 0
    assert result.total_unique_chunks == 0
    assert result.total_selected_chunks == 0
    assert result.total_used_characters == 0


def test_one_paper_has_no_evidence():
    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [make_chunk()],
        }
    )

    result = BalancedEvidenceAllocator().allocate(retrieval)

    assert result.allocations[0].selected_chunks == 1
    assert result.allocations[1].selected_chunks == 0


def test_zero_per_paper_character_budget(sample_retrieval):
    result = BalancedEvidenceAllocator(
        max_context_chars=1,
    ).allocate(sample_retrieval)

    assert result.allocations[0].character_budget == 1
    assert result.allocations[1].character_budget == 0
    assert result.total_selected_chunks == 0


def test_unused_budget_not_redistributed():
    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [
                make_chunk(text="a" * 15),
            ],
        }
    )

    result = BalancedEvidenceAllocator(
        max_context_chars=20,
    ).allocate(retrieval)

    assert result.total_selected_chunks == 0


def test_conflicting_chunk_text():
    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [
                make_chunk(text="Original"),
            ],
            METHODOLOGY: [
                make_chunk(text="Conflicting"),
            ],
        }
    )

    with pytest.raises(
        EvidenceAllocationError,
        match="Conflicting metadata",
    ):
        BalancedEvidenceAllocator().allocate(retrieval)


def test_conflicting_point_id():
    first = make_chunk(identifier="c1")

    second = make_chunk(identifier="c2").model_copy(update={"point_id": first.point_id})

    retrieval = make_retrieval(
        paper_a={
            ARCHITECTURE: [first],
            METHODOLOGY: [second],
        }
    )

    with pytest.raises(
        EvidenceAllocationError,
        match="multiple chunk IDs",
    ):
        BalancedEvidenceAllocator().allocate(retrieval)


def test_duplicate_dimension_match():
    result = make_result(
        PAPER_A,
        ARCHITECTURE,
        [make_chunk()],
    )

    with pytest.raises(
        EvidenceAllocationError,
        match="same dimension",
    ):
        BalancedEvidenceAllocator().deduplicate([result, result])


def test_allocation_is_deterministic(sample_retrieval):
    allocator = BalancedEvidenceAllocator()

    first = allocator.allocate(sample_retrieval)
    second = allocator.allocate(sample_retrieval)

    assert first.model_dump(exclude={"allocation_time_ms"}) == second.model_dump(
        exclude={"allocation_time_ms"}
    )


def test_input_not_modified(sample_retrieval):
    original = sample_retrieval.model_dump()

    BalancedEvidenceAllocator().allocate(sample_retrieval)

    assert sample_retrieval.model_dump() == original


def test_evidence_is_copied(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    original = sample_retrieval.results[0].chunks[0]

    selected = result.allocations[0].evidence[0].chunk

    assert selected == original
    assert selected is not original
    assert selected.provenance is not original.provenance


def test_covered_dimensions(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    assert result.allocations[0].covered_dimensions == [
        ARCHITECTURE,
        METHODOLOGY,
    ]


def test_retrieval_time_preserved(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    assert result.allocations[0].retrieval_time_ms == 20.0
    assert result.allocation_time_ms >= 0


def test_json_serialization(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    restored = EvidenceAllocationResult.model_validate_json(result.model_dump_json())

    assert restored == result


@pytest.mark.parametrize("rank", [0, -1, 11, True])
def test_invalid_match_rank(rank):
    with pytest.raises(ValidationError):
        DimensionEvidenceMatch(
            dimension=ARCHITECTURE,
            rank=rank,
            score=0.8,
        )


@pytest.mark.parametrize(
    "score",
    [float("nan"), float("inf"), float("-inf")],
)
def test_invalid_match_score(score):
    with pytest.raises(ValidationError):
        DimensionEvidenceMatch(
            dimension=ARCHITECTURE,
            rank=1,
            score=score,
        )


def test_duplicate_match_dimensions():
    match = DimensionEvidenceMatch(
        dimension=ARCHITECTURE,
        rank=1,
        score=0.8,
    )

    with pytest.raises(
        ValidationError,
        match="Duplicate evidence dimensions",
    ):
        AllocatedEvidence(
            chunk=make_chunk(),
            matches=[match, match],
        )


def test_blank_allocated_evidence():
    with pytest.raises(
        ValidationError,
        match="cannot be empty",
    ):
        AllocatedEvidence(
            chunk=make_chunk(text="   "),
            matches=[
                DimensionEvidenceMatch(
                    dimension=ARCHITECTURE,
                    rank=1,
                    score=0.8,
                ),
            ],
        )


def test_nonfinite_allocated_chunk_score():
    with pytest.raises(
        ValidationError,
        match="must be finite",
    ):
        AllocatedEvidence(
            chunk=make_chunk(score=float("nan")),
            matches=[
                DimensionEvidenceMatch(
                    dimension=ARCHITECTURE,
                    rank=1,
                    score=0.8,
                ),
            ],
        )


def test_invalid_unique_count():
    with pytest.raises(
        ValidationError,
        match="Unique chunks",
    ):
        PaperEvidenceAllocation(
            document_id=PAPER_A,
            raw_chunks=0,
            unique_chunks=1,
            chunk_budget=10,
            character_budget=100,
        )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        (
            {"unique_chunks": 0},
            "Selected chunks",
        ),
        (
            {"chunk_budget": 1},
            "chunk budget exceeded",
        ),
        (
            {"character_budget": 1},
            "character budget exceeded",
        ),
        (
            {"document_id": PAPER_B},
            "another paper",
        ),
    ],
)
def test_invalid_paper_allocation(
    sample_retrieval,
    updates,
    message,
):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    data = result.allocations[0].model_dump()
    data.update(updates)

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        PaperEvidenceAllocation.model_validate(data)


def test_duplicate_allocated_chunk(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    data = result.allocations[0].model_dump()

    data["evidence"] = [
        data["evidence"][0],
        data["evidence"][0],
    ]

    with pytest.raises(
        ValidationError,
        match="Duplicate allocated chunk",
    ):
        PaperEvidenceAllocation.model_validate(data)


def test_duplicate_allocated_point(sample_retrieval):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    data = result.allocations[0].model_dump()

    data["evidence"][1]["chunk"]["point_id"] = data["evidence"][0]["chunk"]["point_id"]

    with pytest.raises(
        ValidationError,
        match="Duplicate allocated point",
    ):
        PaperEvidenceAllocation.model_validate(data)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        (
            {"document_ids": [PAPER_A, PAPER_A]},
            "Duplicate paper IDs",
        ),
        (
            {"dimensions": [ARCHITECTURE, ARCHITECTURE]},
            "Duplicate dimensions",
        ),
        (
            {"document_ids": [PAPER_B, PAPER_A]},
            "preserve requested paper order",
        ),
        (
            {"max_context_chars": 1},
            "Combined paper budgets",
        ),
        (
            {"max_chunks_per_paper": 5},
            "Inconsistent paper chunk budget",
        ),
        (
            {"dimensions": [MEMORY]},
            "Unexpected evidence dimension",
        ),
    ],
)
def test_invalid_allocation_result(
    sample_retrieval,
    updates,
    message,
):
    result = BalancedEvidenceAllocator().allocate(sample_retrieval)

    data = result.model_dump()
    data.update(updates)

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        EvidenceAllocationResult.model_validate(data)


def test_maximum_supported_workload():
    document_ids = [character * 64 for character in "abcde"]

    dimensions = list(ComparisonDimension)

    results = []

    for document_id in document_ids:
        for dimension in dimensions:
            chunks = [
                make_chunk(
                    document_id=document_id,
                    identifier=f"{dimension.value}-{index}",
                    text="Evidence",
                )
                for index in range(10)
            ]

            results.append(
                make_result(
                    document_id,
                    dimension,
                    chunks,
                )
            )

    retrieval = ComparisonRetrievalResult(
        document_ids=document_ids,
        dimensions=dimensions,
        retrieval_strategy="reranked",
        results=results,
        retrieval_time_ms=100.0,
    )

    result = BalancedEvidenceAllocator().allocate(retrieval)

    assert result.total_raw_chunks == 400
    assert result.total_unique_chunks == 400
    assert result.total_selected_chunks == 50
    assert result.total_omitted_chunks == 350

    assert all(item.selected_chunks == 10 for item in result.allocations)

    assert all(len(item.covered_dimensions) == 8 for item in result.allocations)
