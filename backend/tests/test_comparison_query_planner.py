import pytest
from pydantic import ValidationError

from app.comparison.query_planner import (
    ComparisonQueryPlan,
    ComparisonQueryPlanner,
    PlannedComparisonQuery,
)
from app.models.comparison import (
    ComparisonDimension,
    ComparisonRequest,
)

PAPER_A = "a" * 64
PAPER_B = "b" * 64


def make_request(**overrides):
    data = {
        "query": "Compare Transformer and Tensor Product Attention.",
        "document_ids": [PAPER_A, PAPER_B],
    }

    data.update(overrides)

    return ComparisonRequest(**data)


def test_default_comparison_plan():
    request = make_request()

    plan = ComparisonQueryPlanner().plan(request)

    assert plan.original_query == request.query
    assert len(plan.queries) == 4


def test_requested_dimension_order_preserved():
    request = make_request(
        dimensions=[
            "limitations",
            "architecture",
            "memory_efficiency",
        ]
    )

    plan = ComparisonQueryPlanner().plan(request)

    assert [item.dimension for item in plan.queries] == request.dimensions


@pytest.mark.parametrize(
    "dimension",
    list(ComparisonDimension),
)
def test_every_dimension_has_retrieval_focus(dimension):
    planner = ComparisonQueryPlanner()

    planned = planner.build_query(
        "Compare the research papers.",
        dimension,
    )

    assert planned.dimension == dimension
    assert planner.DIMENSION_FOCUS[dimension] in planned.query
    assert "Compare the research papers." in planned.query


def test_dimension_mapping_is_complete():
    assert set(ComparisonQueryPlanner.DIMENSION_FOCUS) == set(ComparisonDimension)


def test_all_dimensions_supported():
    request = make_request(dimensions=list(ComparisonDimension))

    plan = ComparisonQueryPlanner().plan(request)

    assert len(plan.queries) == 8


def test_single_dimension_supported():
    request = make_request(dimensions=["architecture"])

    plan = ComparisonQueryPlanner().plan(request)

    assert len(plan.queries) == 1
    assert plan.queries[0].dimension == "architecture"


def test_query_plan_is_deterministic():
    planner = ComparisonQueryPlanner()
    request = make_request()

    first = planner.plan(request)
    second = planner.plan(request)

    assert first.model_dump() == second.model_dump()


def test_distinct_dimensions_produce_distinct_queries():
    request = make_request(dimensions=list(ComparisonDimension))

    plan = ComparisonQueryPlanner().plan(request)

    queries = [item.query for item in plan.queries]

    assert len(queries) == len(set(queries))


def test_query_whitespace_normalization():
    planner = ComparisonQueryPlanner()

    planned = planner.build_query(
        "  Compare\n\tTransformer   architectures.  ",
        ComparisonDimension.ARCHITECTURE,
    )

    assert "Compare Transformer architectures." in planned.query
    assert "\n" not in planned.query
    assert "\t" not in planned.query
    assert "  " not in planned.query


@pytest.mark.parametrize("query", ["", " ", "\n\t"])
def test_empty_original_query_rejected(query):
    planner = ComparisonQueryPlanner()

    with pytest.raises(
        ValueError,
        match="Original comparison query cannot be empty",
    ):
        planner.build_query(
            query,
            ComparisonDimension.ARCHITECTURE,
        )


@pytest.mark.parametrize(
    "dimension",
    list(ComparisonDimension),
)
def test_long_query_is_bounded(dimension):
    planner = ComparisonQueryPlanner()

    planned = planner.build_query(
        "x" * 2000,
        dimension,
    )

    assert len(planned.query) <= 2000
    assert planner.DIMENSION_FOCUS[dimension] in planned.query


def test_original_question_preserved_after_truncation():
    request = make_request(
        query="x" * 2000,
        dimensions=["architecture"],
    )

    plan = ComparisonQueryPlanner().plan(request)

    assert plan.original_query == request.query
    assert len(plan.original_query) == 2000
    assert len(plan.queries[0].query) <= 2000


def test_planner_does_not_modify_request():
    request = make_request()
    original = request.model_dump()

    ComparisonQueryPlanner().plan(request)

    assert request.model_dump() == original


def test_unicode_research_question():
    planner = ComparisonQueryPlanner()

    planned = planner.build_query(
        "Compare attention complexity O(n²) and O(n).",
        ComparisonDimension.COMPUTATIONAL_COMPLEXITY,
    )

    assert "O(n²)" in planned.query
    assert "O(n)" in planned.query


def test_document_ids_not_inserted_into_queries():
    request = make_request()

    plan = ComparisonQueryPlanner().plan(request)

    for item in plan.queries:
        assert PAPER_A not in item.query
        assert PAPER_B not in item.query


def test_planned_query_normalization():
    planned = PlannedComparisonQuery(
        dimension="architecture",
        query="  model\n structure  ",
    )

    assert planned.query == "model structure"


@pytest.mark.parametrize(
    "query",
    ["", "   ", "x" * 2001, None, 123],
)
def test_invalid_planned_query(query):
    with pytest.raises(ValidationError):
        PlannedComparisonQuery(
            dimension="architecture",
            query=query,
        )


def test_invalid_planned_dimension():
    with pytest.raises(ValidationError):
        PlannedComparisonQuery(
            dimension="unknown",
            query="Research query",
        )


def test_duplicate_plan_dimensions_rejected():
    item = PlannedComparisonQuery(
        dimension="architecture",
        query="Research architecture",
    )

    with pytest.raises(
        ValidationError,
        match="Planned comparison dimensions must be unique",
    ):
        ComparisonQueryPlan(
            original_query="Compare papers.",
            queries=[item, item],
        )


def test_empty_query_plan_rejected():
    with pytest.raises(ValidationError):
        ComparisonQueryPlan(
            original_query="Compare papers.",
            queries=[],
        )


def test_query_plan_serialization():
    request = make_request()

    plan = ComparisonQueryPlanner().plan(request)

    restored = ComparisonQueryPlan.model_validate_json(plan.model_dump_json())

    assert restored == plan


def test_extra_planned_query_fields_rejected():
    with pytest.raises(ValidationError):
        PlannedComparisonQuery(
            dimension="architecture",
            query="Research architecture",
            unexpected=True,
        )


def test_query_plan_schema_generation():
    schema = ComparisonQueryPlan.model_json_schema()

    assert schema["type"] == "object"
    assert "queries" in schema["properties"]
    assert "original_query" in schema["properties"]
