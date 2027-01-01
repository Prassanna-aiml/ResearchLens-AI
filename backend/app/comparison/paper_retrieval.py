from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from time import perf_counter

from pydantic import Field, model_validator

from app.comparison.query_planner import (
    ComparisonQueryPlan,
    ComparisonQueryPlanner,
    PlannedComparisonQuery,
)
from app.models.comparison import (
    ComparisonDimension,
    ComparisonModel,
    ComparisonRequest,
    DocumentID,
    Duration,
)
from app.models.rag import RAGRequest, RetrievalStrategy
from app.models.retrieval import RetrievedChunk
from app.retrieval.retrieval_router import RetrievalRouter


class ComparisonRetrievalError(RuntimeError):
    """Invalid evidence returned by the retrieval pipeline."""


class PaperRetrievalResult(ComparisonModel):
    """Retrieved evidence for one paper and comparison dimension."""

    document_id: DocumentID

    dimension: ComparisonDimension

    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    retrieval_strategy: RetrievalStrategy

    top_k: int = Field(ge=1, le=10)

    retrieval_time_ms: Duration

    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        max_length=10,
    )

    @property
    def retrieved_chunks(self) -> int:
        return len(self.chunks)

    @model_validator(mode="after")
    def validate_chunks(self):
        if len(self.chunks) > self.top_k:
            raise ValueError("Retrieved chunks exceed the requested limit.")

        point_ids = set()
        chunk_ids = set()

        for chunk in self.chunks:
            if chunk.document_id != self.document_id:
                raise ValueError("Retrieved evidence belongs to another paper.")

            if chunk.point_id in point_ids:
                raise ValueError("Duplicate retrieved point ID.")

            if chunk.chunk_id in chunk_ids:
                raise ValueError("Duplicate retrieved chunk ID.")

            if not chunk.text.strip():
                raise ValueError("Retrieved evidence cannot be empty.")

            if not isfinite(chunk.score):
                raise ValueError("Retrieved score must be finite.")

            point_ids.add(chunk.point_id)
            chunk_ids.add(chunk.chunk_id)

        return self


class ComparisonRetrievalResult(ComparisonModel):
    """Independent evidence pools for all requested papers."""

    document_ids: list[DocumentID] = Field(
        min_length=2,
        max_length=5,
    )

    dimensions: list[ComparisonDimension] = Field(
        min_length=1,
        max_length=8,
    )

    retrieval_strategy: RetrievalStrategy

    results: list[PaperRetrievalResult] = Field(
        min_length=2,
        max_length=40,
    )

    retrieval_time_ms: Duration

    @property
    def total_operations(self) -> int:
        return len(self.results)

    @property
    def total_retrieved_chunks(self) -> int:
        return sum(result.retrieved_chunks for result in self.results)

    @property
    def total_unique_chunks(self) -> int:
        return len(
            {
                (chunk.document_id, chunk.chunk_id)
                for result in self.results
                for chunk in result.chunks
            }
        )

    def results_for_paper(
        self,
        document_id: str,
    ) -> list[PaperRetrievalResult]:
        if document_id not in self.document_ids:
            raise ValueError("Unknown comparison paper.")

        return [result for result in self.results if result.document_id == document_id]

    def results_for_dimension(
        self,
        dimension: ComparisonDimension,
    ) -> list[PaperRetrievalResult]:
        if dimension not in self.dimensions:
            raise ValueError("Unknown comparison dimension.")

        return [result for result in self.results if result.dimension == dimension]

    @model_validator(mode="after")
    def validate_results(self):
        if len(self.document_ids) != len(set(self.document_ids)):
            raise ValueError("Duplicate comparison paper IDs.")

        if len(self.dimensions) != len(set(self.dimensions)):
            raise ValueError("Duplicate comparison dimensions.")

        expected_pairs = [
            (document_id, dimension)
            for document_id in self.document_ids
            for dimension in self.dimensions
        ]

        actual_pairs = [
            (result.document_id, result.dimension) for result in self.results
        ]

        if actual_pairs != expected_pairs:
            raise ValueError(
                "Retrieval results must cover every paper and "
                "dimension exactly once in the requested order."
            )

        if any(
            result.retrieval_strategy != self.retrieval_strategy
            for result in self.results
        ):
            raise ValueError("Inconsistent retrieval strategy.")

        return self


class IndependentPaperRetriever:
    """Execute bounded, document-scoped comparison retrieval."""

    MAX_WORKERS = 4

    def __init__(
        self,
        retrieval_router: RetrievalRouter | None = None,
        query_planner: ComparisonQueryPlanner | None = None,
        max_workers: int = 2,
    ):
        if (
            isinstance(max_workers, bool)
            or not isinstance(max_workers, int)
            or not 1 <= max_workers <= self.MAX_WORKERS
        ):
            raise ValueError("max_workers must be an integer between 1 and 4.")

        self.retrieval_router = (
            retrieval_router if retrieval_router is not None else RetrievalRouter()
        )

        self.query_planner = (
            query_planner if query_planner is not None else ComparisonQueryPlanner()
        )

        self.max_workers = max_workers

    @staticmethod
    def validate_plan(
        request: ComparisonRequest,
        plan: ComparisonQueryPlan,
    ) -> None:
        if plan.original_query != request.query:
            raise ValueError("Query plan does not match the comparison question.")

        planned_dimensions = [item.dimension for item in plan.queries]

        if planned_dimensions != request.dimensions:
            raise ValueError("Query plan does not match requested dimensions.")

    def retrieve_one(
        self,
        request: ComparisonRequest,
        document_id: str,
        planned_query: PlannedComparisonQuery,
    ) -> PaperRetrievalResult:
        if document_id not in request.document_ids:
            raise ValueError("Paper is outside the comparison scope.")

        if planned_query.dimension not in request.dimensions:
            raise ValueError("Dimension is outside the comparison scope.")

        retrieval_request = RAGRequest(
            query=planned_query.query,
            document_ids=[document_id],
            top_k=request.top_k_per_paper,
            score_threshold=request.score_threshold,
            retrieval_strategy=request.retrieval_strategy,
        )

        response = self.retrieval_router.search(retrieval_request)

        if response.query != retrieval_request.query:
            raise ComparisonRetrievalError("Retrieval response query mismatch.")

        if response.top_k != retrieval_request.top_k:
            raise ComparisonRetrievalError("Retrieval response limit mismatch.")

        if response.score_threshold != retrieval_request.score_threshold:
            raise ComparisonRetrievalError("Retrieval response threshold mismatch.")

        if response.total_results != len(response.results):
            raise ComparisonRetrievalError("Retrieval response count mismatch.")

        if len(response.results) > retrieval_request.top_k:
            raise ComparisonRetrievalError(
                "Retrieval response exceeds the requested limit."
            )

        if any(chunk.document_id != document_id for chunk in response.results):
            raise ComparisonRetrievalError("Cross-document evidence detected.")

        return PaperRetrievalResult(
            document_id=document_id,
            dimension=planned_query.dimension,
            query=planned_query.query,
            retrieval_strategy=request.retrieval_strategy,
            top_k=request.top_k_per_paper,
            retrieval_time_ms=response.retrieval_time_ms,
            chunks=response.results,
        )

    def retrieve(
        self,
        request: ComparisonRequest,
        plan: ComparisonQueryPlan | None = None,
    ) -> ComparisonRetrievalResult:
        started = perf_counter()

        if plan is None:
            plan = self.query_planner.plan(request)

        self.validate_plan(request, plan)

        tasks = [
            (document_id, planned_query)
            for document_id in request.document_ids
            for planned_query in plan.queries
        ]

        with ThreadPoolExecutor(
            max_workers=min(self.max_workers, len(tasks)),
            thread_name_prefix="comparison-retrieval",
        ) as executor:
            futures = [
                executor.submit(
                    self.retrieve_one,
                    request,
                    document_id,
                    planned_query,
                )
                for document_id, planned_query in tasks
            ]

            results = [future.result() for future in futures]

        return ComparisonRetrievalResult(
            document_ids=request.document_ids,
            dimensions=request.dimensions,
            retrieval_strategy=request.retrieval_strategy,
            results=results,
            retrieval_time_ms=(perf_counter() - started) * 1000,
        )
