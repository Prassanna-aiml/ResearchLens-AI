from collections import Counter
from time import perf_counter

from app.comparison.context_builder import (
    ComparisonContextBuilder,
    ComparisonContextResult,
)
from app.comparison.document_resolver import (
    DocumentIdentityResolver,
)
from app.comparison.evidence_allocator import (
    BalancedEvidenceAllocator,
    EvidenceAllocationResult,
)
from app.comparison.evidence_assessor import (
    ComparisonEvidenceAssessor,
)
from app.comparison.generation_service import (
    ComparisonGenerationService,
)
from app.comparison.paper_retrieval import (
    IndependentPaperRetriever,
)
from app.comparison.query_planner import (
    ComparisonQueryPlanner,
)
from app.core.config import settings
from app.models.comparison import (
    ComparisonRequest,
    ComparisonResponse,
    ComparisonStatus,
    PaperEvidenceSummary,
)
from app.models.rag import RAGSource

INSUFFICIENT_COMPARISON_EVIDENCE = (
    "The retrieved research evidence is insufficient "
    "to establish the requested comparison."
)

INVALID_COMPARISON_CITATIONS = (
    "The generated comparison could not be validated "
    "against the retrieved research sources."
)


class ComparisonService:
    """Orchestrate evidence-grounded multi-paper comparisons."""

    def __init__(
        self,
        document_resolver: DocumentIdentityResolver | None = None,
        query_planner: ComparisonQueryPlanner | None = None,
        paper_retriever: IndependentPaperRetriever | None = None,
        evidence_allocator: BalancedEvidenceAllocator | None = None,
        context_builder: ComparisonContextBuilder | None = None,
        generation_service: ComparisonGenerationService | None = None,
        evidence_assessor: ComparisonEvidenceAssessor | None = None,
    ):
        self.document_resolver = (
            document_resolver
            if document_resolver is not None
            else DocumentIdentityResolver()
        )

        self.query_planner = (
            query_planner if query_planner is not None else ComparisonQueryPlanner()
        )

        self.paper_retriever = (
            paper_retriever
            if paper_retriever is not None
            else IndependentPaperRetriever()
        )

        self.evidence_allocator = (
            evidence_allocator
            if evidence_allocator is not None
            else BalancedEvidenceAllocator()
        )

        self.context_builder = (
            context_builder
            if context_builder is not None
            else ComparisonContextBuilder()
        )

        self.generation_service = (
            generation_service
            if generation_service is not None
            else ComparisonGenerationService()
        )

        self.evidence_assessor = (
            evidence_assessor
            if evidence_assessor is not None
            else ComparisonEvidenceAssessor()
        )

    @staticmethod
    def build_evidence_summaries(
        allocation: EvidenceAllocationResult,
        context: ComparisonContextResult,
        cited_sources: list[RAGSource],
    ) -> list[PaperEvidenceSummary]:
        context_counts = Counter(source.document_id for source in context.sources)

        cited_counts = Counter(source.document_id for source in cited_sources)

        return [
            PaperEvidenceSummary(
                document_id=item.document_id,
                retrieved_chunks=item.raw_chunks,
                context_chunks=context_counts[item.document_id],
                cited_chunks=cited_counts[item.document_id],
                retrieval_time_ms=item.retrieval_time_ms,
            )
            for item in allocation.allocations
        ]

    @staticmethod
    def select_cited_sources(
        context: ComparisonContextResult,
        cited_source_ids: list[int],
    ) -> list[RAGSource]:
        selected_ids = set(cited_source_ids)

        return [
            source.model_copy(deep=True)
            for source in context.sources
            if source.source_id in selected_ids
        ]

    def compare(
        self,
        request: ComparisonRequest,
    ) -> ComparisonResponse:
        started = perf_counter()

        papers = self.document_resolver.resolve(request.document_ids)

        plan = self.query_planner.plan(request)

        retrieval = self.paper_retriever.retrieve(
            request,
            plan,
        )

        allocation = self.evidence_allocator.allocate(retrieval)

        context = self.context_builder.build(
            request,
            papers,
            allocation,
        )

        if not context.has_evidence:
            return ComparisonResponse(
                question=request.query,
                status=ComparisonStatus.INSUFFICIENT_EVIDENCE,
                model=settings.GEMINI_MODEL,
                retrieval_strategy=request.retrieval_strategy,
                papers=papers,
                dimensions=list(request.dimensions),
                evidence=self.build_evidence_summaries(
                    allocation,
                    context,
                    [],
                ),
                summary=INSUFFICIENT_COMPARISON_EVIDENCE,
                limitations=["No evidence was available in the comparison context."],
                retrieval_time_ms=retrieval.retrieval_time_ms,
                total_time_ms=(perf_counter() - started) * 1000,
                generation_performed=False,
            )

        generation = self.generation_service.generate(
            request,
            context,
        )

        assessment = self.evidence_assessor.assess(
            request,
            context,
            generation.generated,
        )

        status = assessment.status

        comparisons = []
        sources = []

        if status == ComparisonStatus.INVALID_CITATIONS:
            summary = INVALID_COMPARISON_CITATIONS

        elif status == ComparisonStatus.INSUFFICIENT_EVIDENCE:
            summary = INSUFFICIENT_COMPARISON_EVIDENCE

        else:
            comparisons = [
                comparison.model_copy(deep=True)
                for comparison in generation.generated.comparisons
            ]

            sources = self.select_cited_sources(
                context,
                assessment.cited_source_ids,
            )

            summary = generation.generated.summary

        return ComparisonResponse(
            question=request.query,
            status=status,
            model=generation.model,
            retrieval_strategy=request.retrieval_strategy,
            papers=papers,
            dimensions=list(request.dimensions),
            comparisons=comparisons,
            evidence=self.build_evidence_summaries(
                allocation,
                context,
                sources,
            ),
            sources=sources,
            summary=summary,
            limitations=list(assessment.limitations),
            retrieval_time_ms=retrieval.retrieval_time_ms,
            generation_time_ms=generation.generation_time_ms,
            total_time_ms=(perf_counter() - started) * 1000,
            generation_performed=True,
            usage=generation.usage,
        )
