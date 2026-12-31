from time import perf_counter

from app.core.config import settings
from app.models.multimodal_rag import MultimodalRAGRequest
from app.models.multimodal_response import MultimodalRAGResponse
from app.models.rag import TokenUsage
from app.multimodal.citation_normalizer import normalize_citations
from app.multimodal.citation_validator import (
    MultimodalCitationValidator,
)
from app.multimodal.multimodal_context_builder import (
    MultimodalContextBuilder,
)
from app.multimodal.retrieval_orchestrator import (
    MultimodalRetrievalOrchestrator,
)
from app.services.multimodal_llm_service import (
    MultimodalLLMService,
)


class MultimodalRAGService:
    """Coordinate evidence retrieval and grounded generation."""

    INSUFFICIENT_EVIDENCE_ANSWER = (
        "I could not find sufficient evidence in the "
        "selected research papers to answer this question."
    )

    INVALID_CITATIONS_ANSWER = (
        "I could not produce an answer with valid "
        "references to the supplied research evidence."
    )

    def __init__(
        self,
        retrieval_service: (
            MultimodalRetrievalOrchestrator | None
        ) = None,
        context_builder: (
            MultimodalContextBuilder | None
        ) = None,
        llm_service: MultimodalLLMService | None = None,
        citation_validator: (
            MultimodalCitationValidator | None
        ) = None,
    ):
        self.retrieval_service = (
            retrieval_service
            if retrieval_service is not None
            else MultimodalRetrievalOrchestrator()
        )

        self.context_builder = (
            context_builder
            if context_builder is not None
            else MultimodalContextBuilder()
        )

        self.llm_service = (
            llm_service
            if llm_service is not None
            else MultimodalLLMService()
        )

        self.citation_validator = (
            citation_validator
            if citation_validator is not None
            else MultimodalCitationValidator()
        )

    def ask(
        self,
        request: MultimodalRAGRequest,
    ) -> MultimodalRAGResponse:

        started = perf_counter()

        # 1. Retrieve text and visual evidence.

        retrieval = self.retrieval_service.search(
            request
        )

        # 2. Construct bounded multimodal context.

        context_started = perf_counter()

        context = self.context_builder.build(
            retrieval
        )

        context_time_ms = round(
            (perf_counter() - context_started) * 1000,
            2,
        )

        metadata = context.metadata

        # 3. Default to abstention.

        status = "insufficient_evidence"

        answer = self.INSUFFICIENT_EVIDENCE_ANSWER

        model = settings.GEMINI_MODEL

        sources = []

        generation_performed = False

        generation_time_ms = 0.0

        usage = TokenUsage()

        # 4. Generate only when evidence is available.

        if metadata.total_sources > 0:

            generated = self.llm_service.generate(
                question=request.query,
                context=context,
            )

            generation_performed = True

            generation_time_ms = (
                generated.generation_time_ms
            )

            usage = generated.usage

            model = generated.model

            # 5. Normalize and validate generated citations.
            normalized_answer = normalize_citations(
                generated.text
            )

            validation = self.citation_validator.validate(
                answer=normalized_answer,
                available_source_ids=metadata.source_ids,
            )

            status = validation.status

            if status == "answered":

                answer = normalized_answer.strip()

                cited_ids = set(
                    validation.cited_source_ids
                )

                all_sources = (
                    metadata.text_sources
                    + metadata.visual_sources
                )

                sources = [
                    source
                    for source in all_sources
                    if source.source_id in cited_ids
                ]

            elif status == "invalid_citations":

                answer = self.INVALID_CITATIONS_ANSWER

        # 6. Return public metadata, not image bytes.

        return MultimodalRAGResponse(
            question=request.query,
            answer=answer,
            model=model,
            status=status,
            retrieval_strategy=request.retrieval_strategy,
            visual_strategy=request.visual_strategy,
            visual_enabled=request.include_visuals,
            sources=sources,
            cited_source_ids=[
                source.source_id
                for source in sources
            ],
            retrieved_text_chunks=(
                retrieval.total_text_results
            ),
            retrieved_visual_assets=(
                retrieval.total_visual_results
            ),
            context_text_sources=len(
                metadata.text_sources
            ),
            context_visual_sources=len(
                metadata.visual_sources
            ),
            used_text_sources=sum(
                source.modality == "text"
                for source in sources
            ),
            used_visual_sources=sum(
                source.modality == "visual"
                for source in sources
            ),
            skipped_text_sources=(
                metadata.skipped_text_sources
            ),
            skipped_visual_sources=(
                metadata.skipped_visual_sources
            ),
            total_image_bytes=(
                metadata.total_image_bytes
            ),
            retrieval_time_ms=(
                retrieval.retrieval_time_ms
            ),
            context_time_ms=context_time_ms,
            generation_time_ms=generation_time_ms,
            total_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
            generation_performed=generation_performed,
            usage=usage,
        )
