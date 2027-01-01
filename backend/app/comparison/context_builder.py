import json
from time import perf_counter

from pydantic import Field, model_validator

from app.comparison.evidence_allocator import (
    AllocatedEvidence,
    DimensionEvidenceMatch,
    EvidenceAllocationResult,
)
from app.core.config import settings
from app.models.comparison import (
    ComparisonDimension,
    ComparisonModel,
    ComparisonPaper,
    ComparisonRequest,
    DocumentID,
    Duration,
    PositiveSourceID,
)
from app.models.rag import RAGSource


class ComparisonContextError(RuntimeError):
    """Comparison context construction failed."""


class ContextSourceMapping(ComparisonModel):
    """Associate a global citation ID with dimension-specific matches."""

    source_id: PositiveSourceID
    document_id: DocumentID

    matches: list[DimensionEvidenceMatch] = Field(
        min_length=1,
        max_length=8,
    )

    @property
    def dimensions(self) -> list[ComparisonDimension]:
        return [match.dimension for match in self.matches]


class PaperContextSummary(ComparisonModel):
    """Describe the evidence included for an individual paper."""

    document_id: DocumentID

    allocated_chunks: int = Field(ge=0)
    context_chunks: int = Field(ge=0)

    character_budget: int = Field(ge=0)
    used_characters: int = Field(ge=0)

    covered_dimensions: list[ComparisonDimension] = Field(
        default_factory=list,
        max_length=8,
    )

    missing_dimensions: list[ComparisonDimension] = Field(
        default_factory=list,
        max_length=8,
    )

    @property
    def skipped_chunks(self) -> int:
        return self.allocated_chunks - self.context_chunks

    @model_validator(mode="after")
    def validate_summary(self):
        if self.context_chunks > self.allocated_chunks:
            raise ValueError("Context exceeds allocated evidence.")

        if self.used_characters > self.character_budget:
            raise ValueError("Paper context budget exceeded.")

        covered = set(self.covered_dimensions)
        missing = set(self.missing_dimensions)

        if len(covered) != len(self.covered_dimensions):
            raise ValueError("Duplicate covered dimensions.")

        if len(missing) != len(self.missing_dimensions):
            raise ValueError("Duplicate missing dimensions.")

        if covered & missing:
            raise ValueError("Overlapping dimension coverage.")

        return self


class ComparisonContextResult(ComparisonModel):
    """Serialized context and its traceable citation registry."""

    context: str = Field(min_length=1)

    sources: list[RAGSource] = Field(
        default_factory=list,
        max_length=50,
    )

    source_mappings: list[ContextSourceMapping] = Field(
        default_factory=list,
        max_length=50,
    )

    paper_summaries: list[PaperContextSummary] = Field(
        min_length=2,
        max_length=5,
    )

    max_context_chars: int = Field(gt=0)

    context_build_time_ms: Duration

    @property
    def total_context_characters(self) -> int:
        return len(self.context)

    @property
    def total_context_chunks(self) -> int:
        return len(self.sources)

    @property
    def total_allocated_chunks(self) -> int:
        return sum(paper.allocated_chunks for paper in self.paper_summaries)

    @property
    def total_skipped_chunks(self) -> int:
        return self.total_allocated_chunks - self.total_context_chunks

    @property
    def has_evidence(self) -> bool:
        return bool(self.sources)

    @model_validator(mode="after")
    def validate_context(self):
        if self.total_context_characters > self.max_context_chars:
            raise ValueError("Serialized context limit exceeded.")

        expected_ids = list(range(1, len(self.sources) + 1))

        if [source.source_id for source in self.sources] != expected_ids:
            raise ValueError("Source IDs must be contiguous.")

        if [mapping.source_id for mapping in self.source_mappings] != expected_ids:
            raise ValueError("Source mapping IDs are inconsistent.")

        paper_ids = [paper.document_id for paper in self.paper_summaries]

        if len(paper_ids) != len(set(paper_ids)):
            raise ValueError("Duplicate paper summaries.")

        for source, mapping in zip(
            self.sources,
            self.source_mappings,
            strict=True,
        ):
            if source.document_id != mapping.document_id:
                raise ValueError("Source mapping ownership mismatch.")

            if source.document_id not in paper_ids:
                raise ValueError("Source belongs to an unknown paper.")

        for paper in self.paper_summaries:
            count = sum(
                source.document_id == paper.document_id for source in self.sources
            )

            if count != paper.context_chunks:
                raise ValueError("Paper source count mismatch.")

        return self


class ComparisonContextBuilder:
    """Build bounded, paper-aware JSON research context."""

    def __init__(
        self,
        max_context_chars: int | None = None,
    ):
        limit = (
            max_context_chars
            if max_context_chars is not None
            else settings.RAG_MAX_CONTEXT_CHARS
        )

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("max_context_chars must be a positive integer.")

        self.max_context_chars = limit

    @staticmethod
    def serialize(payload: dict) -> str:
        return json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )

    @staticmethod
    def validate_inputs(
        request: ComparisonRequest,
        papers: list[ComparisonPaper],
        allocation: EvidenceAllocationResult,
    ) -> None:
        if [paper.document_id for paper in papers] != request.document_ids:
            raise ComparisonContextError(
                "Resolved papers do not match requested papers."
            )

        if allocation.document_ids != request.document_ids:
            raise ComparisonContextError(
                "Allocation paper identities do not match request."
            )

        if allocation.dimensions != request.dimensions:
            raise ComparisonContextError("Allocation dimensions do not match request.")

        for paper, allocated in zip(
            papers,
            allocation.allocations,
            strict=True,
        ):
            if allocated.document_id != paper.document_id:
                raise ComparisonContextError("Paper allocation ownership mismatch.")

            for item in allocated.evidence:
                if item.chunk.document_id != paper.document_id:
                    raise ComparisonContextError(
                        "Evidence belongs to a different paper."
                    )

                if item.chunk.filename != paper.filename:
                    raise ComparisonContextError(
                        "Evidence filename does not match resolved paper."
                    )

                if not set(item.dimensions).issubset(request.dimensions):
                    raise ComparisonContextError(
                        "Evidence contains an unexpected dimension."
                    )

    @staticmethod
    def build_evidence_block(
        item: AllocatedEvidence,
        source_id: int,
    ) -> dict:
        chunk = item.chunk

        block = {
            "source_id": source_id,
            "page": chunk.page_number,
            "dimensions": [dimension.value for dimension in item.dimensions],
            "text": chunk.text,
        }

        if chunk.section is not None:
            block["section"] = {
                "title": chunk.section.title,
                "number": chunk.section.number,
                "section_type": (chunk.section.section_type.value),
                "path": chunk.section.path,
            }

        return block

    @staticmethod
    def build_source(
        item: AllocatedEvidence,
        source_id: int,
    ) -> RAGSource:
        chunk = item.chunk

        return RAGSource(
            source_id=source_id,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_number=chunk.page_number,
            text=chunk.text,
            score=chunk.score,
            citation=chunk.citation,
            provenance=(
                chunk.provenance.model_copy(deep=True)
                if chunk.provenance is not None
                else None
            ),
            section=(
                chunk.section.model_copy(deep=True)
                if chunk.section is not None
                else None
            ),
        )

    def build(
        self,
        request: ComparisonRequest,
        papers: list[ComparisonPaper],
        allocation: EvidenceAllocationResult,
    ) -> ComparisonContextResult:
        started = perf_counter()

        self.validate_inputs(
            request,
            papers,
            allocation,
        )

        payload = {
            "question": request.query,
            "dimensions": [dimension.value for dimension in request.dimensions],
            "papers": [
                {
                    "paper_id": f"P{index}",
                    "document_id": paper.document_id,
                    "filename": paper.filename,
                    "evidence": [],
                }
                for index, paper in enumerate(
                    papers,
                    start=1,
                )
            ],
        }

        base_characters = len(self.serialize(payload))

        if base_characters > self.max_context_chars:
            raise ComparisonContextError(
                "Paper metadata exceeds serialized context limit."
            )

        available_characters = self.max_context_chars - base_characters

        base_budget, remainder = divmod(
            available_characters,
            len(papers),
        )

        sources = []
        mappings = []
        summaries = []

        for index, allocated in enumerate(allocation.allocations):
            character_budget = base_budget + int(index < remainder)

            used_characters = 0
            covered = set()

            paper_payload = payload["papers"][index]

            for item in allocated.evidence:
                source_id = len(sources) + 1

                block = self.build_evidence_block(
                    item,
                    source_id,
                )

                block_characters = len(self.serialize(block))

                # An existing array element requires a comma.
                separator_characters = int(bool(paper_payload["evidence"]))

                additional_characters = block_characters + separator_characters

                if used_characters + additional_characters > character_budget:
                    continue

                source = self.build_source(
                    item,
                    source_id,
                )

                mapping = ContextSourceMapping(
                    source_id=source_id,
                    document_id=allocated.document_id,
                    matches=[match.model_copy(deep=True) for match in item.matches],
                )

                paper_payload["evidence"].append(block)

                sources.append(source)
                mappings.append(mapping)

                used_characters += additional_characters

                covered.update(item.dimensions)

            summaries.append(
                PaperContextSummary(
                    document_id=allocated.document_id,
                    allocated_chunks=allocated.selected_chunks,
                    context_chunks=len(paper_payload["evidence"]),
                    character_budget=character_budget,
                    used_characters=used_characters,
                    covered_dimensions=[
                        dimension
                        for dimension in request.dimensions
                        if dimension in covered
                    ],
                    missing_dimensions=[
                        dimension
                        for dimension in request.dimensions
                        if dimension not in covered
                    ],
                )
            )

        context = self.serialize(payload)

        return ComparisonContextResult(
            context=context,
            sources=sources,
            source_mappings=mappings,
            paper_summaries=summaries,
            max_context_chars=self.max_context_chars,
            context_build_time_ms=(perf_counter() - started) * 1000,
        )
