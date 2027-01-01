from math import isfinite
from time import perf_counter

from pydantic import Field, model_validator

from app.comparison.paper_retrieval import (
    ComparisonRetrievalResult,
    PaperRetrievalResult,
)
from app.core.config import settings
from app.models.comparison import (
    ComparisonDimension,
    ComparisonModel,
    DocumentID,
    Duration,
)
from app.models.retrieval import (
    RetrievalProvenance,
    RetrievedChunk,
)


class EvidenceAllocationError(RuntimeError):
    """Invalid or inconsistent comparison evidence."""


class DimensionEvidenceMatch(ComparisonModel):
    """Retrieval metadata for a specific comparison dimension."""

    dimension: ComparisonDimension

    rank: int = Field(
        strict=True,
        ge=1,
        le=10,
    )

    score: float = Field(
        allow_inf_nan=False,
    )

    provenance: RetrievalProvenance | None = None


class AllocatedEvidence(ComparisonModel):
    """Unique evidence with all dimension associations."""

    chunk: RetrievedChunk

    matches: list[DimensionEvidenceMatch] = Field(
        min_length=1,
        max_length=8,
    )

    @property
    def character_count(self) -> int:
        return len(self.chunk.text)

    @property
    def dimensions(self) -> list[ComparisonDimension]:
        return [match.dimension for match in self.matches]

    @model_validator(mode="after")
    def validate_evidence(self):
        if not self.chunk.text.strip():
            raise ValueError("Evidence text cannot be empty.")

        if not isfinite(self.chunk.score):
            raise ValueError("Evidence score must be finite.")

        dimensions = self.dimensions

        if len(dimensions) != len(set(dimensions)):
            raise ValueError("Duplicate evidence dimensions.")

        return self


class PaperEvidenceAllocation(ComparisonModel):
    """Selected evidence and allocation statistics for one paper."""

    document_id: DocumentID

    raw_chunks: int = Field(ge=0)

    unique_chunks: int = Field(ge=0)

    chunk_budget: int = Field(
        ge=1,
        le=10,
    )

    character_budget: int = Field(ge=0)

    retrieval_time_ms: Duration = 0

    evidence: list[AllocatedEvidence] = Field(
        default_factory=list,
        max_length=10,
    )

    @property
    def duplicate_chunks(self) -> int:
        return self.raw_chunks - self.unique_chunks

    @property
    def selected_chunks(self) -> int:
        return len(self.evidence)

    @property
    def omitted_chunks(self) -> int:
        return self.unique_chunks - self.selected_chunks

    @property
    def used_characters(self) -> int:
        return sum(item.character_count for item in self.evidence)

    @property
    def covered_dimensions(self) -> list[ComparisonDimension]:
        return list(
            dict.fromkeys(
                dimension for item in self.evidence for dimension in item.dimensions
            )
        )

    @model_validator(mode="after")
    def validate_allocation(self):
        if self.unique_chunks > self.raw_chunks:
            raise ValueError("Unique chunks cannot exceed raw chunks.")

        if self.selected_chunks > self.unique_chunks:
            raise ValueError("Selected chunks cannot exceed unique chunks.")

        if self.selected_chunks > self.chunk_budget:
            raise ValueError("Paper chunk budget exceeded.")

        if self.used_characters > self.character_budget:
            raise ValueError("Paper character budget exceeded.")

        chunk_ids = set()
        point_ids = set()

        for item in self.evidence:
            chunk = item.chunk

            if chunk.document_id != self.document_id:
                raise ValueError("Allocated evidence belongs to another paper.")

            if chunk.chunk_id in chunk_ids:
                raise ValueError("Duplicate allocated chunk ID.")

            if chunk.point_id in point_ids:
                raise ValueError("Duplicate allocated point ID.")

            chunk_ids.add(chunk.chunk_id)
            point_ids.add(chunk.point_id)

        return self


class EvidenceAllocationResult(ComparisonModel):
    """Balanced evidence pools for the complete comparison."""

    document_ids: list[DocumentID] = Field(
        min_length=2,
        max_length=5,
    )

    dimensions: list[ComparisonDimension] = Field(
        min_length=1,
        max_length=8,
    )

    allocations: list[PaperEvidenceAllocation] = Field(
        min_length=2,
        max_length=5,
    )

    max_chunks_per_paper: int = Field(
        ge=1,
        le=10,
    )

    max_context_chars: int = Field(gt=0)

    allocation_time_ms: Duration

    @property
    def total_raw_chunks(self) -> int:
        return sum(item.raw_chunks for item in self.allocations)

    @property
    def total_unique_chunks(self) -> int:
        return sum(item.unique_chunks for item in self.allocations)

    @property
    def total_duplicate_chunks(self) -> int:
        return self.total_raw_chunks - self.total_unique_chunks

    @property
    def total_selected_chunks(self) -> int:
        return sum(item.selected_chunks for item in self.allocations)

    @property
    def total_omitted_chunks(self) -> int:
        return self.total_unique_chunks - self.total_selected_chunks

    @property
    def total_used_characters(self) -> int:
        return sum(item.used_characters for item in self.allocations)

    @model_validator(mode="after")
    def validate_result(self):
        if len(self.document_ids) != len(set(self.document_ids)):
            raise ValueError("Duplicate paper IDs.")

        if len(self.dimensions) != len(set(self.dimensions)):
            raise ValueError("Duplicate dimensions.")

        actual_ids = [item.document_id for item in self.allocations]

        if actual_ids != self.document_ids:
            raise ValueError("Allocations must preserve requested paper order.")

        if (
            sum(item.character_budget for item in self.allocations)
            > self.max_context_chars
        ):
            raise ValueError("Combined paper budgets exceed context limit.")

        if self.total_used_characters > self.max_context_chars:
            raise ValueError("Global character budget exceeded.")

        for allocation in self.allocations:
            if allocation.chunk_budget != self.max_chunks_per_paper:
                raise ValueError("Inconsistent paper chunk budget.")

            if not set(allocation.covered_dimensions).issubset(self.dimensions):
                raise ValueError("Unexpected evidence dimension.")

        return self


class BalancedEvidenceAllocator:
    """Deduplicate and fairly allocate multi-paper evidence."""

    MAX_CHUNKS_PER_PAPER = 10

    def __init__(
        self,
        max_chunks_per_paper: int = 10,
        max_context_chars: int | None = None,
    ):
        if (
            isinstance(max_chunks_per_paper, bool)
            or not isinstance(max_chunks_per_paper, int)
            or not 1 <= max_chunks_per_paper <= self.MAX_CHUNKS_PER_PAPER
        ):
            raise ValueError("max_chunks_per_paper must be between 1 and 10.")

        context_limit = (
            max_context_chars
            if max_context_chars is not None
            else settings.RAG_MAX_CONTEXT_CHARS
        )

        if (
            isinstance(context_limit, bool)
            or not isinstance(context_limit, int)
            or context_limit <= 0
        ):
            raise ValueError("max_context_chars must be a positive integer.")

        self.max_chunks_per_paper = max_chunks_per_paper
        self.max_context_chars = context_limit

    @staticmethod
    def chunk_identity(chunk: RetrievedChunk) -> dict:
        """Compare stable metadata, excluding query-specific scores."""

        return chunk.model_dump(
            exclude={
                "score",
                "provenance",
            }
        )

    def deduplicate(
        self,
        results: list[PaperRetrievalResult],
    ) -> dict[str, AllocatedEvidence]:
        """Merge repeated chunks while preserving every match."""

        candidates: dict[str, AllocatedEvidence] = {}
        point_owners: dict[str, str] = {}

        for result in results:
            for rank, chunk in enumerate(
                result.chunks,
                start=1,
            ):
                existing_owner = point_owners.get(chunk.point_id)

                if existing_owner is not None and existing_owner != chunk.chunk_id:
                    raise EvidenceAllocationError(
                        "Point ID maps to multiple chunk IDs."
                    )

                point_owners[chunk.point_id] = chunk.chunk_id

                match = DimensionEvidenceMatch(
                    dimension=result.dimension,
                    rank=rank,
                    score=chunk.score,
                    provenance=(
                        chunk.provenance.model_copy(deep=True)
                        if chunk.provenance is not None
                        else None
                    ),
                )

                existing = candidates.get(chunk.chunk_id)

                if existing is None:
                    candidates[chunk.chunk_id] = AllocatedEvidence(
                        chunk=chunk.model_copy(deep=True),
                        matches=[match],
                    )

                    continue

                if self.chunk_identity(existing.chunk) != self.chunk_identity(chunk):
                    raise EvidenceAllocationError(
                        "Conflicting metadata for repeated evidence."
                    )

                if result.dimension in existing.dimensions:
                    raise EvidenceAllocationError(
                        "Repeated evidence within the same dimension."
                    )

                candidates[chunk.chunk_id] = AllocatedEvidence(
                    chunk=existing.chunk,
                    matches=[
                        *existing.matches,
                        match,
                    ],
                )

        return candidates

    def select_evidence(
        self,
        results: list[PaperRetrievalResult],
        candidates: dict[str, AllocatedEvidence],
        character_budget: int,
    ) -> list[AllocatedEvidence]:
        """Select evidence using dimension-aware round-robin."""

        selected: list[AllocatedEvidence] = []
        selected_ids: set[str] = set()

        used_characters = 0

        positions = [0] * len(results)

        while len(selected) < self.max_chunks_per_paper:
            made_progress = False

            for index, result in enumerate(results):
                if len(selected) >= self.max_chunks_per_paper:
                    break

                while positions[index] < len(result.chunks):
                    chunk = result.chunks[positions[index]]

                    positions[index] += 1

                    if chunk.chunk_id in selected_ids:
                        continue

                    candidate = candidates[chunk.chunk_id]

                    if used_characters + candidate.character_count > character_budget:
                        continue

                    selected.append(candidate)

                    selected_ids.add(chunk.chunk_id)

                    used_characters += candidate.character_count

                    made_progress = True

                    break

            if not made_progress:
                break

        return selected

    def allocate(
        self,
        retrieval: ComparisonRetrievalResult,
    ) -> EvidenceAllocationResult:
        """Allocate evidence independently for every selected paper."""

        started = perf_counter()

        paper_count = len(retrieval.document_ids)

        base_budget, remainder = divmod(
            self.max_context_chars,
            paper_count,
        )

        allocations = []

        for index, document_id in enumerate(retrieval.document_ids):
            character_budget = base_budget + int(index < remainder)

            results = retrieval.results_for_paper(document_id)

            candidates = self.deduplicate(results)

            selected = self.select_evidence(
                results=results,
                candidates=candidates,
                character_budget=character_budget,
            )

            allocation = PaperEvidenceAllocation(
                document_id=document_id,
                raw_chunks=sum(result.retrieved_chunks for result in results),
                unique_chunks=len(candidates),
                chunk_budget=self.max_chunks_per_paper,
                character_budget=character_budget,
                retrieval_time_ms=sum(result.retrieval_time_ms for result in results),
                evidence=selected,
            )

            allocations.append(allocation)

        return EvidenceAllocationResult(
            document_ids=retrieval.document_ids,
            dimensions=retrieval.dimensions,
            allocations=allocations,
            max_chunks_per_paper=self.max_chunks_per_paper,
            max_context_chars=self.max_context_chars,
            allocation_time_ms=(perf_counter() - started) * 1000,
        )
