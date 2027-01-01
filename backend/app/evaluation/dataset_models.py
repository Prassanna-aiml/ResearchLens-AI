from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

DocumentID = Annotated[
    str,
    StringConstraints(pattern=r"^[a-f0-9]{64}$"),
]

NonEmptyText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class EvaluationTask(StrEnum):
    TEXT = "text"
    MULTIMODAL = "multimodal"
    AGENTIC = "agentic"
    COMPARISON = "comparison"
    ABSTENTION = "abstention"


class QuestionDifficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class EvidenceModality(StrEnum):
    TEXT = "text"
    FIGURE = "figure"
    TABLE = "table"


class ExpectedOutcome(StrEnum):
    ANSWER = "answer"
    ABSTAIN = "abstain"


class EvaluationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReferencePaper(EvaluationModel):
    document_id: DocumentID
    arxiv_id: NonEmptyText
    title: NonEmptyText
    filename: NonEmptyText
    page_count: int = Field(gt=0, strict=True)


class GroundTruthEvidence(EvaluationModel):
    evidence_id: NonEmptyText
    document_id: DocumentID
    page_number: int = Field(gt=0, strict=True)
    modality: EvidenceModality = EvidenceModality.TEXT
    section: NonEmptyText | None = None
    reference_text: NonEmptyText
    visual_label: NonEmptyText | None = None
    relevance_grade: int = Field(default=2, ge=1, le=3, strict=True)

    @model_validator(mode="after")
    def validate_modality(self):
        if self.modality == EvidenceModality.TEXT:
            if self.visual_label is not None:
                raise ValueError("Text evidence cannot have a visual label.")
        elif self.visual_label is None:
            raise ValueError("Visual evidence requires a visual label.")

        return self


class ExpectedClaim(EvaluationModel):
    claim_id: NonEmptyText
    statement: NonEmptyText
    evidence_ids: list[NonEmptyText] = Field(min_length=1)
    required: bool = True

    @model_validator(mode="after")
    def validate_evidence_ids(self):
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("Duplicate evidence identifiers.")

        return self


class EvaluationCase(EvaluationModel):
    case_id: NonEmptyText
    task: EvaluationTask
    difficulty: QuestionDifficulty
    question: NonEmptyText

    document_ids: list[DocumentID] = Field(
        min_length=1,
        max_length=5,
    )

    expected_outcome: ExpectedOutcome = ExpectedOutcome.ANSWER

    reference_answer: NonEmptyText | None = None

    evidence: list[GroundTruthEvidence] = Field(default_factory=list)
    expected_claims: list[ExpectedClaim] = Field(default_factory=list)
    forbidden_claims: list[NonEmptyText] = Field(default_factory=list)

    expected_tool: Literal["text_rag", "multimodal_rag"] | None = None

    comparison_dimensions: list[
        Literal[
            "architecture",
            "methodology",
            "contributions",
            "experimental_results",
            "computational_complexity",
            "memory_efficiency",
            "limitations",
            "research_gaps",
        ]
    ] = Field(default_factory=list)

    tags: list[NonEmptyText] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_case(self):
        documents = set(self.document_ids)

        if len(documents) != len(self.document_ids):
            raise ValueError("Duplicate document identifiers.")

        evidence_ids = [item.evidence_id for item in self.evidence]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Duplicate evidence identifiers.")

        claim_ids = [item.claim_id for item in self.expected_claims]

        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("Duplicate claim identifiers.")

        for item in self.evidence:
            if item.document_id not in documents:
                raise ValueError("Evidence is outside the document scope.")

        for claim in self.expected_claims:
            if not set(claim.evidence_ids).issubset(evidence_ids):
                raise ValueError("Claim references unknown evidence.")

        if self.expected_outcome == ExpectedOutcome.ANSWER:
            if not self.reference_answer:
                raise ValueError("Answerable cases require a reference answer.")

            if not self.evidence or not self.expected_claims:
                raise ValueError("Answerable cases require evidence and claims.")

        else:
            if self.expected_claims or self.evidence:
                raise ValueError("Abstention cases cannot contain positive evidence.")

            if self.reference_answer is not None:
                raise ValueError("Abstention cases cannot have a reference answer.")

        if (
            self.task == EvaluationTask.ABSTENTION
            and self.expected_outcome != ExpectedOutcome.ABSTAIN
        ):
            raise ValueError("Abstention tasks must expect abstention.")

        if self.task == EvaluationTask.COMPARISON:
            if len(documents) < 2:
                raise ValueError("Comparison requires at least two papers.")

            if not self.comparison_dimensions:
                raise ValueError("Comparison requires dimensions.")

        elif self.comparison_dimensions:
            raise ValueError("Comparison dimensions require a comparison task.")

        if len(self.comparison_dimensions) != len(set(self.comparison_dimensions)):
            raise ValueError("Duplicate comparison dimensions.")

        if self.expected_tool is not None and self.task != EvaluationTask.AGENTIC:
            raise ValueError("Expected tool requires an agentic task.")

        if (
            self.task == EvaluationTask.MULTIMODAL
            and self.expected_outcome == ExpectedOutcome.ANSWER
            and not any(
                item.modality != EvidenceModality.TEXT for item in self.evidence
            )
        ):
            raise ValueError("Multimodal cases require visual evidence.")

        return self


class EvaluationDataset(EvaluationModel):
    schema_version: Literal[1] = 1
    dataset_name: NonEmptyText
    dataset_version: NonEmptyText
    description: NonEmptyText

    papers: list[ReferencePaper] = Field(min_length=1)
    cases: list[EvaluationCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dataset(self):
        registry = {paper.document_id: paper for paper in self.papers}

        if len(registry) != len(self.papers):
            raise ValueError("Duplicate reference papers.")

        case_ids = [case.case_id for case in self.cases]

        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Duplicate evaluation case identifiers.")

        for case in self.cases:
            if not set(case.document_ids).issubset(registry):
                raise ValueError("Case references an unknown paper.")

            for evidence in case.evidence:
                paper = registry[evidence.document_id]

                if evidence.page_number > paper.page_count:
                    raise ValueError("Evidence page exceeds paper page count.")

        return self
