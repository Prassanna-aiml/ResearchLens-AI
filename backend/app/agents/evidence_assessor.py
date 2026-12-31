from dataclasses import dataclass

from app.agents.intent_classifier import ResearchIntentClassifier
from app.agents.state import AgentState
from app.models.agent import (
    AgentEvidenceStatus,
    AgentIntent,
    AgentTool,
)
from app.multimodal.visual_reference_parser import (
    parse_visual_references,
)


@dataclass(frozen=True)
class EvidenceAssessment:
    status: AgentEvidenceStatus
    reason: str


class ResearchEvidenceAssessor:
    """Assess research responses without additional LLM calls."""

    def assess(
        self,
        state: AgentState,
    ) -> EvidenceAssessment:
        routing = state["routing"]

        if routing is None:
            return EvidenceAssessment(
                AgentEvidenceStatus.INVALID,
                "Research routing decision is missing.",
            )

        if routing.tool == AgentTool.TEXT_RAG:
            response = state["text_response"]

            if state["multimodal_response"] is not None:
                return EvidenceAssessment(
                    AgentEvidenceStatus.INVALID,
                    "Unexpected multimodal response.",
                )
        else:
            response = state["multimodal_response"]

            if state["text_response"] is not None:
                return EvidenceAssessment(
                    AgentEvidenceStatus.INVALID,
                    "Unexpected text response.",
                )

        if response is None:
            return EvidenceAssessment(
                AgentEvidenceStatus.INVALID,
                "Research tool response is missing.",
            )

        if response.question != state["request"].query:
            return EvidenceAssessment(
                AgentEvidenceStatus.INVALID,
                "Response question does not match the request.",
            )

        if response.status == "invalid_citations":
            return EvidenceAssessment(
                AgentEvidenceStatus.INVALID,
                "Research response contains invalid citations.",
            )

        if response.status == "insufficient_evidence":
            return EvidenceAssessment(
                AgentEvidenceStatus.INSUFFICIENT,
                "Research tool reported insufficient evidence.",
            )

        if response.status != "answered":
            return EvidenceAssessment(
                AgentEvidenceStatus.INVALID,
                "Unexpected research response status.",
            )

        if not response.answer.strip() or not response.sources:
            return EvidenceAssessment(
                AgentEvidenceStatus.INVALID,
                "Answered response has no usable evidence.",
            )

        allowed_ids = set(
            state["request"].document_ids
        )

        for source in response.sources:
            if getattr(source, "modality", None) == "visual":
                document_id = source.asset.document_id
            else:
                document_id = source.document_id

            if allowed_ids and document_id not in allowed_ids:
                return EvidenceAssessment(
                    AgentEvidenceStatus.INVALID,
                    "Evidence falls outside the requested documents.",
                )

        if routing.intent == AgentIntent.VISUAL_RESEARCH:
            if routing.tool == AgentTool.TEXT_RAG:
                return EvidenceAssessment(
                    AgentEvidenceStatus.INSUFFICIENT,
                    "Visual evidence is required but unavailable.",
                )

            visual_sources = [
                source
                for source in response.sources
                if getattr(source, "modality", None) == "visual"
            ]

            if not visual_sources:
                return EvidenceAssessment(
                    AgentEvidenceStatus.INSUFFICIENT,
                    "No visual evidence was cited.",
                )

            normalized_query = (
                ResearchIntentClassifier.normalize_query(
                    state["request"].query
                )
            )

            references = parse_visual_references(
                normalized_query
            )

            available_labels = {
                (
                    source.asset.visual_type,
                    source.asset.label.casefold(),
                )
                for source in visual_sources
            }

            missing = [
                reference.label
                for reference in references
                if (
                    reference.visual_type,
                    reference.label.casefold(),
                ) not in available_labels
            ]

            if missing:
                labels = ", ".join(missing)

                return EvidenceAssessment(
                    AgentEvidenceStatus.INSUFFICIENT,
                    f"Requested visual evidence missing: {labels[:800]}",
                )

        return EvidenceAssessment(
            AgentEvidenceStatus.SUFFICIENT,
            "Research response contains the required cited evidence.",
        )
