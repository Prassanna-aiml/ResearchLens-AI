import re
import unicodedata

from app.models.agent import (
    AgentIntent,
    AgentRequest,
    AgentRoutingDecision,
    AgentTool,
)
from app.multimodal.visual_reference_parser import (
    parse_visual_references,
)


class ResearchIntentClassifier:
    """Classify research requests without external API calls."""

    VISUAL_PATTERN = re.compile(
        r"\b(?:"
        r"figures?|"
        r"tables?|"
        r"diagrams?|"
        r"charts?|"
        r"plots?|"
        r"graphs?|"
        r"images?|"
        r"illustrations?|"
        r"heatmaps?|"
        r"visualizations?|"
        r"visualisations?|"
        r"visuals?"
        r")\b"
    )

    NON_VISUAL_PHRASES = re.compile(
        r"\b(?:"
        r"figure(?:s|d)?\s+out|"
        r"figuring\s+out|"
        r"graph\s+neural\s+networks?|"
        r"knowledge\s+graphs?|"
        r"graph\s+theory|"
        r"graph\s+algorithms?|"
        r"computational\s+graphs?|"
        r"image\s+classification|"
        r"image\s+segmentation|"
        r"image\s+recognition|"
        r"image\s+processing|"
        r"image\s+generation|"
        r"hash\s+tables?|"
        r"database\s+tables?|"
        r"truth\s+tables?|"
        r"lookup\s+tables?"
        r")\b"
    )

    @staticmethod
    def normalize_query(query: str) -> str:
        normalized = unicodedata.normalize(
            "NFKC",
            query,
        )

        return " ".join(
            normalized.casefold().split()
        )

    def classify(
        self,
        request: AgentRequest,
    ) -> AgentRoutingDecision:
        query = self.normalize_query(request.query)

        references = parse_visual_references(query)

        if references:
            labels = ", ".join(
                reference.label
                for reference in references
            )

            return self._visual_decision(
                request,
                f"Explicit visual references: {labels[:800]}",
            )

        filtered_query = self.NON_VISUAL_PHRASES.sub(
            " ",
            query,
        )

        match = self.VISUAL_PATTERN.search(
            filtered_query
        )

        if match:
            return self._visual_decision(
                request,
                f"Visual evidence keyword: {match.group(0)}",
            )

        return AgentRoutingDecision(
            intent=AgentIntent.TEXT_RESEARCH,
            tool=AgentTool.TEXT_RAG,
            reason="No explicit visual evidence requirement detected.",
        )

    @staticmethod
    def _visual_decision(
        request: AgentRequest,
        reason: str,
    ) -> AgentRoutingDecision:
        if not request.allow_visuals:
            return AgentRoutingDecision(
                intent=AgentIntent.VISUAL_RESEARCH,
                tool=AgentTool.TEXT_RAG,
                reason=(
                    f"{reason}. "
                    "Visual retrieval disabled by user; "
                    "selected text-only fallback."
                ),
            )

        return AgentRoutingDecision(
            intent=AgentIntent.VISUAL_RESEARCH,
            tool=AgentTool.MULTIMODAL_RAG,
            reason=reason,
        )
