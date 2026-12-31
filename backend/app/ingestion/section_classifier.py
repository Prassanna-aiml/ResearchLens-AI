import re
from enum import Enum

from app.ingestion.section_detector import (
    normalize_heading,
    split_heading,
)


class SectionType(str, Enum):
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    RELATED_WORK = "related_work"
    METHODOLOGY = "methodology"
    EXPERIMENTS = "experiments"
    RESULTS = "results"
    DISCUSSION = "discussion"
    LIMITATIONS = "limitations"
    CONCLUSION = "conclusion"
    ACKNOWLEDGEMENTS = "acknowledgements"
    REFERENCES = "references"
    APPENDIX = "appendix"
    UNKNOWN = "unknown"


SECTION_ALIASES = {
    SectionType.ABSTRACT: {
        "abstract",
        "summary",
        "executive summary",
    },
    SectionType.INTRODUCTION: {
        "introduction",
        "motivation",
        "overview",
        "problem statement",
    },
    SectionType.RELATED_WORK: {
        "background",
        "related work",
        "related works",
        "literature review",
        "prior work",
        "previous work",
        "preliminaries",
    },
    SectionType.METHODOLOGY: {
        "method",
        "methods",
        "methodology",
        "materials and methods",
        "proposed method",
        "proposed approach",
        "approach",
        "model architecture",
        "architecture",
        "system architecture",
        "framework",
        "proposed framework",
        "algorithm",
        "algorithms",
    },
    SectionType.EXPERIMENTS: {
        "experiments",
        "experimental setup",
        "experimental design",
        "experimental settings",
        "experimental methodology",
        "training",
        "implementation details",
        "datasets",
        "evaluation protocol",
    },
    SectionType.RESULTS: {
        "results",
        "experimental results",
        "evaluation",
        "performance evaluation",
        "results and discussion",
        "findings",
        "ablation study",
        "ablation studies",
    },
    SectionType.DISCUSSION: {
        "discussion",
        "analysis",
        "error analysis",
        "qualitative analysis",
        "quantitative analysis",
    },
    SectionType.LIMITATIONS: {
        "limitations",
        "threats to validity",
        "challenges and limitations",
    },
    SectionType.CONCLUSION: {
        "conclusion",
        "conclusions",
        "future work",
        "conclusion and future work",
        "conclusions and future work",
        "concluding remarks",
    },
    SectionType.ACKNOWLEDGEMENTS: {
        "acknowledgements",
        "acknowledgments",
        "acknowledgement",
        "acknowledgment",
    },
    SectionType.REFERENCES: {
        "references",
        "bibliography",
        "works cited",
    },
    SectionType.APPENDIX: {
        "appendix",
        "appendices",
        "supplementary material",
        "supplementary materials",
        "supplementary information",
    },
}


class SectionClassifier:

    def classify(
        self,
        title: str,
        parent_type: SectionType | None = None,
    ) -> SectionType:

        _, clean_title = split_heading(title)

        normalized = normalize_heading(
            clean_title
        ).strip(" :.")

        if not normalized:
            return SectionType.UNKNOWN

        for section_type, aliases in (
            SECTION_ALIASES.items()
        ):
            if normalized in aliases:
                return section_type

        if re.fullmatch(
            r"appendix(?:\s+[a-z0-9]+)?"
            r"(?:\s*[:.-]\s*.+)?",
            normalized,
        ):
            return SectionType.APPENDIX

        if parent_type is not None:
            return parent_type

        return SectionType.UNKNOWN
