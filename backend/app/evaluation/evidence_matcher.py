import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from app.evaluation.dataset_models import GroundTruthEvidence
from app.models.retrieval import RetrievedChunk


@dataclass(frozen=True, slots=True)
class EvidenceMatch:
    rank: int
    chunk_id: str
    document_id: str
    page_number: int
    matched_evidence_ids: tuple[str, ...]
    relevance_grade: int

    @property
    def is_relevant(self) -> bool:
        return bool(self.matched_evidence_ids)


class TextEvidenceMatcher:
    @staticmethod
    def normalize(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("\u00ad", "")
        return re.sub(r"\s+", " ", text).strip().casefold()

    @classmethod
    def matches(
        cls,
        chunk: RetrievedChunk,
        evidence: GroundTruthEvidence,
    ) -> bool:
        if evidence.modality.value != "text":
            return False

        if chunk.document_id != evidence.document_id:
            return False

        if chunk.page_number != evidence.page_number:
            return False

        reference = cls.normalize(evidence.reference_text)
        text = cls.normalize(chunk.text)

        return bool(reference and reference in text)

    @classmethod
    def match_ranked(
        cls,
        chunks: Sequence[RetrievedChunk],
        evidence: Sequence[GroundTruthEvidence],
    ) -> list[EvidenceMatch]:
        results: list[EvidenceMatch] = []

        for rank, chunk in enumerate(chunks, start=1):
            matched = [item for item in evidence if cls.matches(chunk, item)]

            results.append(
                EvidenceMatch(
                    rank=rank,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    page_number=chunk.page_number,
                    matched_evidence_ids=tuple(item.evidence_id for item in matched),
                    relevance_grade=max(
                        (item.relevance_grade for item in matched),
                        default=0,
                    ),
                )
            )

        return results
