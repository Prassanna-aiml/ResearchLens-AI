from collections.abc import Sequence
from dataclasses import dataclass

from app.evaluation.dataset_models import GroundTruthEvidence
from app.evaluation.evidence_matcher import TextEvidenceMatcher
from app.models.visual import VisualAsset


@dataclass(frozen=True, slots=True)
class VisualEvidenceMatch:
    rank: int
    asset_id: str
    document_id: str
    page_number: int
    label: str
    matched_evidence_ids: tuple[str, ...]

    @property
    def is_relevant(self) -> bool:
        return bool(self.matched_evidence_ids)


class VisualEvidenceMatcher:
    @staticmethod
    def matches(
        asset: VisualAsset,
        evidence: GroundTruthEvidence,
    ) -> bool:
        if evidence.modality.value not in {"figure", "table"}:
            return False

        if asset.document_id != evidence.document_id:
            return False

        if asset.page_number != evidence.page_number:
            return False

        if asset.visual_type.value != evidence.modality.value:
            return False

        normalize = TextEvidenceMatcher.normalize

        expected_label = normalize(evidence.visual_label or "")
        actual_label = normalize(asset.label or "")

        if not expected_label or actual_label != expected_label:
            return False

        reference = normalize(evidence.reference_text)

        return bool(reference and reference in normalize(asset.caption or ""))

    @classmethod
    def match_ranked(
        cls,
        assets: Sequence[VisualAsset],
        evidence: Sequence[GroundTruthEvidence],
    ) -> tuple[VisualEvidenceMatch, ...]:
        return tuple(
            VisualEvidenceMatch(
                rank=rank,
                asset_id=asset.asset_id,
                document_id=asset.document_id,
                page_number=asset.page_number,
                label=asset.label,
                matched_evidence_ids=tuple(
                    item.evidence_id for item in evidence if cls.matches(asset, item)
                ),
            )
            for rank, asset in enumerate(assets, start=1)
        )
