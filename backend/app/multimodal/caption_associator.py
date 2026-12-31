import math
from dataclasses import dataclass

from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualType,
)
from app.multimodal.caption_detector import CaptionCandidate


@dataclass(frozen=True)
class CaptionMatch:
    asset_id: str
    caption: CaptionCandidate
    score: float
    vertical_gap: float
    horizontal_overlap: float
    horizontal_alignment: float


class CaptionAssociator:
    def __init__(
        self,
        max_vertical_gap: float = 80.0,
        min_horizontal_overlap: float = 0.5,
        min_score: float = 0.55,
        ambiguity_margin: float = 0.05,
    ):
        if (
            not math.isfinite(max_vertical_gap)
            or max_vertical_gap <= 0
        ):
            raise ValueError(
                "Maximum vertical gap must be "
                "finite and positive."
            )

        for value in (
            min_horizontal_overlap,
            min_score,
            ambiguity_margin,
        ):
            if (
                not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    "Association thresholds must "
                    "be between zero and one."
                )

        self.max_vertical_gap = max_vertical_gap
        self.min_horizontal_overlap = min_horizontal_overlap
        self.min_score = min_score
        self.ambiguity_margin = ambiguity_margin

    @staticmethod
    def horizontal_overlap(
        first: BoundingBox,
        second: BoundingBox,
    ) -> float:
        overlap = max(
            0.0,
            min(first.x1, second.x1)
            - max(first.x0, second.x0),
        )

        denominator = min(
            first.x1 - first.x0,
            second.x1 - second.x0,
        )

        if denominator <= 0:
            return 0.0

        return min(
            1.0,
            overlap / denominator,
        )

    @staticmethod
    def horizontal_alignment(
        first: BoundingBox,
        second: BoundingBox,
    ) -> float:
        first_center = (
            first.x0 + first.x1
        ) / 2

        second_center = (
            second.x0 + second.x1
        ) / 2

        distance = abs(
            first_center - second_center
        )

        scale = (
            (first.x1 - first.x0)
            + (second.x1 - second.x0)
        ) / 2

        if scale <= 0:
            return 0.0

        return max(
            0.0,
            1.0 - distance / scale,
        )

    def evaluate_candidate(
        self,
        asset: VisualAsset,
        caption: CaptionCandidate,
    ) -> CaptionMatch | None:
        if asset.page_number != caption.page_number:
            return None

        if caption.visual_type != VisualType.FIGURE:
            return None

        if asset.visual_type == VisualType.TABLE:
            return None

        # Initial policy: figure captions must
        # appear below their visual regions.
        vertical_gap = (
            caption.bbox.y0
            - asset.bbox.y1
        )

        if not (
            0 <= vertical_gap <= self.max_vertical_gap
        ):
            return None

        overlap = self.horizontal_overlap(
            asset.bbox,
            caption.bbox,
        )

        if overlap < self.min_horizontal_overlap:
            return None

        alignment = self.horizontal_alignment(
            asset.bbox,
            caption.bbox,
        )

        proximity = (
            1.0
            - vertical_gap / self.max_vertical_gap
        )

        score = (
            0.50 * overlap
            + 0.35 * proximity
            + 0.15 * alignment
        )

        if score < self.min_score:
            return None

        return CaptionMatch(
            asset_id=asset.asset_id,
            caption=caption,
            score=score,
            vertical_gap=vertical_gap,
            horizontal_overlap=overlap,
            horizontal_alignment=alignment,
        )

    def associate(
        self,
        asset: VisualAsset,
        captions: list[CaptionCandidate],
    ) -> CaptionMatch | None:
        matches = []

        for caption in captions:
            match = self.evaluate_candidate(
                asset,
                caption,
            )

            if match is not None:
                matches.append(match)

        if not matches:
            return None

        matches.sort(
            key=lambda item: (
                -item.score,
                item.vertical_gap,
                item.caption.bbox.y0,
                item.caption.bbox.x0,
                item.caption.label,
            )
        )

        best = matches[0]

        if len(matches) > 1:
            difference = (
                best.score - matches[1].score
            )

            if difference <= self.ambiguity_margin:
                return None

        return best

    def associate_all(
        self,
        assets: list[VisualAsset],
        captions: list[CaptionCandidate],
    ) -> dict[str, CaptionMatch]:
        matches = {}
        seen_ids = set()

        captions_by_page = {}

        for caption in captions:
            captions_by_page.setdefault(
                caption.page_number,
                [],
            ).append(caption)

        for asset in assets:
            if asset.asset_id in seen_ids:
                raise ValueError(
                    "Duplicate visual asset ID."
                )

            seen_ids.add(asset.asset_id)

            match = self.associate(
                asset,
                captions_by_page.get(
                    asset.page_number,
                    [],
                ),
            )

            if match is not None:
                matches[asset.asset_id] = match

        return matches

    @staticmethod
    def enrich_asset(
        asset: VisualAsset,
        match: CaptionMatch,
    ) -> VisualAsset:
        if asset.asset_id != match.asset_id:
            raise ValueError(
                "Caption match asset ID mismatch."
            )

        if asset.page_number != match.caption.page_number:
            raise ValueError(
                "Caption match page mismatch."
            )

        payload = asset.model_dump()

        payload.update({
            "label": match.caption.label,
            "caption": match.caption.caption,
            "visual_type": match.caption.visual_type,
        })

        return VisualAsset.model_validate(payload)
