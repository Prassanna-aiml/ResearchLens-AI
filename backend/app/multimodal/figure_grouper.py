import hashlib
import json
from dataclasses import dataclass
from time import perf_counter

import pymupdf

from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionResult,
)
from app.multimodal.caption_associator import (
    CaptionAssociator,
    CaptionMatch,
)
from app.multimodal.raster_extractor import (
    ExtractedVisual,
    RasterImageExtractor,
)


@dataclass(frozen=True)
class GroupedVisual:
    visual: ExtractedVisual
    component_asset_ids: tuple[str, ...]


class FigureGrouper:
    def __init__(
        self,
        renderer: RasterImageExtractor | None = None,
    ):
        self.renderer = (
            renderer
            if renderer is not None
            else RasterImageExtractor()
        )

    @staticmethod
    def union_bbox(
        boxes: list[BoundingBox],
    ) -> BoundingBox:
        if not boxes:
            raise ValueError(
                "At least one bounding box is required."
            )

        return BoundingBox(
            x0=min(box.x0 for box in boxes),
            y0=min(box.y0 for box in boxes),
            x1=max(box.x1 for box in boxes),
            y1=max(box.y1 for box in boxes),
        )

    @staticmethod
    def caption_key(
        match: CaptionMatch,
    ) -> tuple:
        caption = match.caption

        return (
            caption.page_number,
            caption.label,
            caption.caption,
            caption.bbox.x0,
            caption.bbox.y0,
            caption.bbox.x1,
            caption.bbox.y1,
        )

    @staticmethod
    def generate_composite_id(
        document_id: str,
        page_number: int,
        component_ids: tuple[str, ...],
    ) -> str:
        identity = {
            "document_id": document_id,
            "page_number": page_number,
            "kind": "composite_figure",
            "component_asset_ids": sorted(
                component_ids
            ),
        }

        serialized = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def validate_component(
        item: ExtractedVisual,
        document_id: str,
        filename: str,
    ) -> None:
        asset = item.asset

        if asset.document_id != document_id:
            raise ValueError(
                "Visual component document ID mismatch."
            )

        if asset.filename != filename:
            raise ValueError(
                "Visual component filename mismatch."
            )

        if len(item.image_bytes) != asset.size_bytes:
            raise ValueError(
                "Visual component size mismatch."
            )

        checksum = hashlib.sha256(
            item.image_bytes
        ).hexdigest()

        if checksum != asset.content_sha256:
            raise ValueError(
                "Visual component checksum mismatch."
            )

    def group(
        self,
        file_bytes: bytes,
        document_id: str,
        filename: str,
        extracted: list[ExtractedVisual],
        matches: dict[str, CaptionMatch],
        *,
        content_sha256: str | None = None,
    ) -> tuple[
        VisualExtractionResult,
        list[GroupedVisual],
    ]:
        started = perf_counter()

        if hashlib.sha256(
            file_bytes
        ).hexdigest() != (content_sha256 or document_id):
            raise ValueError(
                "Document ID does not match PDF content."
            )

        groups = {}
        unmatched = []
        seen_ids = set()

        for item in extracted:
            self.validate_component(
                item,
                document_id,
                filename,
            )

            asset_id = item.asset.asset_id

            if asset_id in seen_ids:
                raise ValueError(
                    "Duplicate visual component ID."
                )

            seen_ids.add(asset_id)

            match = matches.get(asset_id)

            if match is None:
                unmatched.append(item)
                continue

            # Validate the match before grouping.
            CaptionAssociator.enrich_asset(
                item.asset,
                match,
            )

            key = self.caption_key(match)

            groups.setdefault(
                key,
                [],
            ).append(item)

        if set(matches) - seen_ids:
            raise ValueError(
                "Caption match references an unknown asset."
            )

        grouped: list[GroupedVisual] = []

        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf",
        ) as document:
            for item in extracted:
                asset = item.asset

                if not (
                    1 <= asset.page_number
                    <= document.page_count
                ):
                    raise ValueError(
                        "Visual component page is invalid."
                    )

                page = document[
                    asset.page_number - 1
                ]

                rect = pymupdf.Rect(
                    asset.bbox.x0,
                    asset.bbox.y0,
                    asset.bbox.x1,
                    asset.bbox.y1,
                )

                if not page.rect.contains(rect):
                    raise ValueError(
                        "Visual component exceeds page bounds."
                    )

            for key in sorted(groups):
                components = sorted(
                    groups[key],
                    key=lambda item: (
                        item.asset.bbox.x0,
                        item.asset.bbox.y0,
                        item.asset.asset_id,
                    ),
                )

                first = components[0]

                match = matches[
                    first.asset.asset_id
                ]

                component_ids = tuple(
                    sorted(
                        item.asset.asset_id
                        for item in components
                    )
                )

                if len(components) == 1:
                    enriched = (
                        CaptionAssociator.enrich_asset(
                            first.asset,
                            match,
                        )
                    )

                    grouped.append(
                        GroupedVisual(
                            visual=ExtractedVisual(
                                asset=enriched,
                                image_bytes=first.image_bytes,
                            ),
                            component_asset_ids=component_ids,
                        )
                    )

                    continue

                bbox = self.union_bbox([
                    item.asset.bbox
                    for item in components
                ])

                page_number = first.asset.page_number

                page = document[page_number - 1]

                rect = pymupdf.Rect(
                    bbox.x0,
                    bbox.y0,
                    bbox.x1,
                    bbox.y1,
                )

                if not page.rect.contains(rect):
                    raise ValueError(
                        "Composite region exceeds page bounds."
                    )

                image_bytes, width, height = (
                    self.renderer.render_region(
                        page,
                        rect,
                    )
                )

                asset_id = self.generate_composite_id(
                    document_id,
                    page_number,
                    component_ids,
                )

                payload = first.asset.model_dump()

                payload.update({
                    "asset_id": asset_id,
                    "bbox": bbox.model_dump(),
                    "label": match.caption.label,
                    "caption": match.caption.caption,
                    "visual_type": match.caption.visual_type,
                    "section": None,
                    "relative_path": (
                        f"{document_id}/{asset_id}.png"
                    ),
                    "width_pixels": width,
                    "height_pixels": height,
                    "size_bytes": len(image_bytes),
                    "content_sha256": hashlib.sha256(
                        image_bytes
                    ).hexdigest(),
                })

                composite = VisualAsset.model_validate(
                    payload
                )

                grouped.append(
                    GroupedVisual(
                        visual=ExtractedVisual(
                            asset=composite,
                            image_bytes=image_bytes,
                        ),
                        component_asset_ids=component_ids,
                    )
                )

        for item in unmatched:
            grouped.append(
                GroupedVisual(
                    visual=item,
                    component_asset_ids=(
                        item.asset.asset_id,
                    ),
                )
            )

        grouped.sort(
            key=lambda item: (
                item.visual.asset.page_number,
                item.visual.asset.bbox.y0,
                item.visual.asset.bbox.x0,
                item.visual.asset.asset_id,
            )
        )

        if len(grouped) > self.renderer.max_assets:
            raise ValueError(
                "Grouped visuals exceed asset limit."
            )

        total_bytes = sum(
            len(item.visual.image_bytes)
            for item in grouped
        )

        if total_bytes > self.renderer.max_total_bytes:
            raise ValueError(
                "Grouped visuals exceed byte limit."
            )

        result = VisualExtractionResult(
            document_id=document_id,
            filename=filename,
            total_assets=len(grouped),
            assets=[
                item.visual.asset
                for item in grouped
            ],
            extraction_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
        )

        return result, grouped
