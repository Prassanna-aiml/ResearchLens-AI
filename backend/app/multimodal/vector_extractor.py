import hashlib
import json
import math
from time import perf_counter
from typing import Literal

import pymupdf

from app.core.config import settings
from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionMethod,
    VisualExtractionResult,
    VisualType,
)
from app.multimodal.caption_detector import CaptionDetector
from app.multimodal.raster_extractor import (
    ExtractedVisual,
    RasterImageExtractor,
)

ExtractionPolicy = Literal["strict", "expanded"]


class VectorFigureExtractor:
    def __init__(
        self,
        renderer: RasterImageExtractor | None = None,
        policy: ExtractionPolicy = "strict",
        min_paths: int = 5,
        max_caption_gap: float = 80.0,
        min_horizontal_overlap: float = 0.5,
        label_search_margin: float = 12.0,
        padding: float = 3.0,
    ):
        if policy not in {"strict", "expanded"}:
            raise ValueError("Invalid extraction policy.")

        if (
            isinstance(min_paths, bool)
            or not isinstance(min_paths, int)
            or min_paths < 1
        ):
            raise ValueError(
                "Minimum drawing count must be positive."
            )

        for value in (
            max_caption_gap,
            label_search_margin,
            padding,
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    "Geometry parameters must be finite "
                    "and non-negative."
                )

        if not (
            0 < min_horizontal_overlap <= 1
        ):
            raise ValueError(
                "Horizontal overlap must be in (0, 1]."
            )

        self.renderer = (
            renderer
            if renderer is not None
            else RasterImageExtractor()
        )

        self.policy = policy
        self.min_paths = min_paths
        self.max_caption_gap = max_caption_gap
        self.min_horizontal_overlap = (
            min_horizontal_overlap
        )
        self.label_search_margin = (
            label_search_margin
        )
        self.padding = padding
        self.detector = CaptionDetector()

    @staticmethod
    def union_rectangles(
        rectangles: list[pymupdf.Rect],
    ) -> pymupdf.Rect:
        if not rectangles:
            raise ValueError(
                "At least one rectangle is required."
            )

        return pymupdf.Rect(
            min(rect.x0 for rect in rectangles),
            min(rect.y0 for rect in rectangles),
            max(rect.x1 for rect in rectangles),
            max(rect.y1 for rect in rectangles),
        )

    @staticmethod
    def horizontal_overlap(
        first: pymupdf.Rect,
        second: pymupdf.Rect,
    ) -> float:
        intersection = max(
            0.0,
            min(first.x1, second.x1)
            - max(first.x0, second.x0),
        )

        denominator = min(
            first.width,
            second.width,
        )

        if denominator <= 0:
            return 0.0

        return intersection / denominator

    @staticmethod
    def generate_asset_id(
        document_id: str,
        page_number: int,
        label: str,
        bbox: BoundingBox,
        policy: ExtractionPolicy,
    ) -> str:
        identity = {
            "document_id": document_id,
            "page_number": page_number,
            "label": label,
            "policy": policy,
            "extraction_method": "vector_region",
            "bbox": [
                round(bbox.x0, 4),
                round(bbox.y0, 4),
                round(bbox.x1, 4),
                round(bbox.y1, 4),
            ],
        }

        serialized = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def collect_drawings(
        self,
        page: pymupdf.Page,
        caption_rect: pymupdf.Rect,
        upper_boundary: float,
    ) -> list[pymupdf.Rect]:
        rectangles = []

        for drawing in page.get_drawings():
            rect = (
                pymupdf.Rect(drawing["rect"])
                * page.rotation_matrix
            )

            if not rect.is_valid:
                continue

            if not all(
                math.isfinite(value)
                for value in rect
            ):
                continue

            # Preserve horizontal and vertical lines.
            if rect.width == 0 and rect.height == 0:
                continue

            if rect.y0 < upper_boundary:
                continue

            if rect.y0 >= caption_rect.y0:
                continue

            if rect.y1 > caption_rect.y0:
                if self.policy == "strict":
                    continue

                rect.y1 = caption_rect.y0

            # Keep drawings horizontally aligned
            # with the scientific caption.
            if (
                rect.x1 < caption_rect.x0
                - self.label_search_margin
                or rect.x0 > caption_rect.x1
                + self.label_search_margin
            ):
                continue

            # Clip manually to preserve
            # zero-width and zero-height lines.
            rect = pymupdf.Rect(
                max(rect.x0, page.rect.x0),
                max(rect.y0, page.rect.y0),
                min(rect.x1, page.rect.x1),
                min(rect.y1, page.rect.y1),
            )

            if not rect.is_valid:
                continue

            if rect.width == 0 and rect.height == 0:
                continue

            rectangles.append(rect)

        return rectangles

    def expand_region(
        self,
        page: pymupdf.Page,
        region: pymupdf.Rect,
        caption_rect: pymupdf.Rect,
        upper_boundary: float,
    ) -> pymupdf.Rect:
        margin = self.label_search_margin

        search_region = pymupdf.Rect(
            region.x0 - margin,
            max(
                upper_boundary,
                region.y0 - margin,
            ),
            region.x1 + margin,
            min(
                caption_rect.y0,
                region.y1 + margin,
            ),
        )

        rectangles = [region]

        blocks = page.get_text(
            "dict",
            flags=(
                pymupdf.TEXTFLAGS_DICT
                & ~pymupdf.TEXT_PRESERVE_IMAGES
            ),
        )["blocks"]

        for block in blocks:
            if block.get("type") != 0:
                continue

            for line in block.get("lines", []):
                direction = line.get(
                    "dir",
                    (1.0, 0.0),
                )

                origin = (
                    pymupdf.Point(0, 0)
                    * page.rotation_matrix
                )

                endpoint = (
                    pymupdf.Point(*direction)
                    * page.rotation_matrix
                )

                # Check direction in displayed
                # page coordinates.
                if abs(endpoint.y - origin.y) < 0.5:
                    continue

                rect = (
                    pymupdf.Rect(line["bbox"])
                    * page.rotation_matrix
                )

                if not rect.is_valid:
                    continue

                if rect.y0 < upper_boundary:
                    continue

                if rect.y1 > caption_rect.y0:
                    continue

                if rect.intersects(search_region):
                    rectangles.append(rect)

        region = self.union_rectangles(
            rectangles
        )

        return pymupdf.Rect(
            region.x0 - self.padding,
            max(
                upper_boundary,
                region.y0 - self.padding,
            ),
            region.x1 + self.padding,
            min(
                region.y1 + self.padding,
                caption_rect.y0 - 1,
            ),
        )

    def find_region(
        self,
        page: pymupdf.Page,
        caption_rect: pymupdf.Rect,
        upper_boundary: float,
    ) -> pymupdf.Rect | None:
        rectangles = self.collect_drawings(
            page,
            caption_rect,
            upper_boundary,
        )

        if len(rectangles) < self.min_paths:
            return None

        region = self.union_rectangles(
            rectangles
        )

        if (
            caption_rect.y0 - region.y1
            > self.max_caption_gap
        ):
            return None

        if (
            self.horizontal_overlap(
                region,
                caption_rect,
            )
            < self.min_horizontal_overlap
        ):
            return None

        if self.policy == "expanded":
            region = self.expand_region(
                page,
                region,
                caption_rect,
                upper_boundary,
            )

        region = region & page.rect

        if not region.is_valid or region.is_empty:
            return None

        if (
            region.width < self.renderer.min_width
            or region.height < self.renderer.min_height
        ):
            return None

        if region.y1 > caption_rect.y0:
            return None

        return region

    def extract(
        self,
        file_bytes: bytes,
        document_id: str,
        filename: str,
        existing_assets: list[VisualAsset] | None = None,
        *,
        content_sha256: str | None = None,
    ) -> tuple[
        VisualExtractionResult,
        list[ExtractedVisual],
    ]:
        started = perf_counter()

        if not file_bytes:
            raise ValueError("PDF content is empty.")

        if (
            len(file_bytes)
            > settings.MAX_UPLOAD_SIZE_MB
            * 1024 * 1024
        ):
            raise ValueError(
                "PDF exceeds upload size limit."
            )

        if not document_id.strip() or not filename.strip():
            raise ValueError(
                "Document identity is required."
            )

        if (
            hashlib.sha256(file_bytes).hexdigest()
            != (content_sha256 or document_id)
        ):
            raise ValueError(
                "Document ID does not match PDF content."
            )

        existing_assets = existing_assets or []

        for asset in existing_assets:
            if asset.document_id != document_id:
                raise ValueError(
                    "Existing asset document mismatch."
                )

            if asset.filename != filename:
                raise ValueError(
                    "Existing asset filename mismatch."
                )

        existing_keys = {
            (asset.page_number, asset.label)
            for asset in existing_assets
            if asset.label
        }

        extracted = []
        seen_ids = set()
        total_bytes = 0

        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf",
        ) as document:
            if not document.is_pdf:
                raise ValueError("Invalid PDF.")

            if document.needs_pass:
                raise ValueError(
                    "Encrypted PDF is unsupported."
                )

            if not (
                1 <= document.page_count
                <= settings.MAX_PDF_PAGES
            ):
                raise ValueError(
                    "Invalid PDF page count."
                )

            captions = sorted(
                self.detector.detect_document(
                    document
                ),
                key=lambda caption: (
                    caption.page_number,
                    caption.bbox.y0,
                    caption.bbox.x0,
                ),
            )

            for caption in captions:
                if caption.visual_type != VisualType.FIGURE:
                    continue

                key = (
                    caption.page_number,
                    caption.label,
                )

                if key in existing_keys:
                    continue

                page = document[
                    caption.page_number - 1
                ]

                caption_rect = pymupdf.Rect(
                    caption.bbox.x0,
                    caption.bbox.y0,
                    caption.bbox.x1,
                    caption.bbox.y1,
                )

                # A preceding horizontally aligned
                # caption bounds the search region.
                previous_boundaries = [
                    other.bbox.y1
                    for other in captions
                    if (
                        other.page_number
                        == caption.page_number
                        and other.bbox.y1
                        <= caption.bbox.y0
                        and min(
                            other.bbox.x1,
                            caption.bbox.x1,
                        ) > max(
                            other.bbox.x0,
                            caption.bbox.x0,
                        )
                    )
                ]

                upper_boundary = max(
                    [page.rect.y0]
                    + previous_boundaries
                )

                region = self.find_region(
                    page,
                    caption_rect,
                    upper_boundary,
                )

                if region is None:
                    continue

                bbox = BoundingBox(
                    x0=region.x0,
                    y0=region.y0,
                    x1=region.x1,
                    y1=region.y1,
                )

                asset_id = self.generate_asset_id(
                    document_id,
                    caption.page_number,
                    caption.label,
                    bbox,
                    self.policy,
                )

                if asset_id in seen_ids:
                    continue

                if (
                    len(extracted)
                    >= self.renderer.max_assets
                ):
                    raise ValueError(
                        "Vector asset limit exceeded."
                    )

                image_bytes, width, height = (
                    self.renderer.render_region(
                        page,
                        region,
                    )
                )

                total_bytes += len(image_bytes)

                if (
                    total_bytes
                    > self.renderer.max_total_bytes
                ):
                    raise ValueError(
                        "Vector byte limit exceeded."
                    )

                asset = VisualAsset(
                    asset_id=asset_id,
                    document_id=document_id,
                    filename=filename,
                    page_number=caption.page_number,
                    visual_type=VisualType.FIGURE,
                    label=caption.label,
                    caption=caption.caption,
                    bbox=bbox,
                    extraction_method=(
                        VisualExtractionMethod.VECTOR_REGION
                    ),
                    relative_path=(
                        f"{document_id}/{asset_id}.png"
                    ),
                    width_pixels=width,
                    height_pixels=height,
                    size_bytes=len(image_bytes),
                    content_sha256=hashlib.sha256(
                        image_bytes
                    ).hexdigest(),
                )

                extracted.append(
                    ExtractedVisual(
                        asset=asset,
                        image_bytes=image_bytes,
                    )
                )

                seen_ids.add(asset_id)
                existing_keys.add(key)

        result = VisualExtractionResult(
            document_id=document_id,
            filename=filename,
            total_assets=len(extracted),
            assets=[
                item.asset
                for item in extracted
            ],
            extraction_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
        )

        return result, extracted
