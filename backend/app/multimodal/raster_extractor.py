import hashlib
import json
import math
from dataclasses import dataclass
from time import perf_counter

import pymupdf

from app.core.config import settings
from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionMethod,
    VisualExtractionResult,
    VisualType,
)


@dataclass(frozen=True)
class ExtractedVisual:
    asset: VisualAsset
    image_bytes: bytes


class RasterImageExtractor:
    def __init__(
        self,
        render_scale: float = 2.0,
        min_width: float = 40.0,
        min_height: float = 40.0,
        max_image_dimension: int = 2048,
        max_assets: int = 100,
        max_total_bytes: int = 50 * 1024 * 1024,
    ):
        for value in (
            render_scale,
            min_width,
            min_height,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "Rendering parameters must be "
                    "finite and positive."
                )

        for value in (
            max_image_dimension,
            max_assets,
            max_total_bytes,
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    "Resource limits must be "
                    "positive integers."
                )

        self.render_scale = render_scale
        self.min_width = min_width
        self.min_height = min_height
        self.max_image_dimension = max_image_dimension
        self.max_assets = max_assets
        self.max_total_bytes = max_total_bytes

    @staticmethod
    def generate_asset_id(
        document_id: str,
        page_number: int,
        bbox: BoundingBox,
    ) -> str:
        identity = {
            "document_id": document_id,
            "page_number": page_number,
            "bbox": [
                round(bbox.x0, 4),
                round(bbox.y0, 4),
                round(bbox.x1, 4),
                round(bbox.y1, 4),
            ],
            "extraction_method": "embedded_image",
        }

        serialized = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def validate_region(
        self,
        page: pymupdf.Page,
        coordinates,
    ) -> pymupdf.Rect | None:
        if len(coordinates) != 4:
            return None

        if not all(
            math.isfinite(value)
            for value in coordinates
        ):
            return None

        rect = pymupdf.Rect(coordinates)

        if not rect.is_valid or rect.is_empty:
            return None

        # Image placement coordinates are unrotated.
        # Convert to displayed page coordinates.
        rect = rect * page.rotation_matrix

        rect = rect & page.rect

        if rect.is_empty or not rect.is_valid:
            return None

        if (
            rect.width < self.min_width
            or rect.height < self.min_height
        ):
            return None

        return rect

    def render_region(
        self,
        page: pymupdf.Page,
        rect: pymupdf.Rect,
    ) -> tuple[bytes, int, int]:
        # Leave room for pixel rounding.
        dimension_limit = max(
            1,
            self.max_image_dimension - 2,
        )

        scale = min(
            self.render_scale,
            dimension_limit / rect.width,
            dimension_limit / rect.height,
        )

        pixmap = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            clip=rect,
            colorspace=pymupdf.csRGB,
            alpha=False,
            annots=False,
        )

        if pixmap.width <= 0 or pixmap.height <= 0:
            raise ValueError(
                "Rendered image has invalid dimensions."
            )

        if max(
            pixmap.width,
            pixmap.height,
        ) > self.max_image_dimension:
            raise ValueError(
                "Rendered image exceeds dimension limit."
            )

        image_bytes = pixmap.tobytes("png")

        return (
            image_bytes,
            pixmap.width,
            pixmap.height,
        )

    def extract(
        self,
        file_bytes: bytes,
        document_id: str,
        filename: str,
        *,
        content_sha256: str | None = None,
    ) -> tuple[
        VisualExtractionResult,
        list[ExtractedVisual],
    ]:
        if not file_bytes:
            raise ValueError("PDF bytes cannot be empty.")

        if len(file_bytes) > (
            settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        ):
            raise ValueError("PDF exceeds size limit.")

        if not document_id.strip():
            raise ValueError("Document ID cannot be empty.")

        if not filename.strip():
            raise ValueError("Filename cannot be empty.")

        expected_id = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if (content_sha256 or document_id) != expected_id:
            raise ValueError(
                "Document ID does not match PDF content."
            )

        started = perf_counter()

        extracted: list[ExtractedVisual] = []
        seen_ids: set[str] = set()
        total_bytes = 0

        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf",
        ) as document:
            if not document.is_pdf:
                raise ValueError("Input is not a PDF.")

            if document.needs_pass:
                raise ValueError(
                    "Encrypted PDFs are not supported."
                )

            if not document.page_count:
                raise ValueError("PDF has no pages.")

            if document.page_count > settings.MAX_PDF_PAGES:
                raise ValueError("PDF exceeds page limit.")

            for page_number, page in enumerate(
                document,
                start=1,
            ):
                placements = page.get_image_info()

                for placement in placements:
                    rect = self.validate_region(
                        page,
                        placement["bbox"],
                    )

                    if rect is None:
                        continue

                    bbox = BoundingBox(
                        x0=rect.x0,
                        y0=rect.y0,
                        x1=rect.x1,
                        y1=rect.y1,
                    )

                    asset_id = self.generate_asset_id(
                        document_id,
                        page_number,
                        bbox,
                    )

                    if asset_id in seen_ids:
                        continue

                    if len(extracted) >= self.max_assets:
                        raise ValueError(
                            "Document exceeds visual asset limit."
                        )

                    image_bytes, width, height = (
                        self.render_region(page, rect)
                    )

                    total_bytes += len(image_bytes)

                    if total_bytes > self.max_total_bytes:
                        raise ValueError(
                            "Document exceeds visual byte limit."
                        )

                    content_hash = hashlib.sha256(
                        image_bytes
                    ).hexdigest()

                    asset = VisualAsset(
                        asset_id=asset_id,
                        document_id=document_id,
                        filename=filename,
                        page_number=page_number,
                        visual_type=VisualType.UNKNOWN,
                        bbox=bbox,
                        extraction_method=(
                            VisualExtractionMethod.EMBEDDED_IMAGE
                        ),
                        relative_path=(
                            f"{document_id}/{asset_id}.png"
                        ),
                        width_pixels=width,
                        height_pixels=height,
                        size_bytes=len(image_bytes),
                        content_sha256=content_hash,
                    )

                    extracted.append(
                        ExtractedVisual(
                            asset=asset,
                            image_bytes=image_bytes,
                        )
                    )

                    seen_ids.add(asset_id)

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
