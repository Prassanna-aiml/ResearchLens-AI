import hashlib
import json
import math
from dataclasses import dataclass
from time import perf_counter

import pymupdf

from app.core.config import settings
from app.models.table import (
    ScientificTable,
    TableDetectionStrategy,
    TableExtractionResult,
    TableStructure,
    TableStructureStatus,
)
from app.models.visual import (
    BoundingBox,
    VisualAsset,
    VisualExtractionMethod,
    VisualType,
)
from app.multimodal.caption_detector import (
    CaptionDetector,
)
from app.multimodal.raster_extractor import (
    RasterImageExtractor,
)


@dataclass(frozen=True)
class ExtractedTable:
    table: ScientificTable
    image_bytes: bytes


@dataclass(frozen=True)
class TableCandidate:
    bbox: BoundingBox
    structure: TableStructure
    caption_gap: float
    horizontal_overlap: float


class ScientificTableExtractor:
    def __init__(
        self,
        renderer: RasterImageExtractor | None = None,
        max_caption_gap: float = 80.0,
        min_horizontal_overlap: float = 0.5,
        max_cells: int = 10000,
    ):
        if (
            not math.isfinite(max_caption_gap)
            or max_caption_gap < 0
        ):
            raise ValueError("Invalid caption gap.")

        if not 0 < min_horizontal_overlap <= 1:
            raise ValueError(
                "Invalid horizontal overlap."
            )

        if (
            isinstance(max_cells, bool)
            or not isinstance(max_cells, int)
            or max_cells < 4
        ):
            raise ValueError("Invalid cell limit.")

        self.renderer = (
            renderer
            if renderer is not None
            else RasterImageExtractor()
        )

        self.detector = CaptionDetector()

        self.max_caption_gap = max_caption_gap
        self.min_horizontal_overlap = (
            min_horizontal_overlap
        )
        self.max_cells = max_cells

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

        return (
            intersection / denominator
            if denominator > 0
            else 0.0
        )

    @staticmethod
    def generate_asset_id(
        document_id: str,
        page_number: int,
        label: str,
        bbox: BoundingBox,
    ) -> str:
        identity = {
            "document_id": document_id,
            "page_number": page_number,
            "label": label,
            "extraction_method": "table_region",
            "bbox": [
                round(bbox.x0, 4),
                round(bbox.y0, 4),
                round(bbox.x1, 4),
                round(bbox.y1, 4),
            ],
        }

        return hashlib.sha256(
            json.dumps(
                identity,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def build_structure(
        self,
        page,
        table,
        strategy: TableDetectionStrategy,
        rect: pymupdf.Rect,
    ) -> TableStructure | None:
        row_count = table.row_count
        column_count = table.col_count

        if row_count < 2 or column_count < 2:
            return None

        if row_count * column_count > self.max_cells:
            return None

        rows = table.extract()

        if len(rows) != row_count:
            return None

        if any(
            len(row) != column_count
            for row in rows
        ):
            return None

        header = getattr(table, "header", None)

        headers = (
            list(header.names)
            if header is not None
            else list(rows[0])
        )

        if len(headers) != column_count:
            return None

        cells = [
            cell
            for row in rows
            for cell in row
        ]

        populated = sum(
            cell is not None and bool(cell.strip())
            for cell in cells
        )

        if populated == 0:
            return None

        missing = len(cells) - populated

        multiline = sum(
            cell is not None and "\n" in cell
            for cell in cells
        )

        warnings = []

        if multiline:
            warnings.append(
                "Multiline cells may contain grouped "
                "rows, headers or mathematical expressions."
            )

        if missing:
            warnings.append(
                "Missing cells may represent absent "
                "values or merged cells."
            )

        external_header = bool(
            getattr(header, "external", False)
        )

        if external_header:
            warnings.append(
                "External header requires verification."
            )

        if any(
            name is None or not name.strip()
            for name in headers
        ):
            warnings.append(
                "One or more headers are missing."
            )

        # Text extraction expects unrotated coordinates.
        text_rect = rect * page.derotation_matrix

        region_text = page.get_text(
            "text",
            clip=text_rect,
            sort=True,
        ).strip()

        status = (
            TableStructureStatus
            .REQUIRES_VISUAL_VERIFICATION
            if warnings
            else TableStructureStatus.NATIVE_UNVERIFIED
        )

        return TableStructure(
            strategy=strategy,
            row_count=row_count,
            column_count=column_count,
            headers=headers,
            rows=rows,
            external_header=external_header,
            region_text=region_text,
            populated_cell_density=(
                populated / len(cells)
            ),
            multiline_cell_count=multiline,
            missing_cell_count=missing,
            structure_status=status,
            warnings=warnings,
        )

    def detect_candidates(
        self,
        page,
        caption,
        lower_boundary: float,
    ) -> list[TableCandidate]:
        caption_rect = pymupdf.Rect(
            caption.bbox.x0,
            caption.bbox.y0,
            caption.bbox.x1,
            caption.bbox.y1,
        )

        candidates = []

        for strategy in TableDetectionStrategy:
            finder = page.find_tables(
                strategy=strategy.value
            )

            for table in finder.tables:
                rect = (
                    pymupdf.Rect(table.bbox)
                    * page.rotation_matrix
                )

                if not all(
                    math.isfinite(value)
                    for value in rect
                ):
                    continue

                if not rect.is_valid or rect.is_empty:
                    continue

                if not page.rect.contains(rect):
                    continue

                if rect.y0 < caption_rect.y1:
                    continue

                if rect.y1 > lower_boundary:
                    continue

                gap = rect.y0 - caption_rect.y1

                if gap > self.max_caption_gap:
                    continue

                overlap = self.horizontal_overlap(
                    rect,
                    caption_rect,
                )

                if (
                    overlap
                    < self.min_horizontal_overlap
                ):
                    continue

                structure = self.build_structure(
                    page,
                    table,
                    strategy,
                    rect,
                )

                if structure is None:
                    continue

                candidates.append(
                    TableCandidate(
                        bbox=BoundingBox(
                            x0=rect.x0,
                            y0=rect.y0,
                            x1=rect.x1,
                            y1=rect.y1,
                        ),
                        structure=structure,
                        caption_gap=gap,
                        horizontal_overlap=overlap,
                    )
                )

        return candidates

    @staticmethod
    def select_candidate(
        candidates: list[TableCandidate],
    ) -> TableCandidate | None:
        if not candidates:
            return None

        # Prefer line-based geometry when available.
        ordered = sorted(
            candidates,
            key=lambda candidate: (
                candidate.structure.strategy
                != TableDetectionStrategy.LINES_STRICT,
                candidate.caption_gap,
                -candidate.horizontal_overlap,
                -candidate.bbox.area,
                candidate.bbox.x0,
                candidate.bbox.y0,
            ),
        )

        primary = ordered[0]

        if (
            primary.structure.strategy
            != TableDetectionStrategy.LINES_STRICT
        ):
            return primary

        # Accept more detailed text segmentation only
        # when it describes nearly the same region.
        primary_rect = pymupdf.Rect(
            primary.bbox.x0,
            primary.bbox.y0,
            primary.bbox.x1,
            primary.bbox.y1,
        )

        alternatives = []

        for candidate in ordered:
            if (
                candidate.structure.strategy
                != TableDetectionStrategy.TEXT
            ):
                continue

            if (
                candidate.structure.column_count
                <= primary.structure.column_count
            ):
                continue

            if (
                candidate.structure.row_count
                != primary.structure.row_count
            ):
                continue

            rect = pymupdf.Rect(
                candidate.bbox.x0,
                candidate.bbox.y0,
                candidate.bbox.x1,
                candidate.bbox.y1,
            )

            intersection = (
                primary_rect & rect
            ).get_area()

            union = (
                primary_rect.get_area()
                + rect.get_area()
                - intersection
            )

            iou = (
                intersection / union
                if union > 0
                else 0.0
            )

            if iou < 0.85:
                continue

            alternatives.append(candidate)

        if not alternatives:
            return primary

        return min(
            alternatives,
            key=lambda candidate: (
                -candidate.structure.column_count,
                candidate.caption_gap,
                -candidate.horizontal_overlap,
                candidate.bbox.x0,
                candidate.bbox.y0,
            ),
        )

    def extract(
        self,
        file_bytes: bytes,
        document_id: str,
        filename: str,
        *,
        content_sha256: str | None = None,
    ) -> tuple[
        TableExtractionResult,
        list[ExtractedTable],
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

        extracted = []
        seen_ids = set()
        seen_regions = set()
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

            captions = self.detector.detect_document(
                document
            )

            for caption in captions:
                if caption.visual_type != VisualType.TABLE:
                    continue

                page = document[
                    caption.page_number - 1
                ]

                next_boundaries = [
                    other.bbox.y0
                    for other in captions
                    if (
                        other.page_number
                        == caption.page_number
                        and other.bbox.y0
                        >= caption.bbox.y1
                        and min(
                            other.bbox.x1,
                            caption.bbox.x1,
                        ) > max(
                            other.bbox.x0,
                            caption.bbox.x0,
                        )
                    )
                ]

                lower_boundary = min(
                    [page.rect.y1]
                    + next_boundaries
                )

                candidates = self.detect_candidates(
                    page,
                    caption,
                    lower_boundary,
                )

                candidate = self.select_candidate(
                    candidates
                )

                if candidate is None:
                    continue

                bbox = candidate.bbox

                region_key = (
                    caption.page_number,
                    round(bbox.x0, 4),
                    round(bbox.y0, 4),
                    round(bbox.x1, 4),
                    round(bbox.y1, 4),
                )

                if region_key in seen_regions:
                    continue

                asset_id = self.generate_asset_id(
                    document_id,
                    caption.page_number,
                    caption.label,
                    bbox,
                )

                if asset_id in seen_ids:
                    continue

                if (
                    len(extracted)
                    >= self.renderer.max_assets
                ):
                    raise ValueError(
                        "Table asset limit exceeded."
                    )

                region = pymupdf.Rect(
                    bbox.x0,
                    bbox.y0,
                    bbox.x1,
                    bbox.y1,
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
                        "Table byte limit exceeded."
                    )

                asset = VisualAsset(
                    asset_id=asset_id,
                    document_id=document_id,
                    filename=filename,
                    page_number=caption.page_number,
                    visual_type=VisualType.TABLE,
                    label=caption.label,
                    caption=caption.caption,
                    bbox=bbox,
                    extraction_method=(
                        VisualExtractionMethod.TABLE_REGION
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

                scientific_table = ScientificTable(
                    asset=asset,
                    structure=candidate.structure,
                )

                extracted.append(
                    ExtractedTable(
                        table=scientific_table,
                        image_bytes=image_bytes,
                    )
                )

                seen_ids.add(asset_id)
                seen_regions.add(region_key)

        result = TableExtractionResult(
            document_id=document_id,
            filename=filename,
            total_tables=len(extracted),
            tables=[
                item.table
                for item in extracted
            ],
            extraction_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
        )

        return result, extracted
