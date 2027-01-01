from time import perf_counter

import pymupdf

from app.ingestion.pdf_parser import PDFParser
from app.models.document import ParsedDocument
from app.models.visual_manifest import (
    StoredVisual,
    VisualManifest,
)
from app.multimodal.asset_store import (
    VisualAssetStore,
    VisualStorageItem,
)
from app.multimodal.caption_associator import (
    CaptionAssociator,
)
from app.multimodal.caption_detector import (
    CaptionDetector,
)
from app.multimodal.figure_grouper import (
    FigureGrouper,
)
from app.multimodal.raster_extractor import (
    RasterImageExtractor,
)
from app.multimodal.section_associator import (
    VisualSectionAssociator,
)
from app.multimodal.table_extractor import (
    ScientificTableExtractor,
)
from app.multimodal.vector_extractor import (
    VectorFigureExtractor,
)


class MultimodalIngestionService:
    def __init__(
        self,
        store: VisualAssetStore | None = None,
        renderer: RasterImageExtractor | None = None,
    ):
        self.store = (
            store
            if store is not None
            else VisualAssetStore()
        )

        self.renderer = (
            renderer
            if renderer is not None
            else RasterImageExtractor()
        )

        self.caption_detector = CaptionDetector()
        self.caption_associator = CaptionAssociator()

        self.figure_grouper = FigureGrouper(
            self.renderer
        )

        self.vector_extractor = VectorFigureExtractor(
            renderer=self.renderer,
            policy="strict",
        )

        self.table_extractor = ScientificTableExtractor(
            renderer=self.renderer
        )

        self.section_associator = (
            VisualSectionAssociator()
        )

    def ingest(
        self,
        file_bytes: bytes,
        document_id: str,
        filename: str,
        parsed_document: ParsedDocument | None = None,
    ) -> tuple[VisualManifest, float]:
        started = perf_counter()

        parsed = (
            parsed_document
            if parsed_document is not None
            else PDFParser().parse(
                file_bytes,
                document_id,
                filename,
            )
        )

        if (
            parsed.document_id != document_id
            or parsed.filename != filename
        ):
            raise ValueError(
                "Parsed document identity mismatch."
            )

        # Workspace IDs are authorization identifiers. The independently
        # computed content digest still verifies bytes at each extractor.
        integrity = (
            {"content_sha256": parsed.content_sha256}
            if parsed.content_sha256 is not None
            else {}
        )
        _, raster_assets = self.renderer.extract(
            file_bytes,
            document_id,
            filename,
            **integrity,
        )

        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf",
        ) as document:
            captions = (
                self.caption_detector.detect_document(
                    document
                )
            )

        matches = (
            self.caption_associator.associate_all(
                [
                    item.asset
                    for item in raster_assets
                ],
                captions,
            )
        )

        grouped_result, grouped = (
            self.figure_grouper.group(
                file_bytes,
                document_id,
                filename,
                raster_assets,
                matches,
                **integrity,
            )
        )

        _, vector_assets = (
            self.vector_extractor.extract(
                file_bytes,
                document_id,
                filename,
                existing_assets=grouped_result.assets,
                **integrity,
            )
        )

        _, table_assets = (
            self.table_extractor.extract(
                file_bytes,
                document_id,
                filename,
                **integrity,
            )
        )

        figures = [
            item.visual
            for item in grouped
        ] + vector_assets

        assets = [
            item.asset
            for item in figures
        ] + [
            item.table.asset
            for item in table_assets
        ]

        associations = (
            self.section_associator.associate_all(
                assets,
                parsed,
            )
        )

        items = []

        for item in figures:
            asset = self.section_associator.enrich_asset(
                item.asset,
                associations[item.asset.asset_id],
            )

            items.append(
                VisualStorageItem(
                    visual=StoredVisual(
                        asset=asset
                    ),
                    image_bytes=item.image_bytes,
                )
            )

        for item in table_assets:
            original = item.table.asset

            asset = self.section_associator.enrich_asset(
                original,
                associations[original.asset_id],
            )

            items.append(
                VisualStorageItem(
                    visual=StoredVisual(
                        asset=asset,
                        table_structure=(
                            item.table.structure
                        ),
                    ),
                    image_bytes=item.image_bytes,
                )
            )

        manifest = self.store.save_document(
            document_id,
            filename,
            items,
        )

        elapsed = round(
            (perf_counter() - started) * 1000,
            2,
        )

        return manifest, elapsed
