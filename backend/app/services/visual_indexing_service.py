import logging
from threading import RLock
from time import perf_counter

from app.models.document import ParsedDocument
from app.models.visual import VisualType
from app.models.visual_ingestion import (
    VisualIngestionResult,
    VisualIngestionStage,
)
from app.multimodal.ingestion_service import (
    MultimodalIngestionService,
)
from app.multimodal.representation_builder import (
    VisualRepresentationBuilder,
)
from app.multimodal.visual_embeddings import (
    VisualEmbeddingService,
)
from app.multimodal.visual_vector_store import (
    VisualVectorStore,
)

logger = logging.getLogger(__name__)

_visual_ingestion_lock = RLock()


class VisualIndexingService:
    def __init__(
        self,
        ingestion_service: MultimodalIngestionService | None = None,
        representation_builder: VisualRepresentationBuilder | None = None,
        embedding_service: VisualEmbeddingService | None = None,
        vector_store: VisualVectorStore | None = None,
    ):
        self.ingestion_service = ingestion_service
        self.representation_builder = representation_builder
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    @staticmethod
    def elapsed_ms(started: float) -> float:
        return round(
            (perf_counter() - started) * 1000,
            2,
        )

    def index_document(
        self,
        file_bytes: bytes,
        parsed_document: ParsedDocument,
    ) -> VisualIngestionResult:
        with _visual_ingestion_lock:
            return self._index_document(
                file_bytes,
                parsed_document,
            )

    def _index_document(
        self,
        file_bytes: bytes,
        parsed_document: ParsedDocument,
    ) -> VisualIngestionResult:
        started = perf_counter()

        stage: VisualIngestionStage = "extraction"

        stage_started = perf_counter()

        metrics = {}

        try:
            if self.ingestion_service is None:
                self.ingestion_service = (
                    MultimodalIngestionService()
                )

            manifest, _ = self.ingestion_service.ingest(
                file_bytes=file_bytes,
                document_id=parsed_document.document_id,
                filename=parsed_document.filename,
                parsed_document=parsed_document,
            )

            if (
                manifest.document_id != parsed_document.document_id
                or manifest.filename != parsed_document.filename
            ):
                raise ValueError(
                    "Visual manifest identity mismatch."
                )

            total_figures = sum(
                item.asset.visual_type == VisualType.FIGURE
                for item in manifest.visuals
            )

            total_tables = sum(
                item.asset.visual_type == VisualType.TABLE
                for item in manifest.visuals
            )

            metrics.update(
                total_assets=manifest.total_assets,
                total_figures=total_figures,
                total_tables=total_tables,
                total_other_visuals=(
                    manifest.total_assets
                    - total_figures
                    - total_tables
                ),
                total_image_bytes=manifest.total_image_bytes,
                extraction_time_ms=self.elapsed_ms(stage_started),
            )

            # Stage 2: searchable representations.

            stage = "representation"
            stage_started = perf_counter()

            if self.representation_builder is None:
                self.representation_builder = (
                    VisualRepresentationBuilder()
                )

            representations = (
                self.representation_builder.build(manifest)
            )

            expected_assets = {
                item.asset.asset_id: item.asset
                for item in manifest.visuals
            }

            represented_assets = {
                item.asset.asset_id: item.asset
                for item in representations.representations
            }

            if (
                representations.document_id != manifest.document_id
                or representations.filename != manifest.filename
                or representations.total_assets != manifest.total_assets
                or represented_assets != expected_assets
            ):
                raise ValueError(
                    "Visual representation identity mismatch."
                )

            metrics.update(
                total_representations=(
                    representations.total_representations
                ),
                representation_time_ms=self.elapsed_ms(stage_started),
            )

            # Stage 3: visual embeddings.

            stage = "embedding"
            stage_started = perf_counter()

            if self.embedding_service is None:
                self.embedding_service = VisualEmbeddingService()

            embeddings = self.embedding_service.embed(
                representations
            )

            expected_ids = {
                item.representation_id
                for item in representations.representations
            }

            embedded_ids = {
                item.representation_id
                for item in embeddings.embeddings
            }

            if (
                embeddings.document_id != manifest.document_id
                or embeddings.filename != manifest.filename
                or embeddings.total_assets != manifest.total_assets
                or embeddings.total_embeddings
                != representations.total_representations
                or embedded_ids != expected_ids
            ):
                raise ValueError(
                    "Visual embedding identity mismatch."
                )

            metrics.update(
                total_embeddings=embeddings.total_embeddings,
                embedding_dimension=embeddings.embedding_dimension,
                embedding_time_ms=self.elapsed_ms(stage_started),
            )

            # Stage 4: vector indexing and reconciliation.
            # Successful empty extraction must also reach this stage.

            stage = "indexing"
            stage_started = perf_counter()

            if self.vector_store is None:
                self.vector_store = VisualVectorStore()

            indexing = self.vector_store.index_document(
                embeddings
            )

            if (
                indexing.document_id != manifest.document_id
                or indexing.filename != manifest.filename
                or indexing.total_assets != manifest.total_assets
                or indexing.total_indexed != embeddings.total_embeddings
                or indexing.embedding_dimension
                != embeddings.embedding_dimension
                or indexing.status != "indexed"
            ):
                raise ValueError(
                    "Visual indexing result mismatch."
                )

            metrics.update(
                total_indexed=indexing.total_indexed,
                stale_points_removed=indexing.stale_points_removed,
                collection_name=indexing.collection_name,
                indexing_time_ms=self.elapsed_ms(stage_started),
            )

            return VisualIngestionResult(
                status=(
                    "indexed"
                    if manifest.total_assets
                    else "no_visuals"
                ),
                total_time_ms=self.elapsed_ms(started),
                **metrics,
            )

        except Exception:  # noqa: BLE001 - visual ingestion reports partial failure
            logger.warning(
                "Visual ingestion failed at stage %s "
                "for document %s",
                stage,
                parsed_document.document_id,
            )

            metrics[f"{stage}_time_ms"] = (
                self.elapsed_ms(stage_started)
            )

            return VisualIngestionResult(
                status="failed",
                failed_stage=stage,
                error_message=(
                    "Scientific visual processing failed. "
                    "Retry document ingestion."
                ),
                total_time_ms=self.elapsed_ms(started),
                **metrics,
            )
