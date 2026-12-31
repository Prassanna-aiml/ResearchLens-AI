from threading import RLock
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.models.visual_retrieval import (
    VisualEmbeddingResult,
    VisualIndexingResult,
)
from app.retrieval.vector_store import VectorStore

VISUAL_COLLECTION_NAME = "researchlens_visuals_v1"

_indexing_lock = RLock()


class VisualVectorStore:
    def __init__(
        self,
        client: QdrantClient | None = None,
        collection_name: str = VISUAL_COLLECTION_NAME,
    ):
        if not collection_name.strip():
            raise ValueError(
                "Visual collection name cannot be blank."
            )

        if collection_name in {
            settings.QDRANT_COLLECTION,
            "researchlens_papers",
            "researchlens_papers_section_v1",
        }:
            raise ValueError(
                "Visual indexing cannot target a text collection."
            )

        self.store = VectorStore(
            client=client,
            collection_name=collection_name,
        )

        self.client = self.store.client

        self.collection_name = (
            self.store.collection_name
        )

        self.dimension = self.store.dimension

    @staticmethod
    def generate_point_id(
        representation_id: str,
    ) -> str:

        return str(
            uuid5(
                NAMESPACE_URL,
                f"researchlens-ai:visual:{representation_id}",
            )
        )

    @staticmethod
    def document_filter(
        document_id: str,
    ) -> models.Filter:

        if not document_id.strip():
            raise ValueError(
                "Document ID cannot be blank."
            )

        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(
                        value=document_id
                    ),
                )
            ]
        )

    def ensure_collection(self) -> None:
        self.store.ensure_collection()

        collection = self.client.get_collection(
            collection_name=self.collection_name
        )

        for field in (
            "asset_id",
            "visual_type",
        ):
            if field not in collection.payload_schema:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=(
                        models.PayloadSchemaType.KEYWORD
                    ),
                    wait=True,
                )

    def list_document_point_ids(
        self,
        document_id: str,
    ) -> set[str]:

        point_ids = set()

        offset = None

        while True:
            records, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self.document_filter(
                    document_id
                ),
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )

            point_ids.update(
                str(record.id)
                for record in records
            )

            if next_offset is None:
                break

            offset = next_offset

        return point_ids

    def build_points(
        self,
        result: VisualEmbeddingResult,
    ) -> list[models.PointStruct]:

        if result.embedding_dimension != self.dimension:
            raise ValueError(
                "Visual embedding dimension mismatch."
            )

        if result.model_name != settings.EMBEDDING_MODEL:
            raise ValueError(
                "Visual embedding model mismatch."
            )

        points = []

        for item in result.embeddings:
            asset = item.asset

            if asset.document_id != result.document_id:
                raise ValueError(
                    "Visual document ID mismatch."
                )

            if len(item.embedding) != self.dimension:
                raise ValueError(
                    "Invalid visual vector dimension."
                )

            payload = item.model_dump(
                mode="json",
                exclude={"embedding"},
            )

            payload.update({
                "schema_version": 1,
                "document_id": asset.document_id,
                "filename": asset.filename,
                "asset_id": asset.asset_id,
                "page_number": asset.page_number,
                "visual_type": asset.visual_type.value,
                "label": asset.label,
                "embedding_model": result.model_name,
            })

            points.append(
                models.PointStruct(
                    id=self.generate_point_id(
                        item.representation_id
                    ),
                    vector=item.embedding,
                    payload=payload,
                )
            )

        return points

    def index_document(
        self,
        result: VisualEmbeddingResult,
    ) -> VisualIndexingResult:

        started = perf_counter()

        # Revalidate in case a mutable model was modified.
        result = VisualEmbeddingResult.model_validate(
            result.model_dump()
        )

        points = self.build_points(result)

        expected_ids = {
            str(point.id)
            for point in points
        }

        if len(expected_ids) != len(points):
            raise ValueError(
                "Duplicate visual point IDs."
            )

        batch_size = settings.QDRANT_BATCH_SIZE

        with _indexing_lock:
            self.ensure_collection()

            existing_ids = (
                self.list_document_point_ids(
                    result.document_id
                )
            )

            for start in range(
                0,
                len(points),
                batch_size,
            ):
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points[
                        start:start + batch_size
                    ],
                    wait=True,
                )

            stale_ids = sorted(
                existing_ids - expected_ids
            )

            for start in range(
                0,
                len(stale_ids),
                batch_size,
            ):
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(
                        points=stale_ids[
                            start:start + batch_size
                        ]
                    ),
                    wait=True,
                )

            actual_ids = (
                self.list_document_point_ids(
                    result.document_id
                )
            )

            if actual_ids != expected_ids:
                raise RuntimeError(
                    "Visual indexing verification failed."
                )

        return VisualIndexingResult(
            document_id=result.document_id,
            filename=result.filename,
            collection_name=self.collection_name,
            total_assets=result.total_assets,
            total_indexed=len(points),
            stale_points_removed=len(stale_ids),
            embedding_dimension=self.dimension,
            indexing_time_ms=round(
                (perf_counter() - started) * 1000,
                2,
            ),
        )

    def count_document_points(
        self,
        document_id: str,
    ) -> int:

        return self.store.count_document_points(
            document_id
        )

    def count_points(self) -> int:
        return self.store.count_points()
