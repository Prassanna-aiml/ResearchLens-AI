from threading import Lock
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.core.qdrant import get_qdrant_client
from app.models.embedding import EmbeddingResult
from app.models.indexing import IndexingResult

_collection_lock = Lock()


class VectorStore:
    def __init__(
        self,
        client: QdrantClient | None = None,
        collection_name: str | None = None,
    ):
        self.client = client if client is not None else get_qdrant_client()

        self.collection_name = collection_name or settings.QDRANT_COLLECTION

        self.dimension = settings.EMBEDDING_DIMENSION

    @staticmethod
    def generate_point_id(chunk_id: str) -> str:
        return str(
            uuid5(
                NAMESPACE_URL,
                f"researchlens-ai:{chunk_id}",
            )
        )

    def ensure_collection(self) -> None:
        with _collection_lock:
            if not self.client.collection_exists(collection_name=self.collection_name):
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.dimension,
                        distance=models.Distance.COSINE,
                    ),
                )

            collection = self.client.get_collection(
                collection_name=self.collection_name
            )

            vector_config = collection.config.params.vectors

            if not isinstance(
                vector_config,
                models.VectorParams,
            ):
                raise TypeError("Unexpected collection vector configuration.")

            if vector_config.size != self.dimension:
                raise ValueError("Collection vector dimension mismatch.")

            if vector_config.distance != models.Distance.COSINE:
                raise ValueError("Collection distance metric mismatch.")

            if "document_id" not in collection.payload_schema:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="document_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )

    def index_document(
        self,
        result: EmbeddingResult,
    ) -> IndexingResult:
        if result.embedding_dimension != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if result.model_name != settings.EMBEDDING_MODEL:
            raise ValueError("Embedding model mismatch.")

        if not result.embeddings:
            raise ValueError("Document contains no indexable embeddings.")

        points = []

        for chunk in result.embeddings:
            if len(chunk.embedding) != self.dimension:
                raise ValueError("Invalid chunk embedding dimension.")

            if chunk.document_id != result.document_id:
                raise ValueError("Chunk document ID mismatch.")

            payload = chunk.model_dump(
                mode="json",
                exclude={"embedding"},
            )

            payload["embedding_model"] = result.model_name

            points.append(
                models.PointStruct(
                    id=self.generate_point_id(chunk.chunk_id),
                    vector=chunk.embedding,
                    payload=payload,
                )
            )

        self.ensure_collection()

        batch_size = settings.QDRANT_BATCH_SIZE

        for start in range(
            0,
            len(points),
            batch_size,
        ):
            batch = points[start : start + batch_size]

            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )

        return IndexingResult(
            document_id=result.document_id,
            filename=result.filename,
            collection_name=self.collection_name,
            total_indexed=len(points),
            embedding_dimension=self.dimension,
        )

    @staticmethod
    def document_filter(document_id: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

    def count_document_points(self, document_id: str) -> int:
        result = self.client.count(
            collection_name=self.collection_name,
            count_filter=self.document_filter(document_id),
            exact=True,
        )

        return result.count

    def delete_document_points(self, document_id: str) -> None:
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=self.document_filter(document_id)
            ),
            wait=True,
            ordering=models.WriteOrdering.STRONG,
        )
        if self.count_document_points(document_id) != 0:
            raise RuntimeError("Document vector cleanup could not be verified.")

    def count_points(self) -> int:
        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        )

        return result.count
