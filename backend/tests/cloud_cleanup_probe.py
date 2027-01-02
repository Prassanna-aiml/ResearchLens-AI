"""Read-only storage probe for the opt-in browser deletion acceptance."""

import json
import sys

from app.core.config import settings
from app.core.qdrant import get_qdrant_client
from app.models.multimodal_rag import MultimodalRAGRequest
from app.models.rag import RAGRequest
from app.models.retrieval import SparseSearchRequest
from app.multimodal.asset_store import VisualAssetStore
from app.multimodal.retrieval_orchestrator import MultimodalRetrievalOrchestrator
from app.multimodal.visual_vector_store import VISUAL_COLLECTION_NAME
from app.retrieval.retrieval_router import RetrievalRouter
from app.retrieval.sparse_search import SparseSearchService
from app.retrieval.vector_store import VectorStore
from app.workspace.store import workspace_store


def main() -> None:
    username, document_id = sys.argv[1:]
    if settings.QDRANT_PATH is not None or not username.startswith("delete-fixture-"):
        raise SystemExit("Cloud acceptance requires a disposable fixture owner.")
    VisualAssetStore.validate_identifier(document_id)
    with workspace_store().connect() as db:
        owner = db.execute(
            """SELECT documents.status AS status, NULL AS completed
               FROM documents JOIN users ON users.id = documents.owner_id
               WHERE documents.id = ? AND username = ?
               UNION ALL
               SELECT 'deletion', completed
               FROM document_deletions JOIN users ON users.id = document_deletions.owner_id
               WHERE document_deletions.id = ? AND username = ?""",
            (document_id, username, document_id, username),
        ).fetchall()
    if not owner:
        raise SystemExit(
            "The document or its tombstone must belong to the fixture owner."
        )
    visuals = VisualAssetStore().document_directory(document_id)
    client = get_qdrant_client()
    try:
        query = "calibration curve"
        ids = [document_id]
        router = RetrievalRouter()
        request = RAGRequest(query=query, document_ids=ids, score_threshold=-1)
        dense = router.search(request)
        sparse = SparseSearchService().search(
            SparseSearchRequest(query=query, document_ids=ids)
        )
        hybrid = router.search(
            request.model_copy(update={"retrieval_strategy": "hybrid_rrf"})
        )
        reranked = router.search(
            request.model_copy(update={"retrieval_strategy": "reranked"})
        )
        multimodal = MultimodalRetrievalOrchestrator(text_service=router).search(
            MultimodalRAGRequest(**request.model_dump(), visual_strategy="hybrid_rrf")
        )
        for results in (
            dense.results,
            sparse.results,
            hybrid.results,
            reranked.results,
        ):
            assert all(result.document_id == document_id for result in results)
        visual_results = multimodal.visual_response.results
        assert all(result.asset.document_id == document_id for result in visual_results)
        print(
            json.dumps(
                {
                    "text": VectorStore(client=client).count_document_points(
                        document_id
                    ),
                    "visual": VectorStore(
                        client=client, collection_name=VISUAL_COLLECTION_NAME
                    ).count_document_points(document_id),
                    "pdf": (settings.UPLOAD_DIR / f"{document_id}.pdf").is_file(),
                    "visualDirectory": visuals.is_dir(),
                    "visualFiles": len(list(visuals.glob("*.png"))),
                    "manifest": (visuals / "manifest.json").is_file(),
                    "catalog": any(row["status"] == "ready" for row in owner),
                    "completed": any(row["completed"] == 1 for row in owner),
                    "retrieval": {
                        "dense": dense.total_results,
                        "sparse": sparse.total_results,
                        "hybridRrf": hybrid.total_results,
                        "reranked": reranked.total_results,
                        "multimodalText": multimodal.text_response.total_results,
                        "multimodalVisual": len(visual_results),
                        "sectionAwareHits": sum(
                            hit.section is not None for hit in dense.results
                        ),
                    },
                }
            )
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
