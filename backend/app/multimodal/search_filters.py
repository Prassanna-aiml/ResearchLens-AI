from qdrant_client import models

from app.models.visual_retrieval import (
    VisualSearchRequest,
)


def build_visual_filter(
    request: VisualSearchRequest,
) -> models.Filter | None:

    conditions = []

    if request.document_ids:
        conditions.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(
                    any=sorted(
                        set(request.document_ids)
                    )
                ),
            )
        )

    if request.visual_types:
        conditions.append(
            models.FieldCondition(
                key="visual_type",
                match=models.MatchAny(
                    any=sorted({
                        item.value
                        for item in request.visual_types
                    })
                ),
            )
        )

    if not conditions:
        return None

    return models.Filter(
        must=conditions
    )
