from qdrant_client import models

from app.models.visual import VisualAsset, VisualType
from app.multimodal.visual_reference_parser import (
    VisualReference,
    parse_visual_references,
)
from app.multimodal.visual_vector_store import VisualVectorStore


class VisualReferenceLookup:
    """Retrieve explicitly requested scientific visual assets."""

    def __init__(
        self,
        vector_store: VisualVectorStore,
    ):
        self.vector_store = vector_store

    def lookup(
        self,
        references: tuple[VisualReference, ...],
        document_ids: list[str],
        visual_types: list[VisualType],
    ) -> list[VisualAsset]:

        # Exact labels are ambiguous without document scope.
        if not references or not document_ids:
            return []

        allowed_ids = set(document_ids)
        allowed_types = set(visual_types)

        requested = {
            reference
            for reference in references
            if not allowed_types
            or reference.visual_type in allowed_types
        }

        if not requested:
            return []

        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(
                        any=sorted(allowed_ids),
                    ),
                ),
                models.FieldCondition(
                    key="visual_type",
                    match=models.MatchAny(
                        any=sorted({
                            reference.visual_type.value
                            for reference in requested
                        }),
                    ),
                ),
            ],
        )

        assets: dict[str, VisualAsset] = {}
        offset = None

        while True:
            records, next_offset = (
                self.vector_store.client.scroll(
                    collection_name=(
                        self.vector_store.collection_name
                    ),
                    scroll_filter=scroll_filter,
                    limit=256,
                    offset=offset,
                    with_payload=["asset"],
                    with_vectors=False,
                )
            )

            for record in records:
                payload = record.payload or {}

                asset = VisualAsset.model_validate(
                    payload["asset"]
                )

                if asset.document_id not in allowed_ids:
                    raise ValueError(
                        "Visual reference escaped document scope."
                    )

                if (
                    allowed_types
                    and asset.visual_type not in allowed_types
                ):
                    raise ValueError(
                        "Visual reference escaped type filter."
                    )

                labels = parse_visual_references(
                    asset.label
                )

                if len(labels) != 1:
                    continue

                if (
                    labels[0] in requested
                    and labels[0].visual_type
                    == asset.visual_type
                ):
                    existing = assets.get(asset.asset_id)

                    if existing is not None and existing != asset:
                        raise ValueError(
                            "Conflicting visual reference metadata."
                        )

                    assets[asset.asset_id] = asset

            if next_offset is None:
                break

            offset = next_offset

        ordered = []
        seen = set()

        for reference in references:
            matches = sorted(
                (
                    asset
                    for asset in assets.values()
                    if parse_visual_references(asset.label)
                    == (reference,)
                ),
                key=lambda asset: (
                    asset.document_id,
                    asset.page_number,
                    asset.asset_id,
                ),
            )

            for asset in matches:
                if asset.asset_id not in seen:
                    seen.add(asset.asset_id)
                    ordered.append(asset)

        return ordered
