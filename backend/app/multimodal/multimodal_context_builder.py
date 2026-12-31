import hashlib
import json

from app.models.multimodal_context import (
    MultimodalContext,
    MultimodalContextMetadata,
    MultimodalImagePart,
    MultimodalTextSource,
    MultimodalVisualSource,
)
from app.models.multimodal_rag import (
    MultimodalRetrievalResponse,
)
from app.multimodal.asset_store import (
    VisualAssetStore,
    VisualStorageError,
)
from app.multimodal.visual_metadata import visual_metadata_matches


class MultimodalContextBuilder:
    """Build bounded text and visual evidence."""

    def __init__(
        self,
        asset_store: VisualAssetStore | None = None,
        max_text_characters: int = 24000,
        max_visual_assets: int = 3,
        max_image_bytes: int = 2 * 1024 * 1024,
        max_total_image_bytes: int = 6 * 1024 * 1024,
        max_visual_metadata_characters: int = 12000,
    ):
        limits = {
            "max_text_characters": max_text_characters,
            "max_visual_assets": max_visual_assets,
            "max_image_bytes": max_image_bytes,
            "max_total_image_bytes": max_total_image_bytes,
            "max_visual_metadata_characters": (
                max_visual_metadata_characters
            ),
        }

        for name, value in limits.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        self.asset_store = asset_store

        self.max_text_characters = max_text_characters
        self.max_visual_assets = max_visual_assets
        self.max_image_bytes = max_image_bytes

        self.max_total_image_bytes = (
            max_total_image_bytes
        )

        self.max_visual_metadata_characters = (
            max_visual_metadata_characters
        )

    @staticmethod
    def serialize_evidence(
        evidence: list[dict],
    ) -> str:

        return json.dumps(
            evidence,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def build(
        self,
        retrieval: MultimodalRetrievalResponse,
    ) -> MultimodalContext:

        text_sources = []
        visual_sources = []

        text_records = []
        visual_records = []

        images = []

        skipped_text = 0
        skipped_visual = 0

        total_image_bytes = 0

        next_source_id = 1

        seen_text_ids = set()

        # -------------------------------------------
        # 1. Text evidence
        # -------------------------------------------

        for chunk in retrieval.text_response.results:

            if chunk.point_id in seen_text_ids:
                skipped_text += 1
                continue

            source = MultimodalTextSource(
                source_id=next_source_id,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                text=chunk.text,
                score=chunk.score,
                citation=chunk.citation,
                provenance=chunk.provenance,
                section=chunk.section,
            )

            record = {
                "source_id": next_source_id,
                "modality": "text",
                "filename": chunk.filename,
                "page_number": chunk.page_number,
                "text": chunk.text,
            }

            if chunk.section is not None:
                record["section"] = (
                    chunk.section.model_dump(
                        mode="json"
                    )
                )

            proposed = self.serialize_evidence(
                text_records + [record]
            )

            if len(proposed) > self.max_text_characters:
                skipped_text += 1
                continue

            text_records.append(record)
            text_sources.append(source)

            seen_text_ids.add(chunk.point_id)

            next_source_id += 1

        # -------------------------------------------
        # 2. Visual evidence
        # -------------------------------------------

        manifests = {}

        store = self.asset_store

        hits = (
            retrieval.visual_response.results
            if retrieval.visual_response is not None
            else []
        )

        for hit in hits:

            asset = hit.asset

            if len(visual_sources) >= self.max_visual_assets:
                skipped_visual += 1
                continue

            if asset.size_bytes > self.max_image_bytes:
                skipped_visual += 1
                continue

            if (
                total_image_bytes + asset.size_bytes
                > self.max_total_image_bytes
            ):
                skipped_visual += 1
                continue

            if store is None:
                store = VisualAssetStore()

            if asset.document_id not in manifests:
                manifests[asset.document_id] = (
                    store.load_manifest(
                        asset.document_id
                    )
                )

            manifest = manifests[asset.document_id]

            stored = next(
                (
                    visual
                    for visual in manifest.visuals
                    if visual.asset.asset_id
                    == asset.asset_id
                ),
                None,
            )

            if stored is None:
                raise VisualStorageError(
                    "Retrieved visual is absent "
                    "from its manifest."
                )

            if not visual_metadata_matches(asset, stored.asset):
                raise VisualStorageError(
                    "Retrieved visual metadata differs "
                    "from its stored manifest."
                )

            table_status = (
                stored.table_structure.structure_status
                if stored.table_structure is not None
                else None
            )

            record = {
                "source_id": next_source_id,
                "modality": "visual",
                "filename": asset.filename,
                "page_number": asset.page_number,
                "visual_type": asset.visual_type.value,
                "label": asset.label,
                "caption": asset.caption,
                "image_mime_type": asset.mime_type,
            }

            if asset.section is not None:
                record["section"] = (
                    asset.section.model_dump(
                        mode="json"
                    )
                )

            if table_status is not None:
                record["table_structure_status"] = (
                    table_status.value
                )

                record["table_note"] = (
                    "Use the original image to verify "
                    "table values. Do not guess "
                    "unreadable or missing cells."
                )

            proposed = self.serialize_evidence(
                visual_records + [record]
            )

            if (
                len(proposed)
                > self.max_visual_metadata_characters
            ):
                skipped_visual += 1
                continue

            image_bytes = store.load_image(
                document_id=asset.document_id,
                asset_id=asset.asset_id,
            )

            if len(image_bytes) != asset.size_bytes:
                raise VisualStorageError(
                    "Retrieved image size mismatch."
                )

            if hashlib.sha256(
                image_bytes
            ).hexdigest() != asset.content_sha256:
                raise VisualStorageError(
                    "Retrieved image checksum mismatch."
                )

            label = (
                asset.label
                or asset.visual_type.value.title()
            )

            source = MultimodalVisualSource(
                source_id=next_source_id,
                asset=asset,
                retrieval_strategy=hit.strategy,
                retrieval_rank=hit.rank,
                retrieval_score=hit.score,
                exact_reference=hit.exact_reference,
                table_structure_status=table_status,
                citation=(
                    f"{asset.filename}, "
                    f"p. {asset.page_number}, "
                    f"{label}"
                ),
            )

            image = MultimodalImagePart(
                source_id=next_source_id,
                mime_type=asset.mime_type,
                image_bytes=image_bytes,
                content_sha256=asset.content_sha256,
            )

            visual_records.append(record)
            visual_sources.append(source)
            images.append(image)

            total_image_bytes += len(image_bytes)

            next_source_id += 1

        # -------------------------------------------
        # 3. Final context
        # -------------------------------------------

        text_context = self.serialize_evidence(
            text_records
        )

        visual_context = self.serialize_evidence(
            visual_records
        )

        metadata = MultimodalContextMetadata(
            text_sources=text_sources,
            visual_sources=visual_sources,
            text_characters=len(text_context),
            visual_metadata_characters=len(
                visual_context
            ),
            total_image_bytes=total_image_bytes,
            skipped_text_sources=skipped_text,
            skipped_visual_sources=skipped_visual,
        )

        return MultimodalContext(
            metadata=metadata,
            text_context=text_context,
            visual_context=visual_context,
            images=tuple(images),
        )
