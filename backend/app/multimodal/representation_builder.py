import hashlib
import json

from app.core.config import settings
from app.ingestion.chunker import get_tokenizer
from app.models.visual import VisualAsset
from app.models.visual_manifest import (
    StoredVisual,
    VisualManifest,
)
from app.models.visual_retrieval import (
    VisualRepresentation,
    VisualRepresentationResult,
    VisualRepresentationType,
)


class VisualRepresentationBuilder:
    def __init__(
        self,
        max_tokens: int | None = None,
        tokenizer=None,
    ):
        self.max_tokens = (
            settings.CHUNK_SIZE
            if max_tokens is None
            else max_tokens
        )

        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens <= 0
        ):
            raise ValueError(
                "Token budget must be a positive integer."
            )

        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else get_tokenizer()
        )

    def count_tokens(self, text: str) -> int:
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )

        return len(encoded["input_ids"])

    @staticmethod
    def build_metadata(asset: VisualAsset) -> str:
        parts = [
            f"Visual type: {asset.visual_type.value}",
        ]

        if asset.label.strip():
            parts.append(
                f"Label: {asset.label}"
            )

        if asset.caption.strip():
            parts.append(
                f"Caption: {asset.caption}"
            )

        if asset.section is not None:
            parts.append(
                "Physical section: "
                + " > ".join(asset.section.path)
            )

        return "\n".join(parts)

    @staticmethod
    def build_content_prefix(
        asset: VisualAsset,
    ) -> str:

        parts = [
            f"Visual type: {asset.visual_type.value}",
        ]

        if asset.label.strip():
            parts.append(
                f"Label: {asset.label}"
            )

        parts.append("Table content:")

        return "\n".join(parts)

    @staticmethod
    def join_prefix(
        prefix: str,
        content: str,
    ) -> str:

        if not prefix:
            return content

        return f"{prefix}\n{content}"

    def split_long_line(
        self,
        line: str,
        prefix: str = "",
    ) -> list[str]:

        encoded = self.tokenizer(
            line,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )

        offsets = encoded["offset_mapping"]

        if not offsets:
            raise ValueError(
                "Unable to tokenize oversized visual text."
            )

        segments = []
        start = 0

        while start < len(offsets):
            end = min(
                start + self.max_tokens,
                len(offsets),
            )

            accepted = None

            while end > start:
                char_start = (
                    0
                    if start == 0
                    else offsets[start][0]
                )

                char_end = (
                    len(line)
                    if end == len(offsets)
                    else offsets[end][0]
                )

                content = line[
                    char_start:char_end
                ].strip()

                candidate = self.join_prefix(
                    prefix,
                    content,
                )

                if (
                    content
                    and self.count_tokens(candidate)
                    <= self.max_tokens
                ):
                    accepted = content
                    break

                end -= 1

            if accepted is None:
                raise ValueError(
                    "Token budget cannot fit visual content."
                )

            segments.append(accepted)
            start = end

        return segments

    def split_text(
        self,
        text: str,
        prefix: str = "",
    ) -> list[str]:

        if not text.strip():
            return []

        if (
            prefix
            and self.count_tokens(prefix)
            >= self.max_tokens
        ):
            raise ValueError(
                "Visual prefix exhausts token budget."
            )

        segments = []
        current = ""

        for raw_line in text.splitlines():
            line = raw_line.strip()

            if not line:
                continue

            candidate = (
                f"{current}\n{line}"
                if current
                else line
            )

            if self.count_tokens(
                self.join_prefix(
                    prefix,
                    candidate,
                )
            ) <= self.max_tokens:
                current = candidate
                continue

            if current:
                segments.append(
                    self.join_prefix(
                        prefix,
                        current,
                    )
                )
                current = ""

            if self.count_tokens(
                self.join_prefix(prefix, line)
            ) <= self.max_tokens:
                current = line
                continue

            for fragment in self.split_long_line(
                line,
                prefix,
            ):
                segments.append(
                    self.join_prefix(
                        prefix,
                        fragment,
                    )
                )

        if current:
            segments.append(
                self.join_prefix(
                    prefix,
                    current,
                )
            )

        return segments

    @staticmethod
    def generate_representation_id(
        asset_id: str,
        representation_type: VisualRepresentationType,
        segment_index: int,
        text: str,
    ) -> str:

        identity = {
            "schema_version": 1,
            "asset_id": asset_id,
            "representation_type": (
                representation_type.value
            ),
            "segment_index": segment_index,
            "text": text,
        }

        serialized = json.dumps(
            identity,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def create_representation(
        self,
        asset: VisualAsset,
        representation_type: VisualRepresentationType,
        segment_index: int,
        text: str,
    ) -> VisualRepresentation:

        token_count = self.count_tokens(text)

        if not 0 < token_count <= self.max_tokens:
            raise ValueError(
                "Invalid visual representation token count."
            )

        return VisualRepresentation(
            representation_id=(
                self.generate_representation_id(
                    asset.asset_id,
                    representation_type,
                    segment_index,
                    text,
                )
            ),
            asset=asset,
            representation_type=representation_type,
            segment_index=segment_index,
            text=text,
            token_count=token_count,
        )

    def build_visual(
        self,
        visual: StoredVisual,
    ) -> list[VisualRepresentation]:

        asset = visual.asset

        metadata = self.build_metadata(asset)

        table_text = ""

        if visual.table_structure is not None:
            table_text = (
                visual.table_structure.region_text.strip()
            )

        combined = metadata

        if table_text:
            combined += (
                "\nTable content:\n"
                + table_text
            )

        if self.count_tokens(
            combined
        ) <= self.max_tokens:
            return [
                self.create_representation(
                    asset,
                    VisualRepresentationType.COMBINED,
                    0,
                    combined,
                )
            ]

        representations = []

        for text in self.split_text(metadata):
            representations.append(
                self.create_representation(
                    asset,
                    VisualRepresentationType.METADATA,
                    len(representations),
                    text,
                )
            )

        if table_text:
            prefix = self.build_content_prefix(asset)

            for text in self.split_text(
                table_text,
                prefix,
            ):
                representations.append(
                    self.create_representation(
                        asset,
                        VisualRepresentationType.TABLE_CONTENT,
                        len(representations),
                        text,
                    )
                )

        return representations

    def build(
        self,
        manifest: VisualManifest,
    ) -> VisualRepresentationResult:

        representations = []

        visuals = sorted(
            manifest.visuals,
            key=lambda visual: (
                visual.asset.page_number,
                visual.asset.bbox.y0,
                visual.asset.bbox.x0,
                visual.asset.asset_id,
            ),
        )

        for visual in visuals:
            representations.extend(
                self.build_visual(visual)
            )

        return VisualRepresentationResult(
            document_id=manifest.document_id,
            filename=manifest.filename,
            total_assets=manifest.total_assets,
            total_representations=len(
                representations
            ),
            max_tokens=self.max_tokens,
            representations=representations,
        )
