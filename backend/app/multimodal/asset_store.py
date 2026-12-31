import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

import pymupdf

from app.core.config import settings
from app.models.visual_manifest import (
    StoredVisual,
    VisualManifest,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")


class VisualStorageError(Exception):
    """Raised when visual storage validation fails."""


@dataclass(frozen=True)
class VisualStorageItem:
    visual: StoredVisual
    image_bytes: bytes


class VisualAssetStore:
    _lock = RLock()

    def __init__(
        self,
        root_dir: Path | None = None,
        max_assets: int = 100,
        max_total_bytes: int = 50 * 1024 * 1024,
        max_manifest_bytes: int = 10 * 1024 * 1024,
        max_image_dimension: int = 2048,
    ):
        for value in (
            max_assets,
            max_total_bytes,
            max_manifest_bytes,
            max_image_dimension,
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    "Storage limits must be positive integers."
                )

        root = (
            Path(root_dir)
            if root_dir is not None
            else settings.UPLOAD_DIR.parent / "visuals"
        )

        self.root_dir = root.resolve()

        self.max_assets = max_assets
        self.max_total_bytes = max_total_bytes
        self.max_manifest_bytes = max_manifest_bytes
        self.max_image_dimension = max_image_dimension

    @staticmethod
    def validate_identifier(value: str) -> None:
        if SHA256_PATTERN.fullmatch(value) is None:
            raise VisualStorageError(
                "Invalid SHA-256 identifier."
            )

    def document_directory(
        self,
        document_id: str,
    ) -> Path:
        self.validate_identifier(document_id)

        path = self.root_dir / document_id

        if path.is_symlink():
            raise VisualStorageError(
                "Symbolic document directories are forbidden."
            )

        if not path.resolve().is_relative_to(
            self.root_dir
        ):
            raise VisualStorageError(
                "Document path escapes storage root."
            )

        return path

    def image_path(
        self,
        document_id: str,
        asset_id: str,
    ) -> Path:
        self.validate_identifier(asset_id)

        path = (
            self.document_directory(document_id)
            / f"{asset_id}.png"
        )

        if path.is_symlink():
            raise VisualStorageError(
                "Symbolic image files are forbidden."
            )

        return path

    def manifest_path(
        self,
        document_id: str,
    ) -> Path:
        path = (
            self.document_directory(document_id)
            / "manifest.json"
        )

        if path.is_symlink():
            raise VisualStorageError(
                "Symbolic manifest files are forbidden."
            )

        return path

    @staticmethod
    def atomic_write(
        path: Path,
        content: bytes,
    ) -> None:
        temporary_path = None

        try:
            with NamedTemporaryFile(
                mode="wb",
                dir=path.parent,
                prefix=".visual-",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(
                    temporary.name
                )

                temporary.write(content)
                temporary.flush()

                os.fsync(
                    temporary.fileno()
                )

            os.replace(
                temporary_path,
                path,
            )

        finally:
            if temporary_path is not None:
                temporary_path.unlink(
                    missing_ok=True
                )

    def validate_image(
        self,
        item: VisualStorageItem,
    ) -> None:
        asset = item.visual.asset
        content = item.image_bytes

        if not isinstance(content, bytes):
            raise VisualStorageError(
                "Visual content must be bytes."
            )

        if not content.startswith(PNG_SIGNATURE):
            raise VisualStorageError(
                "Invalid PNG signature."
            )

        if len(content) != asset.size_bytes:
            raise VisualStorageError(
                "Image byte count mismatch."
            )

        if len(content) > self.max_total_bytes:
            raise VisualStorageError(
                "Image exceeds storage byte limit."
            )

        if (
            hashlib.sha256(content).hexdigest()
            != asset.content_sha256
        ):
            raise VisualStorageError(
                "Image checksum mismatch."
            )

        # Check PNG IHDR before decoding.
        if (
            len(content) < 33
            or content[8:12] != b"\x00\x00\x00\r"
            or content[12:16] != b"IHDR"
        ):
            raise VisualStorageError(
                "Invalid PNG header."
            )

        width = int.from_bytes(
            content[16:20],
            "big",
        )

        height = int.from_bytes(
            content[20:24],
            "big",
        )

        if not (
            1 <= width <= self.max_image_dimension
            and 1 <= height <= self.max_image_dimension
        ):
            raise VisualStorageError(
                "Image dimensions exceed storage limits."
            )

        if (
            width != asset.width_pixels
            or height != asset.height_pixels
        ):
            raise VisualStorageError(
                "Image header dimensions mismatch."
            )

        try:
            pixmap = pymupdf.Pixmap(content)

        except Exception as exc:
            raise VisualStorageError(
                "Unable to decode PNG image."
            ) from exc

        if (
            pixmap.width != asset.width_pixels
            or pixmap.height != asset.height_pixels
        ):
            raise VisualStorageError(
                "Decoded image dimensions mismatch."
            )

    def validate_limits(
        self,
        manifest: VisualManifest,
    ) -> None:
        if manifest.total_assets > self.max_assets:
            raise VisualStorageError(
                "Document visual asset limit exceeded."
            )

        if (
            manifest.total_image_bytes
            > self.max_total_bytes
        ):
            raise VisualStorageError(
                "Document visual byte limit exceeded."
            )

    def save_document(
        self,
        document_id: str,
        filename: str,
        items: list[VisualStorageItem],
    ) -> VisualManifest:
        self.validate_identifier(document_id)

        ordered = sorted(
            items,
            key=lambda item: (
                item.visual.asset.page_number,
                item.visual.asset.bbox.y0,
                item.visual.asset.bbox.x0,
                item.visual.asset.asset_id,
            ),
        )

        manifest = VisualManifest(
            document_id=document_id,
            filename=filename,
            total_assets=len(ordered),
            total_image_bytes=sum(
                len(item.image_bytes)
                for item in ordered
            ),
            visuals=[
                item.visual
                for item in ordered
            ],
        )

        self.validate_limits(manifest)

        manifest_bytes = (
            manifest.model_dump_json(indent=2)
            .encode("utf-8")
        )

        if (
            len(manifest_bytes)
            > self.max_manifest_bytes
        ):
            raise VisualStorageError(
                "Manifest exceeds size limit."
            )

        # Validate all input before filesystem writes.
        for item in ordered:
            self.validate_image(item)

        with self._lock:
            directory = self.document_directory(
                document_id
            )

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            destination_manifest = self.manifest_path(
                document_id
            )

            # Reject conflicting content before writing.
            for item in ordered:
                asset = item.visual.asset

                path = self.image_path(
                    document_id,
                    asset.asset_id,
                )

                if path.exists():
                    if (
                        not path.is_file()
                        or path.stat().st_size
                        != asset.size_bytes
                    ):
                        raise VisualStorageError(
                            "Existing asset size conflict."
                        )

                    existing = path.read_bytes()

                    if existing != item.image_bytes:
                        raise VisualStorageError(
                            "Existing asset content conflict."
                        )

            for item in ordered:
                path = self.image_path(
                    document_id,
                    item.visual.asset.asset_id,
                )

                if not path.exists():
                    self.atomic_write(
                        path,
                        item.image_bytes,
                    )

            # Publish metadata only after image writes.
            if (
                not destination_manifest.exists()
                or destination_manifest.stat().st_size
                != len(manifest_bytes)
                or destination_manifest.read_bytes()
                != manifest_bytes
            ):
                self.atomic_write(
                    destination_manifest,
                    manifest_bytes,
                )

        return manifest

    def load_manifest(
        self,
        document_id: str,
    ) -> VisualManifest:
        with self._lock:
            path = self.manifest_path(
                document_id
            )

            if not path.is_file():
                raise VisualStorageError(
                    "Visual manifest not found."
                )

            if (
                path.stat().st_size
                > self.max_manifest_bytes
            ):
                raise VisualStorageError(
                    "Stored manifest exceeds size limit."
                )

            try:
                manifest = (
                    VisualManifest.model_validate_json(
                        path.read_bytes()
                    )
                )

            except Exception as exc:
                raise VisualStorageError(
                    "Invalid visual manifest."
                ) from exc

            if manifest.document_id != document_id:
                raise VisualStorageError(
                    "Stored manifest document mismatch."
                )

            self.validate_limits(manifest)

            return manifest

    def load_image(
        self,
        document_id: str,
        asset_id: str,
    ) -> bytes:
        self.validate_identifier(asset_id)

        with self._lock:
            manifest = self.load_manifest(
                document_id
            )

            visual = next(
                (
                    visual
                    for visual in manifest.visuals
                    if visual.asset.asset_id == asset_id
                ),
                None,
            )

            if visual is None:
                raise VisualStorageError(
                    "Asset is not in document manifest."
                )

            path = self.image_path(
                document_id,
                asset_id,
            )

            if not path.is_file():
                raise VisualStorageError(
                    "Stored image not found."
                )

            if (
                path.stat().st_size
                != visual.asset.size_bytes
                or path.stat().st_size
                > self.max_total_bytes
            ):
                raise VisualStorageError(
                    "Stored image size mismatch."
                )

            content = path.read_bytes()

            self.validate_image(
                VisualStorageItem(
                    visual=visual,
                    image_bytes=content,
                )
            )

            return content
