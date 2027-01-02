import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.core.config import settings
from app.ingestion.pdf_parser import PDFParser
from app.models.document import ParsedDocument


class DocumentValidationError(Exception):
    """Raised when an uploaded document is invalid."""


class DocumentService:
    def __init__(self, upload_dir: Path | None = None):
        self.upload_dir = upload_dir or settings.UPLOAD_DIR
        self.upload_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.parser = PDFParser()

    def validate_document(
        self,
        filename: str,
        file_bytes: bytes,
    ) -> None:
        if not filename.lower().endswith(".pdf"):
            raise DocumentValidationError("Only PDF files are supported.")

        if not file_bytes:
            raise DocumentValidationError("The uploaded file is empty.")

        max_size = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

        if len(file_bytes) > max_size:
            raise DocumentValidationError(
                f"File exceeds {settings.MAX_UPLOAD_SIZE_MB} MB."
            )

        if not file_bytes.startswith(b"%PDF-"):
            raise DocumentValidationError("The uploaded file is not a valid PDF.")

    def generate_document_id(self, file_bytes: bytes) -> str:
        return hashlib.sha256(file_bytes).hexdigest()

    def ingest_document(
        self,
        filename: str,
        file_bytes: bytes,
        *,
        document_id: str | None = None,
    ) -> tuple[ParsedDocument, bool]:
        self.validate_document(filename, file_bytes)

        content_sha256 = self.generate_document_id(file_bytes)
        document_id = document_id or content_sha256
        if len(document_id) != 64 or any(
            c not in "0123456789abcdef" for c in document_id
        ):
            raise DocumentValidationError("Invalid document identifier.")

        file_path = self.upload_dir / f"{document_id}.pdf"

        duplicate = file_path.exists()

        parsed_document = self.parser.parse(
            file_bytes=file_bytes,
            document_id=document_id,
            filename=filename,
        )

        if document_id != content_sha256:
            parsed_document = parsed_document.model_copy(
                update={"content_sha256": content_sha256}
            )

        if not duplicate:
            with NamedTemporaryFile(
                dir=self.upload_dir,
                prefix=f".{document_id}-",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                try:
                    output.write(file_bytes)
                    output.close()
                    temporary_path.replace(file_path)
                finally:
                    temporary_path.unlink(missing_ok=True)

        return parsed_document, duplicate
