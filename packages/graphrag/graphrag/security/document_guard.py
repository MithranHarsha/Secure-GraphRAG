"""
Document input security guard for SecurityGraphRAG.

Validates documents before they enter the security detection
and GraphRAG ingestion pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from .config import SecurityConfig
from .exceptions import (
    DocumentTooLargeError,
    UnsupportedDocumentError,
)


@dataclass
class DocumentInput:
    """Represents a validated document input."""

    text: str
    document_name: str
    extension: str


class DocumentSecurityGuard:
    """
    Validates document inputs before security scanning.

    Responsibilities:
    - Validate text type
    - Validate document name
    - Validate supported extension
    - Reject empty documents
    - Reject null bytes
    - Enforce document size limits
    """

    DEFAULT_SUPPORTED_EXTENSIONS: ClassVar[set[str]] = {
        ".txt",
        ".md",
        ".markdown",
        ".csv",
        ".json",
        ".xml",
        ".html",
        ".htm",
        ".pdf",
    }

    def __init__(
        self,
        config: SecurityConfig | None = None,
        supported_extensions: set[str] | None = None,
    ):
        self.config = config or SecurityConfig()

        if supported_extensions is None:
            self.supported_extensions = self.DEFAULT_SUPPORTED_EXTENSIONS.copy()
        else:
            self.supported_extensions = {
                extension.lower()
                if extension.startswith(".")
                else f".{extension.lower()}"
                for extension in supported_extensions
            }

    def validate(
        self,
        text: str,
        document_name: str,
    ) -> DocumentInput:
        """Validate and normalize a document before ingestion."""
        if not isinstance(text, str):
            msg = "document text must be a string"
            raise TypeError(msg)

        if not isinstance(document_name, str):
            msg = "document_name must be a string"
            raise TypeError(msg)

        document_name = document_name.strip()

        if not document_name:
            msg = "document_name cannot be empty"
            raise ValueError(msg)

        if not text.strip():
            msg = "document text cannot be empty"
            raise ValueError(msg)

        if "\x00" in text:
            msg = "document contains null bytes"
            raise ValueError(msg)

        extension = Path(document_name).suffix.lower()

        if extension and extension not in self.supported_extensions:
            msg = f"Unsupported document type: '{extension}'."
            raise UnsupportedDocumentError(msg)

        self._validate_size(text)

        return DocumentInput(
            text=text,
            document_name=document_name,
            extension=extension,
        )

    def validate_text(self, text: str) -> None:
        """Validate only the type and size of the text."""
        if not isinstance(text, str):
            msg = "document text must be a string"
            raise TypeError(msg)
        self._validate_size(text)

    def _validate_size(self, text: str) -> None:
        """Validate document size using UTF-8 encoded bytes."""
        size_bytes = len(text.encode("utf-8"))

        max_bytes = self.config.max_document_size_mb * 1024 * 1024

        if size_bytes > max_bytes:
            msg = (
                f"Document size "
                f"({size_bytes / (1024 * 1024):.2f} MB) "
                f"exceeds the configured limit of "
                f"{self.config.max_document_size_mb} MB."
            )
            raise DocumentTooLargeError(msg)
